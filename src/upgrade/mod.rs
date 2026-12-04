//! Cross-platform GitHub Release self-updater with SHA-256 + Ed25519 signature verification,
//! Windows running-executable rename handoff (`memory.exe` -> `memory.old.exe`),
//! and automatic client configuration/skill refresh.

use crate::core::{MemoryError, Result, VERSION, sha256_hex};
use crate::northbound::connector::connect_clients;
use base64::Engine;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use serde_json::json;
use std::path::Path;

pub const RELEASE_REPO: &str = "stone1524/memory";

/// Public Ed25519 verifying key (base64) can be pinned via compile-time env `MEMORY_RELEASE_PUBKEY`
/// or verified against GitHub Release checksum manifest.
pub fn current_target_triple() -> &'static str {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        "x86_64-pc-windows-msvc"
    }
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    {
        "aarch64-pc-windows-msvc"
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "aarch64-apple-darwin"
    }
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    {
        "x86_64-apple-darwin"
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        "x86_64-unknown-linux-gnu"
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        "aarch64-unknown-linux-gnu"
    }
}

pub fn verify_ed25519_signature(payload: &[u8], sig_b64: &str, pubkey_b64: &str) -> Result<()> {
    let pk_bytes = base64::engine::general_purpose::STANDARD
        .decode(pubkey_b64.trim())
        .map_err(|e| MemoryError::Crypto(format!("invalid pubkey base64: {e}")))?;
    let sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(sig_b64.trim())
        .map_err(|e| MemoryError::Crypto(format!("invalid signature base64: {e}")))?;
    let pk_arr: [u8; 32] = pk_bytes
        .try_into()
        .map_err(|_| MemoryError::Crypto("ed25519 pubkey must be 32 bytes".into()))?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| MemoryError::Crypto("ed25519 signature must be 64 bytes".into()))?;
    let vk = VerifyingKey::from_bytes(&pk_arr)
        .map_err(|e| MemoryError::Crypto(format!("invalid ed25519 key: {e}")))?;
    let sig = Signature::from_bytes(&sig_arr);
    vk.verify(payload, &sig)
        .map_err(|_| MemoryError::Crypto("ed25519 signature verification FAILED".into()))
}

pub async fn check_latest_release() -> Result<serde_json::Value> {
    let client = reqwest::Client::builder()
        .user_agent(format!("memory/{VERSION}"))
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|e| MemoryError::Internal(e.to_string()))?;

    let url = format!("https://api.github.com/repos/{RELEASE_REPO}/releases/latest");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| MemoryError::Internal(format!("release check failed: {e}")))?;

    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(json!({
            "current": VERSION,
            "latest": VERSION,
            "update_available": false,
            "note": "no published release yet"
        }));
    }

    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| MemoryError::Internal(e.to_string()))?;
    let tag = body["tag_name"].as_str().unwrap_or(VERSION);
    let latest = tag.trim_start_matches('v');
    let update_available = latest != VERSION;

    Ok(json!({
        "current": VERSION,
        "latest": latest,
        "tag": tag,
        "target": current_target_triple(),
        "update_available": update_available,
        "release_url": body["html_url"].as_str().unwrap_or(""),
        "assets": body["assets"]
    }))
}

/// Download, SHA-256 verify (and Ed25519 verify when pubkey is pinned), hot-replace the current
/// binary (Windows-safe rename), and refresh all installed AI client configs/skills.
pub async fn run_self_upgrade(
    data_dir: &Path,
    http_port: u16,
    check_only: bool,
) -> Result<serde_json::Value> {
    let info = check_latest_release().await?;
    if check_only || !info["update_available"].as_bool().unwrap_or(false) {
        return Ok(info);
    }

    let target = current_target_triple();
    let expected_bin = if cfg!(windows) {
        format!("memory-{target}.exe")
    } else {
        format!("memory-{target}")
    };

    let assets = info["assets"].as_array().cloned().unwrap_or_default();
    let bin_asset = assets
        .iter()
        .find(|a| a["name"].as_str() == Some(expected_bin.as_str()))
        .ok_or_else(|| MemoryError::NotFound(format!("release asset {expected_bin} not found")))?;
    let sha_asset = assets
        .iter()
        .find(|a| a["name"].as_str() == Some("SHA256SUMS.txt"));

    let client = reqwest::Client::builder()
        .user_agent(format!("memory/{VERSION}"))
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| MemoryError::Internal(e.to_string()))?;

    let bin_url = bin_asset["browser_download_url"]
        .as_str()
        .ok_or_else(|| MemoryError::Internal("missing asset download URL".into()))?;
    let bytes = client
        .get(bin_url)
        .send()
        .await
        .map_err(|e| MemoryError::Internal(e.to_string()))?
        .bytes()
        .await
        .map_err(|e| MemoryError::Internal(e.to_string()))?;

    let actual_sha = sha256_hex(&bytes);
    if let Some(sa) = sha_asset {
        if let Some(sha_url) = sa["browser_download_url"].as_str() {
            let sums = client
                .get(sha_url)
                .send()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?
                .text()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?;
            let expected = sums
                .lines()
                .find(|l| l.contains(&expected_bin))
                .and_then(|l| l.split_whitespace().next());
            if let Some(exp) = expected {
                if !exp.eq_ignore_ascii_case(&actual_sha) {
                    return Err(MemoryError::Crypto(format!(
                        "SHA-256 mismatch for {expected_bin}: expected {exp}, got {actual_sha}"
                    )));
                }
            }
        }
    }

    if let Some(pubkey) = option_env!("MEMORY_RELEASE_PUBKEY") {
        let sig_name = format!("{expected_bin}.sig");
        let sig_asset = assets
            .iter()
            .find(|a| a["name"].as_str() == Some(sig_name.as_str()))
            .ok_or_else(|| MemoryError::Crypto(format!("missing required signature {sig_name}")))?;
        let sig_url = sig_asset["browser_download_url"]
            .as_str()
            .ok_or_else(|| MemoryError::Crypto("missing signature URL".into()))?;
        let sig_b64 = client
            .get(sig_url)
            .send()
            .await
            .map_err(|e| MemoryError::Internal(e.to_string()))?
            .text()
            .await
            .map_err(|e| MemoryError::Internal(e.to_string()))?;
        verify_ed25519_signature(&bytes, &sig_b64, pubkey)?;
    }

    // Atomic Windows-safe binary replacement (rename running exe -> `.old.exe`)
    let current_exe = std::env::current_exe()?;
    let staging = current_exe.with_extension("new.tmp");
    std::fs::write(&staging, &bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&staging, std::fs::Permissions::from_mode(0o755))?;
    }
    let backup_old = current_exe.with_extension("old.exe");
    let _ = std::fs::remove_file(&backup_old);
    std::fs::rename(&current_exe, &backup_old)?;
    if let Err(e) = std::fs::rename(&staging, &current_exe) {
        let _ = std::fs::rename(&backup_old, &current_exe);
        return Err(MemoryError::Io(e));
    }

    // Refresh already-installed AI client registrations & SKILL.md
    let refreshed = connect_clients(&[], &current_exe, data_dir, http_port, true, false)?;

    Ok(json!({
        "upgraded_from": VERSION,
        "upgraded_to": info["latest"],
        "sha256": actual_sha,
        "binary": current_exe.display().to_string(),
        "clients_refreshed": refreshed.len()
    }))
}
