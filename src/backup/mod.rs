//! E2E Encrypted Snapshots (`VACUUM INTO` -> `zstd` -> `Argon2id` + `ChaCha20-Poly1305` `.sbk`),
//! GFS Snapshot Rotation (7 daily + 4 weekly + 12 monthly), on-demand human export (`md`/`jsonl`),
//! and one-time clean migration importer from legacy Obsidian vaults (strictly skipping `95_Private`).

use crate::core::{ClaimKind, CommitOp, CommitReq, MemoryError, Result};
use crate::engine::MemoryEngine;
use crate::store::Store;
use argon2::Argon2;
use chacha20poly1305::{
    ChaCha20Poly1305, Nonce,
    aead::{Aead, KeyInit},
};
use rand::RngCore;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 5] = b"SBMK\x01";
const SALT_LEN: usize = 16;
const NONCE_LEN: usize = 12;

fn derive_key(passphrase: &str, salt: &[u8; SALT_LEN]) -> Result<[u8; 32]> {
    let mut key = [0u8; 32];
    Argon2::default()
        .hash_password_into(passphrase.as_bytes(), salt, &mut key)
        .map_err(|e| MemoryError::Crypto(format!("argon2 kdf failed: {e}")))?;
    Ok(key)
}

/// Create an atomic, consistent, zstd-compressed, ChaCha20-Poly1305 encrypted `.sbk` snapshot,
/// then enforce GFS snapshot retention (keep recent 7 daily + 4 weekly + 12 monthly).
pub fn create_encrypted_backup(
    store: &Store,
    passphrase: &str,
    output: Option<&Path>,
) -> Result<serde_json::Value> {
    if passphrase.len() < 8 {
        return Err(MemoryError::Crypto(
            "backup passphrase (MEMORY_BACKUP_KEY) must be at least 8 characters".into(),
        ));
    }

    let snap_dir = store.data_dir.join("snapshots");
    std::fs::create_dir_all(&snap_dir)?;

    let ts = chrono::Utc::now().format("%Y%m%d-%H%M%S").to_string();
    let tmp_db = snap_dir.join(format!(".vacuum-{ts}.db.tmp"));
    let _ = std::fs::remove_file(&tmp_db);

    let escaped = tmp_db.to_string_lossy().replace('\'', "''");
    store
        .conn
        .execute_batch(&format!("VACUUM INTO '{escaped}';"))?;
    let raw_bytes = std::fs::read(&tmp_db)?;
    let _ = std::fs::remove_file(&tmp_db);

    let compressed = zstd::encode_all(raw_bytes.as_slice(), 9)
        .map_err(|e| MemoryError::Crypto(format!("zstd compress failed: {e}")))?;

    let mut salt = [0u8; SALT_LEN];
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::thread_rng().fill_bytes(&mut salt);
    rand::thread_rng().fill_bytes(&mut nonce_bytes);

    let key = derive_key(passphrase, &salt)?;
    let cipher = ChaCha20Poly1305::new((&key).into());
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), compressed.as_ref())
        .map_err(|e| MemoryError::Crypto(format!("aead encrypt failed: {e}")))?;

    let out_path = output
        .map(PathBuf::from)
        .unwrap_or_else(|| snap_dir.join(format!("memory-{ts}.sbk")));
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }

    let mut blob = Vec::with_capacity(MAGIC.len() + SALT_LEN + NONCE_LEN + ciphertext.len());
    blob.extend_from_slice(MAGIC);
    blob.extend_from_slice(&salt);
    blob.extend_from_slice(&nonce_bytes);
    blob.extend_from_slice(&ciphertext);

    let tmp_out = out_path.with_extension("sbk.tmp");
    std::fs::write(&tmp_out, &blob)?;
    std::fs::rename(&tmp_out, &out_path)?;

    let pruned = rotate_gfs_snapshots(&snap_dir)?;

    Ok(serde_json::json!({
        "snapshot": out_path.display().to_string(),
        "raw_bytes": raw_bytes.len(),
        "encrypted_bytes": blob.len(),
        "compression_ratio": ((blob.len() as f64 / raw_bytes.len().max(1) as f64) * 100.0).round() / 100.0,
        "pruned_old_snapshots": pruned
    }))
}

/// Decrypt, AEAD-verify, decompress, and restore a `.sbk` snapshot into `target_db`.
pub fn restore_encrypted_backup(
    snapshot_path: &Path,
    passphrase: &str,
    target_data_dir: &Path,
) -> Result<serde_json::Value> {
    let blob = std::fs::read(snapshot_path)?;
    let header_len = MAGIC.len() + SALT_LEN + NONCE_LEN;
    if blob.len() <= header_len || &blob[..MAGIC.len()] != MAGIC {
        return Err(MemoryError::Crypto(
            "invalid snapshot magic or truncated file".into(),
        ));
    }
    let mut salt = [0u8; SALT_LEN];
    salt.copy_from_slice(&blob[MAGIC.len()..MAGIC.len() + SALT_LEN]);
    let nonce_start = MAGIC.len() + SALT_LEN;
    let nonce = Nonce::from_slice(&blob[nonce_start..header_len]);
    let ciphertext = &blob[header_len..];

    let key = derive_key(passphrase, &salt)?;
    let cipher = ChaCha20Poly1305::new((&key).into());
    let compressed = cipher.decrypt(nonce, ciphertext).map_err(|_| {
        MemoryError::Crypto("decryption failed: wrong key or tampered snapshot".into())
    })?;
    let raw_db = zstd::decode_all(compressed.as_slice())
        .map_err(|e| MemoryError::Crypto(format!("zstd decompress failed: {e}")))?;

    std::fs::create_dir_all(target_data_dir)?;
    let db_path = target_data_dir.join("brain.db");
    let tmp_restore = target_data_dir.join(".restore.db.tmp");
    std::fs::write(&tmp_restore, &raw_db)?;

    // Verify restored SQLite integrity & audit chain before replacing live DB
    let probe_conn = rusqlite::Connection::open(&tmp_restore)?;
    let integrity: String = probe_conn.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
    drop(probe_conn);
    if integrity.to_lowercase() != "ok" {
        let _ = std::fs::remove_file(&tmp_restore);
        return Err(MemoryError::Crypto(format!(
            "SQLite integrity check failed: {integrity}"
        )));
    }

    std::fs::rename(&tmp_restore, &db_path)?;
    let verified_store = Store::open(target_data_dir)?;
    let (audit_ok, audit_records, bad_seq) = verified_store.verify_audit_chain()?;

    Ok(serde_json::json!({
        "restored_to": db_path.display().to_string(),
        "bytes": raw_db.len(),
        "audit_chain_ok": audit_ok,
        "audit_records": audit_records,
        "first_bad_seq": bad_seq
    }))
}

/// GFS rotation: keep newest 7 daily + 4 weekly + 12 monthly `.sbk` snapshots.
fn rotate_gfs_snapshots(snap_dir: &Path) -> Result<usize> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(snap_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("sbk")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("memory-"))
        })
        .collect();
    files.sort();
    files.reverse(); // newest first

    let mut keep = HashSet::new();
    let mut daily_days = HashSet::new();
    let mut weekly_buckets = HashSet::new();
    let mut monthly_buckets = HashSet::new();

    for path in &files {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        // Expect `memory-YYYYMMDD-HHMMSS.sbk`
        let date_part = fname
            .strip_prefix("memory-")
            .and_then(|s| s.get(..8))
            .unwrap_or("");
        if date_part.len() == 8 {
            let ym = &date_part[..6];
            let week_bucket = format!(
                "{}-w{}",
                ym,
                date_part[6..8].parse::<u32>().unwrap_or(1) / 7
            );
            let keep_it = (daily_days.len() < 7 && daily_days.insert(date_part.to_string()))
                || (weekly_buckets.len() < 4 && weekly_buckets.insert(week_bucket))
                || (monthly_buckets.len() < 12 && monthly_buckets.insert(ym.to_string()));
            if keep_it {
                keep.insert(path.clone());
            }
        } else {
            keep.insert(path.clone());
        }
    }

    let mut pruned = 0usize;
    for path in files {
        if !keep.contains(&path) && std::fs::remove_file(&path).is_ok() {
            pruned += 1;
        }
    }
    Ok(pruned)
}

/// On-demand human-readable export (`jsonl` or `md`).
pub fn export_memory(store: &Store, format: &str, out_path: &Path) -> Result<serde_json::Value> {
    let l0 = store.load_l0_blocks()?;
    let mut stmt = store.conn.prepare(
        "SELECT id, kind, scope, claim, tags_csv, invalidated_at, updated_at
         FROM claims ORDER BY scope ASC, kind ASC, updated_at DESC",
    )?;
    struct ExportRow {
        id: String,
        kind: ClaimKind,
        scope: String,
        claim: String,
        tags: String,
        inval: Option<i64>,
        updated: i64,
    }
    let rows: Vec<ExportRow> = stmt
        .query_map([], |r| {
            Ok(ExportRow {
                id: r.get(0)?,
                kind: ClaimKind::from_i64(r.get(1)?),
                scope: r.get(2)?,
                claim: r.get(3)?,
                tags: r.get(4)?,
                inval: r.get(5)?,
                updated: r.get(6)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect();

    if let Some(p) = out_path.parent() {
        if !p.as_os_str().is_empty() {
            std::fs::create_dir_all(p)?;
        }
    }

    let mut out = String::new();
    if format.eq_ignore_ascii_case("md") {
        out.push_str("# Exported AI Memory Snapshot\n\n## L0 Core Blocks\n\n");
        for (slot, content) in &l0 {
            out.push_str(&format!("### `{slot}`\n\n{content}\n\n"));
        }
        out.push_str("## L1 Claims\n\n");
        for row in &rows {
            let status = if row.inval.is_some() {
                " [INVALIDATED]"
            } else {
                ""
            };
            out.push_str(&format!(
                "- `[{}|{:?}|{}|{}]`{} {} *(tags: {})*\n",
                row.id, row.kind, row.scope, row.updated, status, row.claim, row.tags
            ));
        }
    } else {
        for (slot, content) in &l0 {
            out.push_str(
                &serde_json::to_string(&serde_json::json!({
                    "layer": "L0", "slot": slot, "content": content
                }))
                .unwrap_or_default(),
            );
            out.push('\n');
        }
        for row in &rows {
            out.push_str(
                &serde_json::to_string(&serde_json::json!({
                    "layer": "L1", "id": row.id, "kind": row.kind, "scope": row.scope,
                    "claim": row.claim, "tags": row.tags, "invalidated_at": row.inval, "updated_at": row.updated
                }))
                .unwrap_or_default(),
            );
            out.push('\n');
        }
    }

    std::fs::write(out_path, out)?;
    Ok(serde_json::json!({
        "exported_to": out_path.display().to_string(),
        "format": format,
        "l0_blocks": l0.len(),
        "claims": rows.len()
    }))
}

/// Clean one-time migration importer from a legacy Obsidian Markdown vault.
/// HARD REDLINE: strictly skips `95_Private`, `.obsidian`, `.git`, `98_Archive`, and generated files.
pub fn import_obsidian_vault(
    engine: &mut MemoryEngine,
    vault_root: &Path,
) -> Result<serde_json::Value> {
    let mut files_scanned = 0usize;
    let mut ops: Vec<CommitOp> = Vec::new();
    let mut persona_lines: Vec<String> = Vec::new();

    collect_markdown_files(vault_root, vault_root, &mut |rel, full| {
        files_scanned += 1;
        let Ok(raw) = std::fs::read_to_string(full) else {
            return;
        };
        let (tags, body) = strip_yaml_frontmatter(&raw);
        let rel_lower = rel.to_lowercase();

        // 40_Persona -> compile concise L0 persona slot + rule claims
        if rel_lower.starts_with("40_persona/") {
            let title = rel
                .rsplit('/')
                .next()
                .unwrap_or(&rel)
                .trim_end_matches(".md");
            let distilled = compact_note_body(body, 600);
            if !distilled.is_empty() {
                persona_lines.push(format!("[{title}] {distilled}"));
                ops.push(CommitOp::Add {
                    k: ClaimKind::Rule,
                    s: "global".into(),
                    c: format!("[persona:{title}] {distilled}"),
                    tags: [vec!["persona".into()], tags].concat(),
                    sup: Vec::new(),
                    dep: Vec::new(),
                    rel: Vec::new(),
                    ttl_s: None,
                    conf: Some(1.0),
                });
            }
            return;
        }

        let scope = if rel_lower.starts_with("10_projects/") {
            let slug = rel
                .split('/')
                .nth(1)
                .unwrap_or("general")
                .trim_end_matches(".md");
            format!("proj:{slug}")
        } else if rel_lower.starts_with("90_agent/") {
            "domain:agent-ops".into()
        } else if rel_lower.starts_with("30_resources/") {
            "domain:resources".into()
        } else {
            "global".into()
        };

        // Split by H2 atomic sections if present; otherwise distill whole note into compact claim
        let sections = split_h2_sections(body);
        let file_stem = rel
            .rsplit('/')
            .next()
            .unwrap_or(&rel)
            .trim_end_matches(".md");
        for (heading, sec_body) in sections {
            let clean = compact_note_body(&sec_body, 900);
            if clean.chars().count() < 20 {
                continue;
            }
            let kind = infer_kind(&heading, &rel_lower);
            let claim_text = if heading.is_empty() {
                format!("[{file_stem}] {clean}")
            } else {
                format!("[{file_stem} :: {heading}] {clean}")
            };
            ops.push(CommitOp::Add {
                k: kind,
                s: scope.clone(),
                c: claim_text,
                tags: tags.clone(),
                sup: Vec::new(),
                dep: Vec::new(),
                rel: Vec::new(),
                ttl_s: None,
                conf: Some(0.95),
            });
        }
    })?;

    if !persona_lines.is_empty() {
        let mut compiled = persona_lines.join("\n");
        if compiled.chars().count() > 1400 {
            compiled = compiled.chars().take(1400).collect();
        }
        ops.insert(
            0,
            CommitOp::L0Set {
                slot: "persona".into(),
                c: compiled,
                v: None,
            },
        );
    }

    let total_ops = ops.len();
    let mut imported = 0usize;
    let mut deduped = 0usize;
    if !ops.is_empty() {
        let resp = engine.commit(CommitReq { ops }, "vault-migrator")?;
        for r in resp.res {
            if r.dedup == Some(true) {
                deduped += 1;
            } else {
                imported += 1;
            }
        }
    }

    Ok(serde_json::json!({
        "vault": vault_root.display().to_string(),
        "active_md_files_scanned": files_scanned,
        "ops_generated": total_ops,
        "imported": imported,
        "deduped": deduped
    }))
}

fn collect_markdown_files(
    root: &Path,
    dir: &Path,
    visitor: &mut impl FnMut(String, &Path),
) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_lowercase();
        // Hard privacy & noise boundary: NEVER enter 95_Private, .obsidian, .git, 98_Archive
        if matches!(
            name.as_str(),
            "95_private"
                | ".obsidian"
                | ".git"
                | "98_archive"
                | ".claude"
                | ".githooks"
                | ".vscode"
        ) {
            continue;
        }
        if path.is_dir() {
            collect_markdown_files(root, &path, visitor)?;
        } else if name.ends_with(".md") {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            let rl = rel.to_lowercase();
            // Skip generated aggregate files
            if rl == "30_resources/fileindex/auto-knowledge-index.md"
                || rl == "40_persona/model/audit.md"
                || rl == "40_persona/model/candidates.md"
            {
                continue;
            }
            visitor(rel, &path);
        }
    }
    Ok(())
}

fn strip_yaml_frontmatter(raw: &str) -> (Vec<String>, &str) {
    let mut tags = Vec::new();
    if let Some(rest) = raw.strip_prefix("---") {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            for line in fm.lines() {
                let l = line.trim();
                if let Some(v) = l.strip_prefix("tags:") {
                    for t in v.trim().trim_matches(&['[', ']'][..]).split(',') {
                        let clean = t.trim().trim_matches(&['"', '\'', '#'][..]);
                        if !clean.is_empty() {
                            tags.push(clean.to_string());
                        }
                    }
                }
            }
            let after = &rest[end_idx + 4..];
            return (tags, after.trim_start());
        }
    }
    (tags, raw)
}

fn split_h2_sections(body: &str) -> Vec<(String, String)> {
    let mut sections = Vec::new();
    let mut cur_heading = String::new();
    let mut cur_buf = String::new();
    for line in body.lines() {
        if let Some(h) = line.strip_prefix("## ") {
            if !cur_buf.trim().is_empty() {
                sections.push((cur_heading.clone(), cur_buf.clone()));
            }
            cur_heading = h.trim().to_string();
            cur_buf.clear();
        } else {
            cur_buf.push_str(line);
            cur_buf.push('\n');
        }
    }
    if !cur_buf.trim().is_empty() {
        sections.push((cur_heading, cur_buf));
    }
    if sections.is_empty() && !body.trim().is_empty() {
        sections.push((String::new(), body.to_string()));
    }
    sections
}

fn compact_note_body(text: &str, max_chars: usize) -> String {
    let compact = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("---"))
        .collect::<Vec<_>>()
        .join(" ");
    if compact.chars().count() <= max_chars {
        compact
    } else {
        compact.chars().take(max_chars).collect()
    }
}

fn infer_kind(heading: &str, rel_lower: &str) -> ClaimKind {
    let h = heading.to_uppercase();
    if h.starts_with("RULE:") || rel_lower.starts_with("40_persona/") {
        ClaimKind::Rule
    } else if h.starts_with("ANTI-PATTERN:") || h.contains("PITFALL") || h.contains("踩坑") {
        ClaimKind::Pitfall
    } else if h.starts_with("WORKFLOW:") || h.contains("流程") {
        ClaimKind::Workflow
    } else if h.starts_with("DECISION:") || h.contains("架构") || h.contains("决策") {
        ClaimKind::Decision
    } else {
        ClaimKind::Fact
    }
}
