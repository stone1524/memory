//! Persistent per-data-dir configuration (`<data_dir>/config.toml`).
//!
//! Solves GUI IDE environment isolation (when hooks or desktop clients launch the daemon
//! without inheriting shell `MEMORY_LLM_API_KEY` exports). Environment variables always
//! take precedence over values stored in `config.toml`.

use crate::core::{MemoryError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryConfig {
    #[serde(default)]
    pub llm: LlmFileConfig,
    #[serde(default)]
    pub daemon: DaemonFileConfig,
    #[serde(default)]
    pub sync: SyncFileConfig,
    #[serde(default)]
    pub backup: BackupFileConfig,
    #[serde(default)]
    pub scopes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct LlmFileConfig {
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub base_url: String,
    #[serde(default)]
    pub api_key: String,
    #[serde(default)]
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DaemonFileConfig {
    #[serde(default = "default_true")]
    pub auto_distill: bool,
    #[serde(default)]
    pub idle_sleep_secs: u64,
    #[serde(default)]
    pub model: String,
}

impl Default for DaemonFileConfig {
    fn default() -> Self {
        Self {
            auto_distill: true,
            idle_sleep_secs: 0,
            model: String::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct SyncFileConfig {
    #[serde(default)]
    pub dir: String,
    #[serde(default)]
    pub device_id: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackupFileConfig {
    #[serde(default)]
    pub dir: String,
    #[serde(default)]
    pub export_dir: String,
}

fn default_true() -> bool {
    true
}

pub fn config_path(data_dir: &Path) -> PathBuf {
    data_dir.join("config.toml")
}

/// Load `<data_dir>/config.toml` if present; returns `MemoryConfig::default()` when absent.
pub fn load_config(data_dir: &Path) -> MemoryConfig {
    let p = config_path(data_dir);
    let Ok(raw) = std::fs::read_to_string(&p) else {
        return MemoryConfig::default();
    };
    parse_config_toml(&raw)
}

/// Save `<data_dir>/config.toml` atomically with `0600` permissions on Unix.
pub fn save_config(data_dir: &Path, cfg: &MemoryConfig) -> Result<PathBuf> {
    std::fs::create_dir_all(data_dir)?;
    let p = config_path(data_dir);
    let tmp = data_dir.join(".config.toml.tmp");
    let rendered = render_config_toml(cfg);
    std::fs::write(&tmp, rendered)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, &p)?;
    Ok(p)
}

/// Return a redacted JSON view suitable for `memory config show` and `memory doctor`.
pub fn redacted_config_json(cfg: &MemoryConfig, path: &Path) -> serde_json::Value {
    let masked_key = if cfg.llm.api_key.is_empty() {
        String::new()
    } else if cfg.llm.api_key.len() <= 8 {
        "***".to_string()
    } else {
        format!(
            "{}...{}",
            &cfg.llm.api_key[..4],
            &cfg.llm.api_key[cfg.llm.api_key.len() - 4..]
        )
    };
    serde_json::json!({
        "path": path.display().to_string(),
        "exists": path.exists(),
        "llm": {
            "provider": cfg.llm.provider,
            "base_url": cfg.llm.base_url,
            "api_key": masked_key,
            "api_key_set": !cfg.llm.api_key.is_empty(),
            "model": cfg.llm.model,
        },
        "daemon": {
            "auto_distill": cfg.daemon.auto_distill,
            "idle_sleep_secs": cfg.daemon.idle_sleep_secs,
            "model": cfg.daemon.model,
        },
        "sync": {
            "dir": cfg.sync.dir,
            "device_id": cfg.sync.device_id,
        },
        "backup": {
            "dir": cfg.backup.dir,
            "export_dir": cfg.backup.export_dir,
        },
        "scopes": cfg.scopes
    })
}

/// Apply a dotted key update such as `llm.model=gpt-4o-mini` or `daemon.auto_distill=false`.
pub fn set_config_key(cfg: &mut MemoryConfig, key: &str, value: &str) -> Result<()> {
    let raw_key = key.trim();
    let k = raw_key.to_ascii_lowercase();
    let v = value.trim();
    if let Some(path_part) = raw_key
        .strip_prefix("scopes.")
        .or_else(|| raw_key.strip_prefix("SCOPES."))
    {
        let norm_path = crate::scope::normalize_scope_path_key(path_part);
        if norm_path.is_empty() {
            return Err(MemoryError::InvalidArgs(
                "scopes.<path> requires non-empty path".into(),
            ));
        }
        if v.is_empty() {
            cfg.scopes.remove(&norm_path);
        } else {
            cfg.scopes.insert(norm_path, v.to_string());
        }
        return Ok(());
    }
    match k.as_str() {
        "llm.provider" => cfg.llm.provider = v.to_string(),
        "llm.base_url" => cfg.llm.base_url = v.to_string(),
        "llm.api_key" => cfg.llm.api_key = v.to_string(),
        "llm.model" => cfg.llm.model = v.to_string(),
        "daemon.auto_distill" => {
            cfg.daemon.auto_distill =
                matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
        }
        "daemon.idle_sleep_secs" => {
            cfg.daemon.idle_sleep_secs = v.parse::<u64>().map_err(|_| {
                MemoryError::InvalidArgs(format!("invalid integer for {key}: {value}"))
            })?;
        }
        "daemon.model" => cfg.daemon.model = v.to_string(),
        "sync.dir" => cfg.sync.dir = v.to_string(),
        "sync.device_id" => cfg.sync.device_id = v.to_string(),
        "backup.dir" => cfg.backup.dir = v.to_string(),
        "backup.export_dir" => cfg.backup.export_dir = v.to_string(),
        _ => {
            return Err(MemoryError::InvalidArgs(format!(
                "unknown config key `{key}`; valid keys: llm.provider, llm.base_url, llm.api_key, llm.model, daemon.auto_distill, daemon.idle_sleep_secs, daemon.model, sync.dir, sync.device_id, backup.dir, backup.export_dir, scopes.<path>"
            )));
        }
    }
    Ok(())
}

/// Deterministic zero-dependency TOML subset parser for `[section]` + `key = value` pairs.
pub fn parse_config_toml(raw: &str) -> MemoryConfig {
    let mut cfg = MemoryConfig::default();
    let mut section = String::new();

    for line in raw.lines() {
        let trimmed = strip_inline_comment(line).trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            section = trimmed[1..trimmed.len() - 1].trim().to_ascii_lowercase();
            continue;
        }
        let Some((k_raw, v_raw)) = trimmed.split_once('=') else {
            continue;
        };
        let val = parse_toml_scalar(v_raw.trim());
        if section == "scopes" {
            let k_unquoted = parse_toml_scalar(k_raw.trim());
            let norm = crate::scope::normalize_scope_path_key(&k_unquoted);
            if !norm.is_empty() && !val.trim().is_empty() {
                cfg.scopes.insert(norm, val.trim().to_string());
            }
            continue;
        }
        let key = k_raw.trim().to_ascii_lowercase();
        let full = if section.is_empty() {
            key
        } else {
            format!("{section}.{key}")
        };
        let _ = set_config_key(&mut cfg, &full, &val);
    }
    cfg
}

pub fn render_config_toml(cfg: &MemoryConfig) -> String {
    let mut out = String::new();
    out.push_str("# memory persistent configuration (env vars override these values)\n\n");
    out.push_str("[llm]\n");
    out.push_str(&format!("provider = {}\n", toml_quote(&cfg.llm.provider)));
    out.push_str(&format!("base_url = {}\n", toml_quote(&cfg.llm.base_url)));
    out.push_str(&format!("api_key = {}\n", toml_quote(&cfg.llm.api_key)));
    out.push_str(&format!("model = {}\n\n", toml_quote(&cfg.llm.model)));
    out.push_str("[daemon]\n");
    out.push_str(&format!("auto_distill = {}\n", cfg.daemon.auto_distill));
    out.push_str(&format!(
        "idle_sleep_secs = {}\n",
        cfg.daemon.idle_sleep_secs
    ));
    out.push_str(&format!("model = {}\n\n", toml_quote(&cfg.daemon.model)));
    out.push_str("[sync]\n");
    out.push_str(&format!("dir = {}\n", toml_quote(&cfg.sync.dir)));
    out.push_str(&format!(
        "device_id = {}\n\n",
        toml_quote(&cfg.sync.device_id)
    ));
    out.push_str("[backup]\n");
    out.push_str(&format!("dir = {}\n", toml_quote(&cfg.backup.dir)));
    out.push_str(&format!(
        "export_dir = {}\n",
        toml_quote(&cfg.backup.export_dir)
    ));
    if !cfg.scopes.is_empty() {
        out.push_str("\n[scopes]\n");
        for (path_key, scope_val) in &cfg.scopes {
            out.push_str(&format!(
                "{} = {}\n",
                toml_quote(path_key),
                toml_quote(scope_val)
            ));
        }
    }
    out
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn strip_inline_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_double {
            escaped = true;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '#' && !in_double && !in_single {
            return &line[..idx];
        }
    }
    line
}

fn parse_toml_scalar(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(ch) = chars.next() {
            if ch == '\\' {
                match chars.next() {
                    Some('\\') => out.push('\\'),
                    Some('"') => out.push('"'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(ch);
            }
        }
        out
    } else if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        raw[1..raw.len() - 1].to_string()
    } else {
        raw.to_string()
    }
}
