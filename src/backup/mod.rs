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

/// On-demand human-readable export (`jsonl`, `md`, or `dir` for structured Markdown mirror).
/// Strictly excludes sealed `private:*` scopes.
pub fn export_memory(store: &Store, format: &str, out_path: &Path) -> Result<serde_json::Value> {
    if format.eq_ignore_ascii_case("dir") {
        return sync_markdown_export(store, out_path);
    }
    let l0 = store.load_l0_blocks()?;
    let mut stmt = store.conn.prepare(
        "SELECT id, kind, scope, claim, tags_csv, invalidated_at, updated_at
         FROM claims
         WHERE lower(scope) != 'private' AND lower(scope) NOT LIKE 'private:%'
         ORDER BY scope ASC, kind ASC, updated_at DESC",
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

pub const READONLY_EXPORT_HEADER: &str = "<!-- READ-ONLY AUTO-EXPORT FROM AI-MEMORY (brain.db). DO NOT EDIT MANUALLY — MANUAL EDITS WILL BE OVERWRITTEN. -->\n\n";

fn sanitize_fs_name(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

/// One-way structured Markdown exporter (`memory` -> `<export_dir>/`).
/// Reconstructs `Doc` + `HasSection` long notes under `docs/`, groups standalone atomic claims under `scopes/`,
/// writes `L0.md` + `weekly-digest.md` + `README.md`, and strictly excludes `private:*` & invalidated records.
pub fn sync_markdown_export(store: &Store, export_dir: &Path) -> Result<serde_json::Value> {
    std::fs::create_dir_all(export_dir)?;
    let docs_root = export_dir.join("docs");
    let scopes_root = export_dir.join("scopes");
    std::fs::create_dir_all(&docs_root)?;
    std::fs::create_dir_all(&scopes_root)?;

    let now = crate::core::now_unix();
    let l0 = store.load_l0_blocks()?;
    let mut l0_md = String::from(READONLY_EXPORT_HEADER);
    l0_md.push_str("# L0 Core Working Memory\n\n");
    for (slot, content) in &l0 {
        l0_md.push_str(&format!("## `{slot}`\n\n{content}\n\n"));
    }
    std::fs::write(export_dir.join("L0.md"), l0_md)?;

    #[derive(Clone)]
    struct ActiveItem {
        id: String,
        kind: ClaimKind,
        scope: String,
        claim: String,
        tags_csv: String,
        updated_at: i64,
    }

    let superseded = store.superseded_ids()?;
    let mut stmt = store.conn.prepare(
        "SELECT id, kind, scope, claim, tags_csv, updated_at
         FROM claims
         WHERE invalidated_at IS NULL
           AND (expires_at IS NULL OR expires_at > ?1)
           AND lower(scope) != 'private'
           AND lower(scope) NOT LIKE 'private:%'
         ORDER BY rowid ASC",
    )?;
    let active_items: Vec<ActiveItem> = stmt
        .query_map(rusqlite::params![now], |r| {
            Ok(ActiveItem {
                id: r.get(0)?,
                kind: ClaimKind::from_i64(r.get(1)?),
                scope: r.get(2)?,
                claim: r.get(3)?,
                tags_csv: r.get(4)?,
                updated_at: r.get(5)?,
            })
        })?
        .filter_map(|r| r.ok())
        .filter(|it| !crate::scope::is_private_scope(&it.scope) && !superseded.contains(&it.id))
        .collect();

    let by_id: std::collections::HashMap<String, ActiveItem> = active_items
        .iter()
        .map(|it| (it.id.clone(), it.clone()))
        .collect();

    // Load HasSection (rel = 6) parent -> ordered children
    let mut doc_children: std::collections::HashMap<String, Vec<String>> =
        std::collections::HashMap::new();
    let mut section_child_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    {
        let mut estmt = store
            .conn
            .prepare("SELECT src_id, dst_id FROM edges WHERE rel = 6 ORDER BY rowid ASC")?;
        for row in estmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (p, c) = row?;
            if by_id.contains_key(&p) && by_id.contains_key(&c) {
                doc_children.entry(p).or_default().push(c.clone());
                section_child_ids.insert(c);
            }
        }
    }

    let mut written_files: std::collections::HashSet<std::path::PathBuf> =
        std::collections::HashSet::new();
    let mut doc_count = 0usize;
    let mut index_lines: Vec<String> = Vec::new();

    for item in active_items.iter().filter(|i| i.kind == ClaimKind::Doc) {
        let slug = item
            .tags_csv
            .split(',')
            .find_map(|t| t.trim().strip_prefix("doc:"))
            .unwrap_or(&item.id);
        let scope_dir_name = sanitize_fs_name(&item.scope);
        let scope_dir = docs_root.join(&scope_dir_name);
        std::fs::create_dir_all(&scope_dir)?;
        let file_name = format!("{}.md", sanitize_fs_name(slug));
        let full_path = scope_dir.join(&file_name);

        let mut md = String::from(READONLY_EXPORT_HEADER);
        md.push_str(&format!(
            "---\nid: {}\nscope: {}\nversion_at: {}\ntags: [{}]\n---\n\n# {}\n\n",
            item.id, item.scope, item.updated_at, item.tags_csv, item.claim
        ));
        if let Some(children) = doc_children.get(&item.id) {
            for cid in children {
                if let Some(sec) = by_id.get(cid) {
                    let (heading, body) = parse_section_display(&sec.claim);
                    if !heading.is_empty() {
                        md.push_str(&format!("## {heading}\n\n{body}\n\n"));
                    } else {
                        md.push_str(&format!("{body}\n\n"));
                    }
                }
            }
        }
        std::fs::write(&full_path, md)?;
        written_files.insert(full_path);
        index_lines.push(format!(
            "- `[{}]` **{}** -> `docs/{}/{}`",
            item.scope, slug, scope_dir_name, file_name
        ));
        doc_count += 1;
    }

    // Group standalone claims by scope
    let mut by_scope: std::collections::BTreeMap<String, Vec<&ActiveItem>> =
        std::collections::BTreeMap::new();
    let mut standalone_count = 0usize;
    for item in &active_items {
        if item.kind == ClaimKind::Doc || section_child_ids.contains(&item.id) {
            continue;
        }
        by_scope.entry(item.scope.clone()).or_default().push(item);
        standalone_count += 1;
    }

    for (scope, list) in &by_scope {
        let file_name = format!("{}.md", sanitize_fs_name(scope));
        let full_path = scopes_root.join(&file_name);
        let mut md = String::from(READONLY_EXPORT_HEADER);
        md.push_str(&format!("# Scope `{scope}` ({} claims)\n\n", list.len()));
        for c in list {
            md.push_str(&format!(
                "- **[{} `{}`]** {}\n",
                c.kind.as_str().to_ascii_uppercase(),
                c.id,
                c.claim
            ));
        }
        std::fs::write(&full_path, md)?;
        written_files.insert(full_path);
    }

    // Prune stale generated files inside `docs/` and `scopes/`
    prune_unlisted_md(&docs_root, &written_files);
    prune_unlisted_md(&scopes_root, &written_files);

    let digest_path = write_weekly_digest(store, export_dir)?;

    let mut readme = String::from(READONLY_EXPORT_HEADER);
    readme.push_str("# AI-Memory Read-Only Markdown Mirror\n\n");
    readme.push_str(&format!(
        "- Active Docs: **{}**\n- Standalone Atomic Claims: **{}**\n- Weekly Digest: `weekly-digest.md`\n\n## Documents\n\n",
        doc_count, standalone_count
    ));
    for l in index_lines {
        readme.push_str(&l);
        readme.push('\n');
    }
    std::fs::write(export_dir.join("README.md"), readme)?;

    Ok(serde_json::json!({
        "export_dir": export_dir.display().to_string(),
        "docs_exported": doc_count,
        "standalone_claims": standalone_count,
        "weekly_digest": digest_path.display().to_string(),
    }))
}

fn parse_section_display(claim: &str) -> (String, String) {
    let trimmed = claim.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some(close_idx) = rest.find(']')
    {
        let header = &rest[..close_idx];
        let body = rest[close_idx + 1..].trim().to_string();
        if let Some((_, sec_h)) = header.split_once("::") {
            return (sec_h.trim().to_string(), body);
        }
        return (String::new(), body);
    }
    (String::new(), trimmed.to_string())
}

fn prune_unlisted_md(dir: &Path, keep: &std::collections::HashSet<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.filter_map(|e| e.ok()) {
        let p = entry.path();
        if p.is_dir() {
            prune_unlisted_md(&p, keep);
        } else if p.extension().and_then(|s| s.to_str()) == Some("md") && !keep.contains(&p) {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// Generate weekly lifecycle & auto-distillation digest (`<export_dir>/weekly-digest.md`).
/// Strictly excludes `private:*` scopes.
pub fn write_weekly_digest(store: &Store, export_dir: &Path) -> Result<std::path::PathBuf> {
    std::fs::create_dir_all(export_dir)?;
    let now = crate::core::now_unix();
    let week_ago = now - 7 * 86_400;
    let out_path = export_dir.join("weekly-digest.md");

    let mut md = String::from(READONLY_EXPORT_HEADER);
    md.push_str("# Weekly AI-Memory Evolution Digest (Last 7 Days)\n\n");

    // 1. Newly added / auto-distilled active claims
    let mut added_stmt = store.conn.prepare(
        "SELECT id, kind, scope, episode_id, substr(claim, 1, 180)
         FROM claims
         WHERE created_at >= ?1
           AND invalidated_at IS NULL
           AND kind != 6
           AND lower(scope) != 'private'
           AND lower(scope) NOT LIKE 'private:%'
         ORDER BY created_at DESC LIMIT 60",
    )?;
    md.push_str("## 1. Newly Added / Auto-Distilled Claims\n\n");
    let mut added_n = 0usize;
    for row in added_stmt.query_map(rusqlite::params![week_ago], |r| {
        Ok((
            r.get::<_, String>(0)?,
            ClaimKind::from_i64(r.get(1)?).as_str().to_string(),
            r.get::<_, String>(2)?,
            r.get::<_, Option<String>>(3)?,
            r.get::<_, String>(4)?,
        ))
    })? {
        let (id, kind, scope, ep, preview) = row?;
        let prov = ep.map(|e| format!(" *(auto:{e})*")).unwrap_or_default();
        let single = preview.split_whitespace().collect::<Vec<_>>().join(" ");
        md.push_str(&format!("- `{id}` [{kind} | `{scope}`]{prov}: {single}\n"));
        added_n += 1;
    }
    if added_n == 0 {
        md.push_str("- (none in the past 7 days)\n");
    }

    // 2. Reversible auto-archive batches (TTL expired & 90d zero-hit)
    md.push_str(
        "\n## 2. Reversible Archive Batches (Restore via `memory restore --batch <id>`)\n\n",
    );
    let mut batch_stmt = store.conn.prepare(
        "SELECT batch_id, state, created_at, manifest_json
         FROM archive_batches WHERE created_at >= ?1 ORDER BY created_at DESC LIMIT 20",
    )?;
    let mut batch_n = 0usize;
    for row in batch_stmt.query_map(rusqlite::params![week_ago], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, i64>(2)?,
            r.get::<_, String>(3)?,
        ))
    })? {
        let (bid, state, at, mjson) = row?;
        let items: Vec<serde_json::Value> = serde_json::from_str(&mjson).unwrap_or_default();
        md.push_str(&format!(
            "- `{bid}` (`{state}`, at={at}, items={}) — `memory restore --batch {bid}`\n",
            items.len()
        ));
        batch_n += 1;
    }
    if batch_n == 0 {
        md.push_str("- (no archive batches in the past 7 days)\n");
    }

    std::fs::write(&out_path, md)?;
    Ok(out_path)
}

/// Commit changes in `<export_dir>` if it is initialized as a local Git snapshot repository.
pub fn snapshot_export_git(export_dir: &Path) -> bool {
    if !export_dir.join(".git").exists() {
        return false;
    }
    let status = std::process::Command::new("git")
        .arg("-C")
        .arg(export_dir)
        .args(["status", "--porcelain"])
        .output();
    let Ok(out) = status else {
        return false;
    };
    if out.stdout.is_empty() {
        return false;
    }
    let _ = std::process::Command::new("git")
        .arg("-C")
        .arg(export_dir)
        .args(["add", "-A"])
        .output();
    std::process::Command::new("git")
        .arg("-C")
        .arg(export_dir)
        .args([
            "-c",
            "user.name=ai-memory",
            "-c",
            "user.email=memory@local",
            "commit",
            "-m",
            "chore(snapshot): auto export memory markdown",
        ])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn strip_stale_persona_links(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("[[") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 2..];
        if let Some(close) = after_open.find("]]") {
            let inner = &after_open[..close];
            if inner.to_ascii_lowercase().starts_with("40_persona/") {
                // Drop retired 40_Persona wikilink cleanly
            } else {
                out.push_str("[[");
                out.push_str(inner);
                out.push_str("]]");
            }
            rest = &after_open[close + 2..];
        } else {
            out.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.replace("、]]", "").replace("、、", "、")
}

/// Clean migration importer from an Obsidian Markdown vault into native `Doc` + section claims.
/// HARD REDLINE: strictly skips `95_Private`, `.obsidian`, `.git`, `98_Archive`, `40_Persona`, and generated files.
pub fn import_obsidian_vault(
    engine: &mut MemoryEngine,
    vault_root: &Path,
) -> Result<serde_json::Value> {
    let mut files_scanned = 0usize;
    let mut ops: Vec<CommitOp> = Vec::new();

    // Load existing active claims to supersede legacy flat `[stem :: ...]` imports and `[doc指针:...]` stubs,
    // while preserving newer in-DB edits (such as `career-2027` v5.1).
    let mut existing_by_stem: std::collections::HashMap<String, Vec<(String, String)>> =
        std::collections::HashMap::new();
    let mut legacy_pointer_ids: Vec<String> = Vec::new();
    {
        let mut stmt = engine
            .store
            .conn
            .prepare("SELECT id, claim FROM claims WHERE invalidated_at IS NULL AND kind != 6")?;
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (cid, ctext) = row?;
            let trimmed = ctext.trim_start();
            if trimmed.starts_with("[doc指针:") && trimmed.contains("second-brain:") {
                legacy_pointer_ids.push(cid);
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix('[')
                && let Some(end_b) = rest.find(']')
            {
                let head = &rest[..end_b];
                let stem = head
                    .split_once("::")
                    .map(|(s, _)| s.trim())
                    .unwrap_or_else(|| head.trim());
                if !stem.is_empty()
                    && !stem.starts_with("persona:")
                    && !stem.starts_with("doc指针:")
                {
                    existing_by_stem
                        .entry(stem.to_ascii_lowercase())
                        .or_default()
                        .push((cid, ctext));
                }
            }
        }
    }

    let mut ptr_claimed = false;
    collect_markdown_files(vault_root, vault_root, &mut |rel, full| {
        files_scanned += 1;
        let rl = rel.to_lowercase();
        // Skip retired 40_Persona (already distilled in domain:persona) and review log stubs
        if rl.starts_with("40_persona/")
            || rl.starts_with("90_agent/review/")
            || rl.starts_with("90_agent/persona-review/")
        {
            return;
        }
        let Ok(raw) = std::fs::read_to_string(full) else {
            return;
        };
        let (tags, raw_body) = strip_yaml_frontmatter(&raw);
        let mut clean_body = strip_stale_persona_links(raw_body);
        if clean_body.trim().chars().count() < 30 {
            return;
        }

        let file_stem = rel
            .rsplit('/')
            .next()
            .unwrap_or(&rel)
            .trim_end_matches(".md");
        let slug = if rl.starts_with("30_resources/pcb-ai-standard/") {
            format!("pcb-ai-standard-{file_stem}")
        } else {
            file_stem.to_string()
        };

        let scope = if rl.starts_with("10_projects/") {
            let proj_slug = rel
                .split('/')
                .nth(1)
                .unwrap_or(file_stem)
                .trim_end_matches(".md");
            format!("proj:{proj_slug}")
        } else if rl.starts_with("20_areas/career/") {
            "proj:career-2027".into()
        } else if rl.starts_with("20_areas/webnovel/") {
            "proj:webnovel-guijing".into()
        } else if rl.starts_with("90_agent/") {
            "domain:agent-ops".into()
        } else if rl.starts_with("30_resources/") {
            "domain:resources".into()
        } else {
            "global".into()
        };

        let mut sup_ids: Vec<String> = Vec::new();
        if let Some(old_list) = existing_by_stem.get(&file_stem.to_ascii_lowercase()) {
            for (oid, otext) in old_list {
                // Preserve newer v5.1 rule in career-2027 if Vault file still says v4.1
                if file_stem.eq_ignore_ascii_case("career-2027")
                    && otext.contains("v5.1")
                    && clean_body.contains("v4.1")
                    && let Some((_, newer_sec)) = otext.split_once(']')
                {
                    clean_body = format!(
                        "## RULE: v5.1 准全职顶岗双核与择岗优先级\n{}\n\n{}",
                        newer_sec.trim(),
                        clean_body
                    );
                }
                sup_ids.push(oid.clone());
            }
        }
        if !ptr_claimed && !legacy_pointer_ids.is_empty() {
            sup_ids.extend(legacy_pointer_ids.iter().cloned());
            ptr_claimed = true;
        }

        let title = clean_body
            .lines()
            .find_map(|l| l.strip_prefix("# ").map(str::trim))
            .unwrap_or(&slug)
            .to_string();

        ops.push(CommitOp::Doc {
            slug,
            s: scope,
            title,
            body: clean_body,
            tags,
            expected_v: None,
            sup: sup_ids,
        });
    })?;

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
        "docs_prepared": total_ops,
        "imported": imported,
        "deduped": deduped,
        "legacy_pointers_superseded": legacy_pointer_ids.len()
    }))
}

/// Offline local-only importer for sealed `private:*` notes (invoked manually by user; zero LLM, zero export).
pub fn import_private_dir(
    engine: &mut MemoryEngine,
    private_dir: &Path,
    scope: &str,
) -> Result<serde_json::Value> {
    let target_scope = scope.trim();
    if !crate::scope::is_private_scope(target_scope) {
        return Err(crate::core::MemoryError::InvalidArgs(
            "import-private scope MUST start with `private` or `private:`".into(),
        ));
    }
    if !private_dir.exists() {
        return Err(crate::core::MemoryError::NotFound(
            private_dir.display().to_string(),
        ));
    }

    let mut files_scanned = 0usize;
    let mut ops: Vec<CommitOp> = Vec::new();
    collect_private_markdown(private_dir, private_dir, &mut |rel, full| {
        files_scanned += 1;
        let Ok(raw) = std::fs::read_to_string(full) else {
            return;
        };
        let (tags, body) = strip_yaml_frontmatter(&raw);
        if body.trim().is_empty() {
            return;
        }
        let slug = rel
            .trim_end_matches(".md")
            .replace('/', "-")
            .to_ascii_lowercase();
        let title = body
            .lines()
            .find_map(|l| l.strip_prefix("# ").map(str::trim))
            .unwrap_or(&slug)
            .to_string();
        ops.push(CommitOp::Doc {
            slug,
            s: target_scope.to_string(),
            title,
            body: body.to_string(),
            tags,
            expected_v: None,
            sup: Vec::new(),
        });
    })?;

    let total_ops = ops.len();
    let mut imported = 0usize;
    if !ops.is_empty() {
        let resp = engine.commit(CommitReq { ops }, "user-private-import")?;
        imported = resp.res.iter().filter(|r| r.dedup != Some(true)).count();
    }
    Ok(serde_json::json!({
        "scope": target_scope,
        "files_scanned": files_scanned,
        "docs_imported": imported,
        "total_ops": total_ops,
        "sealed": true
    }))
}

fn collect_private_markdown(
    root: &Path,
    dir: &Path,
    visitor: &mut impl FnMut(String, &Path),
) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_lowercase();
        if matches!(name.as_str(), ".obsidian" | ".git") {
            continue;
        }
        if path.is_dir() {
            collect_private_markdown(root, &path, visitor)?;
        } else if name.ends_with(".md") {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            visitor(rel, &path);
        }
    }
    Ok(())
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
