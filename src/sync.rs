//! Serverless multi-device End-to-End Encrypted (E2EE) Append-Only Op-Log Sync (`memory sync`).
//!
//! Each device writes immutable encrypted delta frames to:
//!   `<sync_dir>/devices/<device_id>/<000001>.sbo`
//! Format: `SBO1\x01` (5B) || `salt` (16B) || `nonce` (12B) || `ChaCha20Poly1305(zstd(SyncFrame))`.
//!
//! Because devices never write to the same file, `<sync_dir>` can be safely synced via
//! OneDrive, iCloud, Syncthing, Dropbox, or a private Git repo with zero SQLite WAL lock conflicts.

use crate::core::{ClaimKind, EdgeRel, MemoryError, Result, now_unix};
use crate::engine::MemoryEngine;
use crate::store::Store;
use argon2::Argon2;
use chacha20poly1305::{
    ChaCha20Poly1305, Nonce,
    aead::{Aead, KeyInit},
};
use rand::RngCore;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};

const SYNC_MAGIC: &[u8; 5] = b"SBO1\x01";
const SALT_LEN: usize = 16;
const NONCE_LEN: usize = 12;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SyncClaim {
    id: String,
    kind: i64,
    scope: String,
    claim: String,
    tags_csv: String,
    token_est: i64,
    confidence: f64,
    valid_from: i64,
    expires_at: Option<i64>,
    invalidated_at: Option<i64>,
    version: String,
    hit_count: i64,
    last_hit_at: Option<i64>,
    created_at: i64,
    updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SyncEdge {
    src_id: String,
    rel: i64,
    dst_id: String,
    created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SyncL0 {
    slot: String,
    content: String,
    token_est: i64,
    version: String,
    updated_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SyncFrame {
    version: u8,
    device_id: String,
    seq: u64,
    created_at: i64,
    claims: Vec<SyncClaim>,
    edges: Vec<SyncEdge>,
    l0: Vec<SyncL0>,
}

fn derive_sync_key(passphrase: &str, salt: &[u8; SALT_LEN]) -> Result<[u8; 32]> {
    if passphrase.len() < 8 {
        return Err(MemoryError::Crypto(
            "sync passphrase (MEMORY_SYNC_KEY) must be at least 8 characters".into(),
        ));
    }
    let mut key = [0u8; 32];
    Argon2::default()
        .hash_password_into(passphrase.as_bytes(), salt, &mut key)
        .map_err(|e| MemoryError::Crypto(format!("argon2 sync kdf failed: {e}")))?;
    Ok(key)
}

fn encrypt_frame(frame: &SyncFrame, passphrase: &str) -> Result<Vec<u8>> {
    let json_bytes = serde_json::to_vec(frame)
        .map_err(|e| MemoryError::Crypto(format!("serialize sync frame failed: {e}")))?;
    let compressed = zstd::encode_all(json_bytes.as_slice(), 6)
        .map_err(|e| MemoryError::Crypto(format!("zstd compress sync frame failed: {e}")))?;
    let mut salt = [0u8; SALT_LEN];
    let mut nonce_bytes = [0u8; NONCE_LEN];
    rand::thread_rng().fill_bytes(&mut salt);
    rand::thread_rng().fill_bytes(&mut nonce_bytes);

    let key = derive_sync_key(passphrase, &salt)?;
    let cipher = ChaCha20Poly1305::new((&key).into());
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), compressed.as_ref())
        .map_err(|e| MemoryError::Crypto(format!("aead encrypt sync frame failed: {e}")))?;

    let mut blob = Vec::with_capacity(SYNC_MAGIC.len() + SALT_LEN + NONCE_LEN + ciphertext.len());
    blob.extend_from_slice(SYNC_MAGIC);
    blob.extend_from_slice(&salt);
    blob.extend_from_slice(&nonce_bytes);
    blob.extend_from_slice(&ciphertext);
    Ok(blob)
}

fn decrypt_frame(blob: &[u8], passphrase: &str) -> Result<SyncFrame> {
    let header_len = SYNC_MAGIC.len() + SALT_LEN + NONCE_LEN;
    if blob.len() <= header_len || &blob[..SYNC_MAGIC.len()] != SYNC_MAGIC {
        return Err(MemoryError::Crypto(
            "invalid sync frame magic or truncated .sbo file".into(),
        ));
    }
    let mut salt = [0u8; SALT_LEN];
    salt.copy_from_slice(&blob[SYNC_MAGIC.len()..SYNC_MAGIC.len() + SALT_LEN]);
    let nonce_start = SYNC_MAGIC.len() + SALT_LEN;
    let nonce = Nonce::from_slice(&blob[nonce_start..header_len]);
    let ciphertext = &blob[header_len..];

    let key = derive_sync_key(passphrase, &salt)?;
    let cipher = ChaCha20Poly1305::new((&key).into());
    let compressed = cipher.decrypt(nonce, ciphertext).map_err(|_| {
        MemoryError::Crypto("sync frame decryption FAILED: wrong key or tampered .sbo".into())
    })?;
    let raw = zstd::decode_all(compressed.as_slice())
        .map_err(|e| MemoryError::Crypto(format!("zstd decompress sync frame failed: {e}")))?;
    serde_json::from_slice(&raw)
        .map_err(|e| MemoryError::Crypto(format!("corrupt sync frame json: {e}")))
}

/// Return or generate a stable per-device 12-hex ID (honoring `config.toml [sync].device_id`).
pub fn ensure_device_id(store: &Store) -> Result<String> {
    let cfg = crate::config::load_config(&store.data_dir);
    if !cfg.sync.device_id.trim().is_empty() {
        return Ok(cfg.sync.device_id.trim().to_string());
    }
    if let Some(id) = store.get_kv("sync_device_id")? {
        if !id.trim().is_empty() {
            return Ok(id);
        }
    }
    let mut bytes = [0u8; 6];
    rand::thread_rng().fill_bytes(&mut bytes);
    let id = format!("dev_{}", hex::encode(bytes));
    store.set_kv("sync_device_id", &id)?;
    Ok(id)
}

/// Push local claims/edges/L0 deltas since the last watermark into a new immutable encrypted `.sbo` frame.
pub fn sync_push(store: &Store, sync_dir: &Path, passphrase: &str) -> Result<serde_json::Value> {
    let device_id = ensure_device_id(store)?;
    let last_seq: u64 = store
        .get_kv("sync_push_seq")?
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let last_ts: i64 = store
        .get_kv("sync_push_ts")?
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let claims: Vec<SyncClaim> = {
        let mut stmt = store.conn.prepare(
            "SELECT id, kind, scope, claim, tags_csv, token_est, confidence,
                    valid_from, expires_at, invalidated_at, version, hit_count,
                    last_hit_at, created_at, updated_at
             FROM claims
             WHERE updated_at > ?1
               AND lower(scope) != 'private'
               AND lower(scope) NOT LIKE 'private:%'
             ORDER BY updated_at ASC",
        )?;
        stmt.query_map(params![last_ts], |r| {
            Ok(SyncClaim {
                id: r.get(0)?,
                kind: r.get(1)?,
                scope: r.get(2)?,
                claim: r.get(3)?,
                tags_csv: r.get(4)?,
                token_est: r.get(5)?,
                confidence: r.get(6)?,
                valid_from: r.get(7)?,
                expires_at: r.get(8)?,
                invalidated_at: r.get(9)?,
                version: r.get(10)?,
                hit_count: r.get(11)?,
                last_hit_at: r.get(12)?,
                created_at: r.get(13)?,
                updated_at: r.get(14)?,
            })
        })?
        .filter_map(|r| r.ok())
        .filter(|c| !crate::scope::is_private_scope(&c.scope))
        .collect()
    };

    let private_ids: std::collections::HashSet<String> = {
        let mut stmt = store.conn.prepare(
            "SELECT id FROM claims WHERE lower(scope) = 'private' OR lower(scope) LIKE 'private:%'",
        )?;
        stmt.query_map([], |r| r.get::<_, String>(0))?
            .filter_map(|r| r.ok())
            .collect()
    };

    let edges: Vec<SyncEdge> = {
        let mut stmt = store.conn.prepare(
            "SELECT src_id, rel, dst_id, created_at FROM edges WHERE created_at > ?1 ORDER BY created_at ASC",
        )?;
        stmt.query_map(params![last_ts], |r| {
            Ok(SyncEdge {
                src_id: r.get(0)?,
                rel: r.get(1)?,
                dst_id: r.get(2)?,
                created_at: r.get(3)?,
            })
        })?
        .filter_map(|r| r.ok())
        .filter(|e| !private_ids.contains(&e.src_id) && !private_ids.contains(&e.dst_id))
        .collect()
    };

    let l0: Vec<SyncL0> = {
        let mut stmt = store.conn.prepare(
            "SELECT slot, content, token_est, version, updated_at FROM core_blocks WHERE updated_at > ?1",
        )?;
        stmt.query_map(params![last_ts], |r| {
            Ok(SyncL0 {
                slot: r.get(0)?,
                content: r.get(1)?,
                token_est: r.get(2)?,
                version: r.get(3)?,
                updated_at: r.get(4)?,
            })
        })?
        .filter_map(|r| r.ok())
        .collect()
    };

    if claims.is_empty() && edges.is_empty() && l0.is_empty() {
        return Ok(json!({
            "action": "push",
            "device_id": device_id,
            "pushed": false,
            "seq": last_seq,
            "note": "no new local deltas since last sync"
        }));
    }

    let max_ts = claims
        .iter()
        .map(|c| c.updated_at)
        .chain(edges.iter().map(|e| e.created_at))
        .chain(l0.iter().map(|b| b.updated_at))
        .max()
        .unwrap_or_else(now_unix);

    let next_seq = last_seq + 1;
    let frame = SyncFrame {
        version: 1,
        device_id: device_id.clone(),
        seq: next_seq,
        created_at: now_unix(),
        claims,
        edges,
        l0,
    };

    let blob = encrypt_frame(&frame, passphrase)?;
    let dev_dir = sync_dir.join("devices").join(&device_id);
    std::fs::create_dir_all(&dev_dir)?;
    let frame_path = dev_dir.join(format!("{next_seq:06}.sbo"));
    let tmp_path = dev_dir.join(format!(".{next_seq:06}.sbo.tmp"));
    std::fs::write(&tmp_path, &blob)?;
    std::fs::rename(&tmp_path, &frame_path)?;

    store.set_kv("sync_push_seq", &next_seq.to_string())?;
    store.set_kv("sync_push_ts", &max_ts.to_string())?;

    Ok(json!({
        "action": "push",
        "device_id": device_id,
        "pushed": true,
        "seq": next_seq,
        "frame": frame_path.display().to_string(),
        "bytes": blob.len(),
        "claims": frame.claims.len(),
        "edges": frame.edges.len(),
        "l0": frame.l0.len()
    }))
}

/// Pull and merge all unapplied remote `.sbo` frames using conflict-free LWW + set-union semantics.
pub fn sync_pull(
    engine: &mut MemoryEngine,
    sync_dir: &Path,
    passphrase: &str,
) -> Result<serde_json::Value> {
    let local_device = ensure_device_id(&engine.store)?;
    let devices_root = sync_dir.join("devices");
    if !devices_root.exists() {
        return Ok(json!({
            "action": "pull",
            "device_id": local_device,
            "frames_applied": 0,
            "claims_merged": 0,
            "edges_merged": 0,
            "l0_merged": 0
        }));
    }

    let mut frames_applied = 0usize;
    let mut claims_merged = 0usize;
    let mut edges_merged = 0usize;
    let mut l0_merged = 0usize;
    let mut remote_devices = Vec::new();

    for entry in std::fs::read_dir(&devices_root)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let remote_id = entry.file_name().to_string_lossy().to_string();
        if remote_id == local_device {
            continue;
        }
        let wm_key = format!("sync_pull_seq:{remote_id}");
        let last_pulled: u64 = engine
            .store
            .get_kv(&wm_key)?
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let mut sbo_files: Vec<(u64, PathBuf)> = std::fs::read_dir(entry.path())?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("sbo"))
            .filter_map(|p| {
                let stem = p.file_stem()?.to_str()?;
                let seq = stem.parse::<u64>().ok()?;
                if seq > last_pulled {
                    Some((seq, p))
                } else {
                    None
                }
            })
            .collect();
        sbo_files.sort_by_key(|(seq, _)| *seq);

        if sbo_files.is_empty() {
            continue;
        }
        remote_devices.push(remote_id.clone());

        let mut max_seq_applied = last_pulled;
        for (seq, path) in sbo_files {
            let blob = std::fs::read(&path)?;
            let frame = decrypt_frame(&blob, passphrase)?;

            let tx = engine.store.conn.transaction()?;
            for c in &frame.claims {
                let existing: Option<(i64, i64, String, String, String)> = tx
                    .query_row(
                        "SELECT rowid, updated_at, claim, scope, tags_csv FROM claims WHERE id = ?1",
                        params![c.id],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                    )
                    .ok();
                match existing {
                    None => {
                        let _ = ClaimKind::from_i64(c.kind); // validate enum range
                        tx.execute(
                            "INSERT INTO claims(
                                id, kind, scope, claim, tags_csv, token_est, confidence,
                                valid_from, expires_at, invalidated_at, version, hit_count,
                                last_hit_at, created_at, updated_at
                            ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15)",
                            params![
                                c.id,
                                c.kind,
                                c.scope,
                                c.claim,
                                c.tags_csv,
                                c.token_est,
                                c.confidence,
                                c.valid_from,
                                c.expires_at,
                                c.invalidated_at,
                                c.version,
                                c.hit_count,
                                c.last_hit_at,
                                c.created_at,
                                c.updated_at
                            ],
                        )?;
                        let rowid = tx.last_insert_rowid();
                        Store::insert_fts_row(&tx, rowid, &c.claim, &c.scope, &c.tags_csv)?;
                        claims_merged += 1;
                    }
                    Some((rowid, local_upd, old_claim, old_scope, old_tags)) => {
                        if c.updated_at > local_upd {
                            Store::delete_fts_row(&tx, rowid, &old_claim, &old_scope, &old_tags)?;
                            tx.execute(
                                "UPDATE claims SET
                                    kind = ?2, scope = ?3, claim = ?4, tags_csv = ?5,
                                    token_est = ?6, confidence = ?7, valid_from = ?8,
                                    expires_at = ?9, invalidated_at = ?10, version = ?11,
                                    hit_count = MAX(hit_count, ?12),
                                    last_hit_at = COALESCE(MAX(last_hit_at, ?13), last_hit_at, ?13),
                                    updated_at = ?14
                                 WHERE id = ?1",
                                params![
                                    c.id,
                                    c.kind,
                                    c.scope,
                                    c.claim,
                                    c.tags_csv,
                                    c.token_est,
                                    c.confidence,
                                    c.valid_from,
                                    c.expires_at,
                                    c.invalidated_at,
                                    c.version,
                                    c.hit_count,
                                    c.last_hit_at,
                                    c.updated_at
                                ],
                            )?;
                            Store::insert_fts_row(&tx, rowid, &c.claim, &c.scope, &c.tags_csv)?;
                            // Clear stale vector so reindex_vectors(false) re-embeds updated text
                            tx.execute("DELETE FROM vectors WHERE claim_id = ?1", params![c.id])?;
                            claims_merged += 1;
                        }
                    }
                }
            }

            for e in &frame.edges {
                let _ = EdgeRel::from_i64(e.rel);
                let inserted = tx.execute(
                    "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                    params![e.src_id, e.rel, e.dst_id, e.created_at],
                )?;
                edges_merged += inserted;
            }

            for b in &frame.l0 {
                let local_upd: i64 = tx
                    .query_row(
                        "SELECT updated_at FROM core_blocks WHERE slot = ?1",
                        params![b.slot],
                        |r| r.get(0),
                    )
                    .unwrap_or(0);
                if b.updated_at > local_upd {
                    tx.execute(
                        "INSERT INTO core_blocks(slot, content, token_est, version, updated_at)
                         VALUES(?1, ?2, ?3, ?4, ?5)
                         ON CONFLICT(slot) DO UPDATE SET
                           content = excluded.content,
                           token_est = excluded.token_est,
                           version = excluded.version,
                           updated_at = excluded.updated_at",
                        params![b.slot, b.content, b.token_est, b.version, b.updated_at],
                    )?;
                    l0_merged += 1;
                }
            }

            Store::bump_generation(&tx)?;
            Store::append_audit_in_tx(
                &tx,
                "sync-pull",
                "sync_pull",
                &format!("{remote_id}#{seq}"),
                true,
                None,
            )?;
            tx.commit()?;

            max_seq_applied = max_seq_applied.max(seq);
            frames_applied += 1;
        }
        engine.store.set_kv(&wm_key, &max_seq_applied.to_string())?;
    }

    if frames_applied > 0 {
        let _ = engine.reindex_vectors(false);
        engine.refresh_etag()?;
    }

    Ok(json!({
        "action": "pull",
        "device_id": local_device,
        "remote_devices": remote_devices,
        "frames_applied": frames_applied,
        "claims_merged": claims_merged,
        "edges_merged": edges_merged,
        "l0_merged": l0_merged
    }))
}

/// Inspect local push watermark and discovered remote devices/pending frames.
pub fn sync_status(store: &Store, sync_dir: &Path) -> Result<serde_json::Value> {
    let device_id = ensure_device_id(store)?;
    let push_seq: u64 = store
        .get_kv("sync_push_seq")?
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let push_ts: i64 = store
        .get_kv("sync_push_ts")?
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let pending_local_claims: i64 = store
        .conn
        .query_row(
            "SELECT COUNT(*) FROM claims WHERE updated_at > ?1",
            params![push_ts],
            |r| r.get(0),
        )
        .unwrap_or(0);

    let mut remotes = Vec::new();
    let devices_root = sync_dir.join("devices");
    if devices_root.exists() {
        for entry in std::fs::read_dir(&devices_root)? {
            let entry = entry?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let rid = entry.file_name().to_string_lossy().to_string();
            if rid == device_id {
                continue;
            }
            let last_pulled: u64 = store
                .get_kv(&format!("sync_pull_seq:{rid}"))?
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let mut max_remote = 0u64;
            let mut pending = 0usize;
            for f in std::fs::read_dir(entry.path())?.filter_map(|x| x.ok()) {
                if let Some(stem) = f.path().file_stem().and_then(|s| s.to_str()) {
                    if let Ok(seq) = stem.parse::<u64>() {
                        max_remote = max_remote.max(seq);
                        if seq > last_pulled {
                            pending += 1;
                        }
                    }
                }
            }
            remotes.push(json!({
                "device_id": rid,
                "last_pulled_seq": last_pulled,
                "latest_remote_seq": max_remote,
                "pending_frames": pending
            }));
        }
    }

    Ok(json!({
        "action": "status",
        "sync_dir": sync_dir.display().to_string(),
        "device_id": device_id,
        "local_push_seq": push_seq,
        "pending_local_claims": pending_local_claims,
        "remotes": remotes
    }))
}
