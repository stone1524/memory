//! Canonical contract & security test exemplar for `memory`.

use memory::backup::{create_encrypted_backup, restore_encrypted_backup};
use memory::core::{
    BootReq, ClaimKind, CommitOp, CommitReq, MemoryError, OpsAction, OpsReq, RecallReq,
};
use memory::engine::MemoryEngine;
use memory::northbound::mcp::mcp_tools_list;
use memory::search::TestHashEmbedder;
use memory::store::Store;
use std::sync::Arc;
use tempfile::TempDir;

fn make_engine() -> (TempDir, MemoryEngine) {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let embedder = Arc::new(TestHashEmbedder::new(64));
    let engine = MemoryEngine::open(store, embedder).unwrap();
    (dir, engine)
}

#[test]
fn test_boot_etag_short_circuit_and_l0_update() {
    let (_dir, mut engine) = make_engine();
    let b1 = engine.boot(BootReq::default()).unwrap();
    assert_eq!(b1.u, 1);
    assert!(b1.uc.is_none());

    // Exact ETag match returns minimal unchanged envelope
    let b2 = engine
        .boot(BootReq {
            etag: Some(b1.e.clone()),
            scope: None,
        })
        .unwrap();
    assert_eq!(b2.uc, Some(true));
    assert!(b2.l0.is_none());

    // L0 mutation bumps ETag
    let c = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::L0Set {
                    slot: "persona".into(),
                    c: "Prefer Rust single-binary zero-prose memory.".into(),
                    v: None,
                }],
            },
            "test",
        )
        .unwrap();
    assert_ne!(c.e, b1.e);
    let b3 = engine.boot(BootReq::default()).unwrap();
    assert_eq!(
        b3.l0.unwrap().get("persona").map(String::as_str),
        Some("Prefer Rust single-binary zero-prose memory.")
    );
}

#[test]
fn test_hybrid_bilingual_recall_supersession_and_version_lock() {
    let (_dir, mut engine) = make_engine();

    // 1. Add initial Chinese/English mixed decision
    let r1 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Decision,
                    s: "proj:memory".into(),
                    c: "存储引擎采用 SQLite WAL 单文件方案，彻底抛弃 Markdown 文件同步税。".into(),
                    tags: vec!["architecture".into(), "sqlite".into()],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(1.0),
                }],
            },
            "neon",
        )
        .unwrap();
    let id1 = r1.res[0].i.clone();
    let v1 = r1.res[0].v.clone();

    // 2. Bilingual query hits the claim and carries untrusted boundary `u: 1`
    let rec = engine
        .recall(RecallReq {
            q: Some("SQLite 单文件 抛弃 Markdown".into()),
            scope: Some("proj:memory".into()),
            budget: Some(400),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(rec.u, 1);
    assert_eq!(rec.h.len(), 1);
    assert_eq!(rec.h[0].i, id1);

    // 3. Wrong version lock MUST fail with VERSION_CONFLICT carrying actual_v
    let err = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Set {
                    i: id1.clone(),
                    v: "deadbeef".into(),
                    c: Some("bad overwrite".into()),
                    k: None,
                    s: None,
                    tags: None,
                    conf: None,
                }],
            },
            "neon",
        )
        .unwrap_err();
    match err {
        MemoryError::VersionConflict { actual, .. } => assert_eq!(actual, v1),
        other => panic!("expected VersionConflict, got {other:?}"),
    }

    // 4. Exact duplicate in same scope auto-dedups instead of duplicating
    let dup = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Decision,
                    s: "proj:memory".into(),
                    c: "存储引擎采用 SQLite WAL 单文件方案，彻底抛弃 Markdown 文件同步税。".into(),
                    tags: vec!["sqlite".into()],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: None,
                }],
            },
            "neon",
        )
        .unwrap();
    assert_eq!(dup.res[0].i, id1);
    assert_eq!(dup.res[0].dedup, Some(true));

    // 5. Superseding hides the old claim from default recall, while hist=true reveals it
    let r2 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Decision,
                    s: "proj:memory".into(),
                    c: "存储引擎升级为热库 brain.db 叠加按年冷分片归档库 cold/archive-YYYY.db。"
                        .into(),
                    tags: vec!["sqlite".into()],
                    sup: vec![id1.clone()],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(1.0),
                }],
            },
            "neon",
        )
        .unwrap();
    let id2 = r2.res[0].i.clone();

    let active_rec = engine
        .recall(RecallReq {
            q: Some("存储引擎 SQLite".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(active_rec.h.iter().any(|h| h.i == id2));
    assert!(!active_rec.h.iter().any(|h| h.i == id1));

    let hist_rec = engine
        .recall(RecallReq {
            q: Some("存储引擎 SQLite".into()),
            hist: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert!(hist_rec.h.iter().any(|h| h.i == id1));

    // 6. Verify SHA-256 audit chain integrity
    let audit = engine
        .ops(
            OpsReq {
                act: OpsAction::VerifyAudit,
            },
            "neon",
        )
        .unwrap();
    assert_eq!(audit.data["ok"], true);
}

#[test]
fn test_encrypted_backup_roundtrip_and_tamper_rejection() {
    let (dir, mut engine) = make_engine();
    engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Rule,
                    s: "global".into(),
                    c: "Never push unencrypted SQLite files to remote git repositories.".into(),
                    tags: vec!["security".into()],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(1.0),
                }],
            },
            "sec",
        )
        .unwrap();

    let key = "super-strong-passphrase-2026";
    let rep = create_encrypted_backup(&engine.store, key, None).unwrap();
    let snap_path = std::path::PathBuf::from(rep["snapshot"].as_str().unwrap());
    let raw = std::fs::read(&snap_path).unwrap();
    // Plaintext claim MUST NOT appear in encrypted snapshot
    assert!(
        !String::from_utf8_lossy(&raw).contains("unencrypted SQLite"),
        "plaintext leaked into .sbk snapshot!"
    );

    // Valid restore succeeds and preserves audit chain
    let restore_dir = TempDir::new().unwrap();
    let restored = restore_encrypted_backup(&snap_path, key, restore_dir.path()).unwrap();
    assert_eq!(restored["audit_chain_ok"], true);

    // Wrong key fails
    assert!(restore_encrypted_backup(&snap_path, "wrong-key-9999", restore_dir.path()).is_err());

    // 1-bit tamper fails AEAD authentication
    let mut tampered = raw.clone();
    let last = tampered.len() - 1;
    tampered[last] ^= 0x01;
    let tampered_path = dir.path().join("tampered.sbk");
    std::fs::write(&tampered_path, tampered).unwrap();
    assert!(restore_encrypted_backup(&tampered_path, key, restore_dir.path()).is_err());
}

#[test]
fn test_mcp_tool_surface_is_compact_and_preserves_enums() {
    let list = mcp_tools_list();
    let tools = list["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 4);
    let compact_bytes = serde_json::to_string(&list).unwrap().len();
    // Legacy 15-tool Python server was 29,432 bytes (~7,745 tokens); target <= 8,000 bytes (< 2,100 tokens)
    assert!(
        compact_bytes < 8_000,
        "MCP tools/list schema bloated to {compact_bytes} bytes"
    );
    let list_str = serde_json::to_string(&list).unwrap();
    // Verify real enums & tagged ops survive into JSON Schema
    assert!(list_str.contains("decision"));
    assert!(list_str.contains("verify_audit"));
    assert!(list_str.contains("l0_set"));
}
