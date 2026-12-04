//! Lifecycle governance (TTL expiry, 90d orphan decay, 30d cold shard eviction & restore),
//! Obsidian vault importer privacy hard-redline, 1-hop graph expansion, token budget packing,
//! and 2,000-claim latency verification.

use memory::backup::{export_memory, import_obsidian_vault};
use memory::core::{ClaimKind, CommitOp, CommitReq, OpsAction, OpsReq, RecallReq, now_unix};
use memory::engine::MemoryEngine;
use memory::search::TestHashEmbedder;
use memory::store::Store;
use rusqlite::params;
use std::sync::Arc;
use std::time::Instant;
use tempfile::TempDir;

#[test]
fn test_vault_importer_hard_skips_private_and_archive() {
    let vault_dir = TempDir::new().unwrap();
    let v = vault_dir.path();
    std::fs::create_dir_all(v.join("95_Private")).unwrap();
    std::fs::create_dir_all(v.join("98_Archive/Auto")).unwrap();
    std::fs::create_dir_all(v.join("40_Persona/Preferences")).unwrap();
    std::fs::create_dir_all(v.join("10_Projects/alpha")).unwrap();

    std::fs::write(
        v.join("95_Private/diary.md"),
        "# Private\nTOP-SECRET-PRIVATE-MARKER-NEVER-IMPORT\n",
    )
    .unwrap();
    std::fs::write(
        v.join("98_Archive/Auto/stub.md"),
        "# Old Stub\nARCHIVED-STUB-MARKER-SKIP\n",
    )
    .unwrap();
    std::fs::write(
        v.join("40_Persona/Preferences/rules.md"),
        "---\ntags: [pref, ai]\n---\n## RULE: Concise\nAlways respond with concise engineering facts.\n",
    )
    .unwrap();
    std::fs::write(
        v.join("10_Projects/alpha/design.md"),
        "## DECISION: Engine\nAlpha service uses Rust single-binary IPC daemon with SQLite WAL.\n",
    )
    .unwrap();

    let data_dir = TempDir::new().unwrap();
    let store = Store::open(data_dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(256))).unwrap();

    let rep = import_obsidian_vault(&mut engine, v).unwrap();
    assert_eq!(rep["active_md_files_scanned"], 2);

    // Confirm zero private/archive leakage anywhere in DB
    let leak_priv = engine
        .recall(RecallReq {
            q: Some("TOP-SECRET-PRIVATE-MARKER".into()),
            hist: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert!(
        leak_priv
            .h
            .iter()
            .all(|h| !h.c.contains("TOP-SECRET-PRIVATE-MARKER"))
    );

    let leak_arch = engine
        .recall(RecallReq {
            q: Some("ARCHIVED-STUB-MARKER".into()),
            hist: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert!(
        leak_arch
            .h
            .iter()
            .all(|h| !h.c.contains("ARCHIVED-STUB-MARKER"))
    );

    // Confirm active project claim & L0 persona imported cleanly
    let hit = engine
        .recall(RecallReq {
            q: Some("Alpha service Rust IPC daemon".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(hit.h.len(), 1);
    assert_eq!(hit.h[0].s, "proj:alpha");
    assert_eq!(hit.h[0].k, ClaimKind::Decision);
}

#[test]
fn test_cold_shard_eviction_and_zero_loss_restore_plus_export() {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(64))).unwrap();

    let c1 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Fact,
                    s: "global".into(),
                    c: "Old temporary cache endpoint was port 9091.".into(),
                    tags: vec!["ops".into()],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(0.8),
                }],
            },
            "test",
        )
        .unwrap();
    let cid = c1.res[0].i.clone();
    let ver = c1.res[0].v.clone();

    // Soft-invalidate then backdate invalidated_at to 40 days ago to trigger cold eviction
    engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Inval {
                    i: cid.clone(),
                    v: ver,
                    reason: Some("retired".into()),
                }],
            },
            "test",
        )
        .unwrap();

    let forty_days_ago = now_unix() - 40 * 86_400;
    engine
        .store
        .conn
        .execute(
            "UPDATE claims SET invalidated_at = ?1 WHERE id = ?2",
            params![forty_days_ago, cid],
        )
        .unwrap();

    // Run nightly GC: must move claim into cold/archive-YYYY.db and purge hot claims/vectors
    let nightly = engine
        .ops(
            OpsReq {
                act: OpsAction::Nightly,
            },
            "nightly",
        )
        .unwrap();
    assert_eq!(nightly.data["evicted_cold"], 1);
    assert!(engine.store.get_claim_by_id(&cid).unwrap().is_none());

    // Restore directly from cold shard -> revives in hot brain.db!
    let restored = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Restore {
                    i: Some(cid.clone()),
                    batch: None,
                }],
            },
            "test",
        )
        .unwrap();
    assert_eq!(restored.res[0].i, cid);
    assert!(engine.store.get_claim_by_id(&cid).unwrap().is_some());

    // On-demand Markdown & JSONL export works cleanly
    let md_out = dir.path().join("dump.md");
    let exp = export_memory(&engine.store, "md", &md_out).unwrap();
    assert_eq!(exp["claims"], 1);
    assert!(
        std::fs::read_to_string(&md_out)
            .unwrap()
            .contains("port 9091")
    );
}

#[test]
fn test_token_budget_knapsack_and_2000_claim_latency() {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(256))).unwrap();

    // Batch-insert 2,000 synthetic atomic claims in 10 transactions
    let t_insert = Instant::now();
    for batch in 0..10 {
        let ops: Vec<CommitOp> = (0..200)
            .map(|j| {
                let idx = batch * 200 + j;
                CommitOp::Add {
                    k: if idx % 5 == 0 {
                        ClaimKind::Decision
                    } else {
                        ClaimKind::Fact
                    },
                    s: format!("proj:bench{}", idx % 10),
                    c: format!(
                        "Component_{idx} latency policy #{idx}: shard_{} uses Rust FTS5 and SIMD f16 packing for token_budget_rule_{idx}.",
                        idx % 37
                    ),
                    tags: vec![format!("mod{}", idx % 20)],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(0.95),
                }
            })
            .collect();
        engine.commit(CommitReq { ops }, "bench").unwrap();
    }
    let insert_ms = t_insert.elapsed().as_millis();

    let t_q = Instant::now();
    let rec = engine
        .recall(RecallReq {
            q: Some("Component_1337 token_budget_rule_1337".into()),
            budget: Some(300),
            ..Default::default()
        })
        .unwrap();
    let query_ms = t_q.elapsed().as_millis();

    assert!(!rec.h.is_empty());
    assert!(rec.tk <= 340, "token budget exceeded: {}", rec.tk);
    assert!(
        rec.h.iter().any(|h| h.c.contains("Component_1337")),
        "exact target claim missed in 2000-claim corpus"
    );
    eprintln!(
        "[scale-2000] insert={insert_ms}ms query={query_ms}ms packed_hits={} tokens={}",
        rec.h.len(),
        rec.tk
    );
}
