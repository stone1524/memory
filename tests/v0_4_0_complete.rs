use half::f16;
use memory::config::{
    MemoryConfig, load_config, redacted_config_json, save_config, set_config_key,
};
use memory::core::{ClaimKind, CommitOp, CommitReq, RecallReq};
use memory::engine::MemoryEngine;
use memory::eval::run_builtin_eval;
use memory::ipc::dispatch_daemon_async;
use memory::northbound::hooks::extract_transcript_delta;
use memory::northbound::http::{embedded_ui_html, load_or_create_http_token, serve_http};
use memory::northbound::mcp::mcp_tools_list;
use memory::rules_sync::run_sync_rules;
use memory::search::{Embedder, TestHashEmbedder, dot_f16_f32, dot_f16_f32_scalar};
use memory::southbound::{
    DistilledClaim, LlmConfig, PairVerdict, apply_compaction_plan, apply_pair_adjudications,
};
use memory::store::Store;
use memory::sync::{sync_pull, sync_push, sync_status};
use std::collections::HashMap;
use std::sync::atomic::AtomicI64;
use std::sync::{Arc, RwLock};
use tempfile::TempDir;
use tokio::sync::{Mutex, Notify};

#[test]
fn test_simd_dot_parity_across_dimensions() {
    for dim in [0usize, 1, 3, 7, 8, 15, 16, 17, 31, 64, 384, 768] {
        let a: Vec<f16> = (0..dim)
            .map(|i| f16::from_f32((((i * 37) % 100) as f32 - 50.0) / 50.0))
            .collect();
        let b: Vec<f32> = (0..dim)
            .map(|i| (((i * 53) % 100) as f32 - 50.0) / 50.0)
            .collect();
        let simd = dot_f16_f32(&a, &b);
        let scalar = dot_f16_f32_scalar(&a, &b);
        assert!(
            (simd - scalar).abs() < 1e-3,
            "SIMD/scalar mismatch at dim={dim}: simd={simd} scalar={scalar}"
        );
    }
}

#[test]
fn test_config_toml_roundtrip_and_redaction() {
    let dir = TempDir::new().unwrap();
    let mut cfg = MemoryConfig::default();
    set_config_key(&mut cfg, "llm.provider", "openai").unwrap();
    set_config_key(
        &mut cfg,
        "llm.base_url",
        "http://127.0.0.1:11434/v1/chat/completions",
    )
    .unwrap();
    set_config_key(&mut cfg, "llm.api_key", "sk-secret1234567890abcd").unwrap();
    set_config_key(&mut cfg, "llm.model", "deepseek-v4.1-flash").unwrap();
    set_config_key(&mut cfg, "daemon.auto_distill", "false").unwrap();
    set_config_key(&mut cfg, "daemon.idle_sleep_secs", "900").unwrap();
    set_config_key(&mut cfg, "sync.dir", r"E:\OneDrive\AI-Memory-Sync").unwrap();
    set_config_key(&mut cfg, "sync.device_id", "dev_workstation").unwrap();

    let path = save_config(dir.path(), &cfg).unwrap();
    let loaded = load_config(dir.path());
    assert_eq!(loaded, cfg);

    let view = redacted_config_json(&loaded, &path);
    assert_eq!(view["llm"]["api_key_set"], true);
    assert!(
        !view["llm"]["api_key"]
            .as_str()
            .unwrap()
            .contains("secret1234")
    );

    // Resolve should work from config.toml even without env vars (localhost endpoint)
    let resolved = LlmConfig::from_env_or_config(dir.path());
    assert!(resolved.is_some());
}

#[test]
fn test_antigravity_transcript_noise_filtering_and_xml_strip() {
    let dir = TempDir::new().unwrap();
    let tp = dir.path().join("transcript.jsonl");
    let lines = [
        r#"{"step_index":0,"type":"USER_INPUT","content":"<USER_REQUEST>\nAlways use single-file SQLite WAL for memory.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nnoisy metadata should be stripped\n</ADDITIONAL_METADATA>"}"#,
        r#"{"step_index":1,"type":"SYSTEM_MESSAGE","content":"<SYSTEM_MESSAGE>hook injected context</SYSTEM_MESSAGE>"}"#,
        r#"{"step_index":2,"type":"PLANNER_RESPONSE","content":"Confirmed: SQLite WAL mode with PRAGMA synchronous=NORMAL is enabled."}"#,
        r#"{"step_index":3,"type":"GENERIC","content":"Created At: 2026-12-04\nShowing lines 1-800 of giant raw file dump that must be skipped"}"#,
    ]
    .join("\n");
    std::fs::write(&tp, lines).unwrap();

    let (delta, off) = extract_transcript_delta(&tp, 0);
    assert!(off > 0);
    assert!(delta.contains("Always use single-file SQLite WAL"));
    assert!(delta.contains("PRAGMA synchronous=NORMAL"));
    assert!(!delta.contains("noisy metadata should be stripped"));
    assert!(!delta.contains("giant raw file dump"));
    assert!(!delta.contains("hook injected context"));
}

#[tokio::test]
async fn test_fused_boot_context_single_ipc() {
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb.clone()).unwrap();
    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::L0Set {
                        slot: "rules".into(),
                        c: "Never delete claims physically.".into(),
                        v: None,
                    },
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "proj:demo".into(),
                        c: "Always run clippy -D warnings before pushing.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                ],
            },
            "test",
        )
        .unwrap();
    let etag = Arc::new(RwLock::new(engine.current_boot_etag()));
    let shared = Arc::new(Mutex::new(engine));

    let res = dispatch_daemon_async(
        &shared,
        &emb,
        &etag,
        "__boot_context",
        serde_json::json!({ "scope": "proj:demo", "budget": 220 }),
        "hook-test",
        None,
    )
    .await
    .unwrap();
    assert!(
        res["boot"]["l0"]["rules"]
            .as_str()
            .unwrap()
            .contains("Never delete")
    );
    assert_eq!(res["recall"]["h"].as_array().unwrap().len(), 1);
}

#[test]
fn test_weighted_fts_explain_and_mcp_schema_budget() {
    // 1. Verify MCP tools/list invariant strictly holds: 4 tools, < 8,000 bytes
    let tools = mcp_tools_list();
    let list = tools["tools"].as_array().unwrap();
    assert_eq!(list.len(), 4, "must strictly preserve 4 MCP primitives");
    let schema_bytes = serde_json::to_string(&tools).unwrap().len();
    assert!(
        schema_bytes < 8_000,
        "MCP tools/list schema exceeded 8000 bytes: {schema_bytes}"
    );
    // `explain` must NOT leak into MCP schema
    assert!(
        !serde_json::to_string(&tools)
            .unwrap()
            .contains("\"explain\"")
    );

    // 2. Verify `--explain` populates per-channel breakdown & exact identifier boost
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();
    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "proj:memory".into(),
                        c: "Use dot_f16_f32_avx2_f16c for SIMD vector acceleration on x86_64."
                            .into(),
                        tags: vec!["path:src/search/*.rs".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Fact,
                        s: "proj:memory".into(),
                        c: "General vector math background note.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(0.8),
                    },
                ],
            },
            "test",
        )
        .unwrap();

    let resp = engine
        .recall(RecallReq {
            q: Some("dot_f16_f32_avx2_f16c SIMD".into()),
            scope: Some("proj:memory".into()),
            files: Some(vec!["src/search/mod.rs".into()]),
            explain: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert!(!resp.h.is_empty());
    let top = &resp.h[0];
    assert!(top.c.contains("dot_f16_f32_avx2_f16c"));
    let ex = top.ex.as_ref().expect("explain payload missing");
    assert!(ex.ident_boost > 1.0);
    assert!(ex.path_boost > 1.0);
}

#[test]
fn test_cold_tier_federated_hist_search() {
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();

    let r = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Add {
                    k: ClaimKind::Fact,
                    s: "proj:legacy".into(),
                    c: "Ancient quantum flux capacitor calibration constant is 42.7.".into(),
                    tags: vec!["archive-test".into()],
                    sup: vec![],
                    dep: vec![],
                    rel: vec![],
                    ttl_s: None,
                    conf: Some(0.9),
                }],
            },
            "test",
        )
        .unwrap();
    let cid = r.res[0].i.clone();

    // Mark invalidated 40 days ago so nightly evicts it to cold/archive-YYYYMM.db
    let old_ts = memory::core::now_unix() - 40 * 86_400;
    engine
        .store
        .conn
        .execute(
            "UPDATE claims SET invalidated_at = ?1, updated_at = ?1 WHERE id = ?2",
            rusqlite::params![old_ts, cid],
        )
        .unwrap();
    let rep = engine.store.run_nightly_maintenance("test").unwrap();
    assert_eq!(rep.evicted_to_cold, 1);

    // Hot recall (hist=false) must NOT return it
    let hot = engine
        .recall(RecallReq {
            q: Some("quantum flux capacitor".into()),
            hist: Some(false),
            ..Default::default()
        })
        .unwrap();
    assert!(hot.h.is_empty());

    // Federated cold recall (hist=true) by text MUST find it with cold=Some(true)
    let cold_txt = engine
        .recall(RecallReq {
            q: Some("quantum flux capacitor".into()),
            hist: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(cold_txt.h.len(), 1);
    assert_eq!(cold_txt.h[0].i, cid);
    assert_eq!(cold_txt.h[0].cold, Some(true));

    // Direct ID lookup with hist=true MUST also find it in cold archive
    let cold_id = engine
        .recall(RecallReq {
            ids: Some(vec![cid.clone()]),
            hist: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(cold_id.h.len(), 1);
    assert_eq!(cold_id.h[0].cold, Some(true));
}

#[test]
fn test_sibling_doc_exemption_compact_and_adjudicate_guardrail() {
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();

    // 1. Sibling sections from same imported report `[pilot-report :: ...]` should NOT flag heuristic conflict
    let r = engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Fact,
                        s: "proj:rag".into(),
                        c: "[pilot-report :: Round 1] benchmark recall score measured on test corpus with local embeddings alpha".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(0.9),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Fact,
                        s: "proj:rag".into(),
                        c: "[pilot-report :: Round 2] benchmark recall score measured on test corpus with local embeddings beta".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(0.9),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "proj:rag".into(),
                        c: "Human authored hard rule: never disable SHA-256 verification.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                ],
            },
            "human-user",
        )
        .unwrap();
    let fact1_id = r.res[0].i.clone();
    let fact2_id = r.res[1].i.clone();
    let rule_id = r.res[2].i.clone();

    let scan = engine.scan_conflicts(20).unwrap();
    assert_eq!(scan["near_count"].as_u64().unwrap(), 0);

    // 2. Compaction plan supersedes old verbose claim cleanly
    let created = apply_compaction_plan(
        &mut engine,
        &fact1_id,
        "proj:rag",
        vec![DistilledClaim {
            k: ClaimKind::Decision,
            s: "proj:rag".into(),
            c: "Round 1 baseline recall established on local embeddings.".into(),
            tags: vec!["compacted".into()],
            valid_days: None,
        }],
        "compact",
    )
    .unwrap();
    assert_eq!(created, 1);
    assert!(engine.store.superseded_ids().unwrap().contains(&fact1_id));

    // 3. Pair adjudication protects human-authored Rule (downgrades SupersedeA -> Contradict)
    let mut verdicts = HashMap::new();
    verdicts.insert(0usize, PairVerdict::SupersedeA);
    let adj = apply_pair_adjudications(
        &mut engine,
        &[(rule_id.clone(), fact2_id.clone())],
        &verdicts,
        "adjudicate",
    )
    .unwrap();
    assert_eq!(adj["human_rules_protected"].as_u64().unwrap(), 1);
    assert_eq!(adj["contradicted"].as_u64().unwrap(), 1);
    assert!(!engine.store.superseded_ids().unwrap().contains(&rule_id));
}

#[test]
fn test_builtin_eval_golden_gate() {
    let dir = TempDir::new().unwrap();
    let summary = run_builtin_eval(dir.path()).unwrap();
    assert_eq!(summary.cases, 6);
    assert_eq!(summary.recall_at_5, 1.0, "misses: {:?}", summary.misses);
    assert!(summary.mrr >= 0.85);
}

#[test]
fn test_sync_rules_idempotent_projection() {
    let db_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(db_dir.path()).unwrap(), emb).unwrap();
    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "global".into(),
                        c: "Zero physical deletion in all storage layers.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Pitfall,
                        s: "proj:demo".into(),
                        c: "Avoid multi-quote commands under Windows cmd /c.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                ],
            },
            "test",
        )
        .unwrap();

    // Seed pre-existing human content in AGENTS.md
    let agents_p = repo_dir.path().join("AGENTS.md");
    std::fs::write(&agents_p, "# Custom Repo Guide\nKeep this untouched.\n").unwrap();

    // Dry run must NOT modify disk
    let dry = run_sync_rules(
        &mut engine,
        repo_dir.path(),
        &["agents".into(), "cursor".into()],
        Some("proj:demo"),
        600,
        true,
    )
    .unwrap();
    assert_eq!(dry["files"][0]["status"], "dry_run");
    assert!(
        !repo_dir
            .path()
            .join(".cursor/rules/memory-rules.mdc")
            .exists()
    );

    // Real run updates AGENTS.md (preserving human header) and creates Cursor MDC
    let first = run_sync_rules(
        &mut engine,
        repo_dir.path(),
        &["agents".into(), "cursor".into()],
        Some("proj:demo"),
        600,
        false,
    )
    .unwrap();
    assert_eq!(first["files"][0]["status"], "updated");
    assert_eq!(first["files"][1]["status"], "created");
    let agents_txt = std::fs::read_to_string(&agents_p).unwrap();
    assert!(agents_txt.contains("Keep this untouched."));
    assert!(agents_txt.contains("Zero physical deletion"));
    assert!(agents_txt.contains("Avoid multi-quote commands"));
    let cursor_txt =
        std::fs::read_to_string(repo_dir.path().join(".cursor/rules/memory-rules.mdc")).unwrap();
    assert!(cursor_txt.contains("alwaysApply: true"));

    // Second run must be strictly idempotent (`unchanged`)
    let second = run_sync_rules(
        &mut engine,
        repo_dir.path(),
        &["agents".into(), "cursor".into()],
        Some("proj:demo"),
        600,
        false,
    )
    .unwrap();
    assert_eq!(second["files"][0]["status"], "unchanged");
    assert_eq!(second["files"][1]["status"], "unchanged");
}

#[test]
fn test_serverless_e2ee_multi_device_sync_and_tamper_rejection() {
    let dev_a_dir = TempDir::new().unwrap();
    let dev_b_dir = TempDir::new().unwrap();
    let shared_sync_dir = TempDir::new().unwrap();
    let key = "super-secret-sync-passphrase-2026";

    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut eng_a =
        MemoryEngine::open(Store::open(dev_a_dir.path()).unwrap(), emb.clone()).unwrap();
    let mut eng_b = MemoryEngine::open(Store::open(dev_b_dir.path()).unwrap(), emb).unwrap();

    // Device A commits L0 + claim
    let c_res = eng_a
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::L0Set {
                        slot: "focus".into(),
                        c: "v0.4.0 E2EE sync verification".into(),
                        v: None,
                    },
                    CommitOp::Add {
                        k: ClaimKind::Decision,
                        s: "proj:sync".into(),
                        c: "Sync frames use ChaCha20-Poly1305 encrypted .sbo files.".into(),
                        tags: vec!["e2ee".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                ],
            },
            "device-a",
        )
        .unwrap();
    let cid = c_res.res[1].i.clone();

    // Device A pushes encrypted delta frame
    let push_a = sync_push(&eng_a.store, shared_sync_dir.path(), key).unwrap();
    assert_eq!(push_a["pushed"], true);
    assert_eq!(push_a["claims"], 1);
    assert_eq!(push_a["l0"], 1);

    // Status on Device B sees 1 pending remote frame
    let st_b = sync_status(&eng_b.store, shared_sync_dir.path()).unwrap();
    assert_eq!(st_b["remotes"][0]["pending_frames"], 1);

    // Wrong key MUST fail closed
    assert!(sync_pull(&mut eng_b, shared_sync_dir.path(), "wrong-passphrase-999").is_err());

    // Correct key merges seamlessly on Device B
    let pull_b = sync_pull(&mut eng_b, shared_sync_dir.path(), key).unwrap();
    assert_eq!(pull_b["frames_applied"], 1);
    assert_eq!(pull_b["claims_merged"], 1);
    assert_eq!(pull_b["l0_merged"], 1);

    // Device B can immediately recall the synced claim & L0
    let hit = eng_b.store.get_claim_by_id(&cid).unwrap().unwrap();
    assert!(hit.claim.contains("ChaCha20-Poly1305"));
    assert_eq!(
        eng_b.store.load_l0_blocks().unwrap().get("focus").unwrap(),
        "v0.4.0 E2EE sync verification"
    );

    // Tampered .sbo frame MUST fail AEAD verification
    let frame_path = push_a["frame"].as_str().unwrap();
    let mut tampered = std::fs::read(frame_path).unwrap();
    let last_idx = tampered.len() - 1;
    tampered[last_idx] ^= 0xFF;
    let dev_c_dir = TempDir::new().unwrap();
    let emb_c: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut eng_c = MemoryEngine::open(Store::open(dev_c_dir.path()).unwrap(), emb_c).unwrap();
    std::fs::write(frame_path, &tampered).unwrap();
    assert!(sync_pull(&mut eng_c, shared_sync_dir.path(), key).is_err());
}

#[tokio::test]
async fn test_embedded_ui_console_and_http_graph_routes() {
    let html = embedded_ui_html();
    assert!(html.contains("memory — Local AI Memory Kernel Console"));
    assert!(
        !html.contains("https://cdn."),
        "UI must be 100% zero-CDN self-contained"
    );

    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut eng = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb.clone()).unwrap();
    eng.commit(
        CommitReq {
            ops: vec![CommitOp::Add {
                k: ClaimKind::Rule,
                s: "global".into(),
                c: "UI test rule claim.".into(),
                tags: vec![],
                sup: vec![],
                dep: vec![],
                rel: vec![],
                ttl_s: None,
                conf: Some(1.0),
            }],
        },
        "test",
    )
    .unwrap();
    let token = load_or_create_http_token(dir.path()).unwrap();
    let etag = Arc::new(RwLock::new(eng.current_boot_etag()));
    let shared = Arc::new(Mutex::new(eng));
    let active = Arc::new(AtomicI64::new(memory::core::now_unix()));
    let shutdown = Arc::new(Notify::new());

    // Pick a free ephemeral loopback port
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    let sd_clone = shutdown.clone();
    let d_path = dir.path().to_path_buf();
    let handle = tokio::spawn(async move {
        let _ = serve_http(d_path, port, shared, emb, etag, active, sd_clone).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;

    let client = reqwest::Client::new();
    let ui_resp = client
        .get(format!("http://127.0.0.1:{port}/ui"))
        .send()
        .await
        .unwrap();
    assert_eq!(ui_resp.status(), 200);
    assert!(ui_resp.text().await.unwrap().contains("Claim Graph"));

    // Unauthenticated /v1/graph MUST return 401
    let unauth = client
        .get(format!("http://127.0.0.1:{port}/v1/graph"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);

    // Authenticated /v1/graph returns nodes + edges
    let graph: serde_json::Value = client
        .get(format!("http://127.0.0.1:{port}/v1/graph"))
        .bearer_auth(&token)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(graph["nodes"].as_array().unwrap().len(), 1);

    shutdown.notify_waiters();
    let _ = handle.await;
}
