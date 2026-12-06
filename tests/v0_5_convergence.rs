use axum::{Json, Router, routing::post};
use memory::backup::{
    export_memory, import_private_dir, sync_markdown_export, write_weekly_digest,
};
use memory::config::{MemoryConfig, load_config, save_config, set_config_key};
use memory::core::{
    BootReq, ClaimKind, CommitOp, CommitReq, MemoryError, OpsAction, OpsReq, RecallReq,
    estimate_tokens,
};
use memory::engine::{MemoryEngine, strip_query_wrapper};
use memory::eval::{EvalCase, run_eval};
use memory::northbound::connector::{
    ConnectMode, HooksMode, connect_clients_at_home, inspect_client_drift_at,
};
use memory::northbound::hooks::{extract_transcript_delta, format_session_start_context};
use memory::northbound::mcp::mcp_tools_list;
use memory::rules_sync::run_sync_rules;
use memory::scope::resolve_workspace_scope;
use memory::search::{Embedder, LexicalOnlyEmbedder, TestHashEmbedder};
use memory::southbound::{
    DistilledClaim, LlmConfig, probe_gray_zone_candidates, run_compact_claims, run_distill_batch,
};
use memory::store::Store;
use memory::sync::{sync_pull, sync_push};
use rusqlite::params;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;
use tempfile::TempDir;

#[tokio::test]
async fn test_sealed_private_scope_all_8_channels() {
    let dir = TempDir::new().unwrap();
    let priv_src = TempDir::new().unwrap();
    std::fs::write(
        priv_src.path().join("ledger.md"),
        "# 私密账本\n\n## FACT: 家庭底牌\n银行存款与应急金私密锚点 AlphaSecret999，严禁外泄。\n",
    )
    .unwrap();

    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb.clone()).unwrap();

    // Import private directory into `private:vault` + add public claims
    let imp = import_private_dir(&mut engine, priv_src.path(), "private:vault").unwrap();
    assert_eq!(imp["sealed"], true);
    assert!(imp["docs_imported"].as_u64().unwrap() >= 1);

    // Reject non-private scope in `import_private_dir`
    assert!(import_private_dir(&mut engine, priv_src.path(), "proj:leak").is_err());

    let pub_resp = engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "proj:memory".into(),
                        c: "Public rule: always verify SHA-256 audit chain.".into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "private:vault".into(),
                        c: "Private rule BetaSecret888 must never leak toAGENTS or recall.".into(),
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
    let priv_id = pub_resp.res[1].i.clone();

    // Channel 1: Unfiltered recall, text recall, non-strict private recall, & direct ID lookup without strict private
    let r_unfiltered = engine.recall(RecallReq::default()).unwrap();
    assert!(
        r_unfiltered
            .h
            .iter()
            .all(|h| !h.c.contains("AlphaSecret999") && !h.c.contains("BetaSecret888"))
    );

    let r_text = engine
        .recall(RecallReq {
            q: Some("AlphaSecret999 BetaSecret888".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(r_text.h.is_empty());

    let r_nonstrict = engine
        .recall(RecallReq {
            q: Some("AlphaSecret999".into()),
            scope: Some("private:vault".into()),
            strict_scope: Some(false),
            ..Default::default()
        })
        .unwrap();
    assert!(r_nonstrict.h.is_empty());

    let r_by_id_blocked = engine
        .recall(RecallReq {
            ids: Some(vec![priv_id.clone()]),
            ..Default::default()
        })
        .unwrap();
    assert!(r_by_id_blocked.h.is_empty());

    // Positive check: strict_scope=true OR `=private:vault` DOES read private scope
    let r_strict = engine
        .recall(RecallReq {
            q: Some("AlphaSecret999".into()),
            scope: Some("private:vault".into()),
            strict_scope: Some(true),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(r_strict.h.len(), 1);

    let r_eq_prefix = engine
        .recall(RecallReq {
            ids: Some(vec![priv_id]),
            scope: Some("=private:vault".into()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(r_eq_prefix.h.len(), 1);

    // Channel 2: proj:* Dual-Tier recall excludes private:*
    let r_proj = engine
        .recall(RecallReq {
            scope: Some("proj:memory".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(r_proj.h.iter().all(|h| !h.s.starts_with("private")));

    // Channel 3: `mem_boot` scope counts never list `private:*`
    let boot = engine.boot(BootReq::default()).unwrap();
    let scopes = boot.scopes.as_ref().unwrap();
    assert!(!scopes.keys().any(|k| k.starts_with("private")));

    // Channel 4: `SessionStart` formatting never injects `private:*`
    let ctx = format_session_start_context(&boot, &r_strict, Some("private:vault"));
    if let Some(s) = ctx {
        assert!(!s.contains("AlphaSecret999"));
        assert!(!s.contains("BetaSecret888"));
    }

    // Channel 5: `sync-rules` never projects `private:*`
    let rules_dir = TempDir::new().unwrap();
    let _ = run_sync_rules(
        &mut engine,
        rules_dir.path(),
        &["agents".into()],
        Some("private:vault"),
        600,
        false,
    )
    .unwrap();
    let agents_md = std::fs::read_to_string(rules_dir.path().join("AGENTS.md")).unwrap();
    assert!(!agents_md.contains("BetaSecret888"));

    // Channel 6: `probe_gray_zone_candidates` & `run_compact_claims` exclude `private:*`
    let cands = vec![DistilledClaim {
        k: ClaimKind::Rule,
        s: "private:vault".into(),
        c: "BetaSecret888 duplicate probe".into(),
        tags: vec![],
        valid_days: None,
    }];
    let gray = probe_gray_zone_candidates(&engine, &cands, &[Some(vec![0.1; 64])]);
    assert!(gray.is_empty());

    let dummy_llm = LlmConfig {
        provider: "dry-run".into(),
        base_url: String::new(),
        api_key: String::new(),
        model: String::new(),
    };
    let compact_preview = run_compact_claims(&mut engine, &dummy_llm, 5, 50, true)
        .await
        .unwrap();
    let preview_str = serde_json::to_string(&compact_preview).unwrap();
    assert!(!preview_str.contains("AlphaSecret999"));
    assert!(!preview_str.contains("BetaSecret888"));

    // Channel 7: `scan_conflicts` excludes `private:*`
    let conflicts = engine
        .ops(
            OpsReq {
                act: OpsAction::Conflicts,
            },
            "test",
        )
        .unwrap();
    let conf_str = serde_json::to_string(&conflicts.data).unwrap();
    assert!(!conf_str.contains("AlphaSecret999"));
    assert!(!conf_str.contains("BetaSecret888"));

    // Channel 8: `export_memory`, `sync_markdown_export`, `write_weekly_digest`, and `sync_push` exclude `private:*`
    let exp_dir = TempDir::new().unwrap();
    let md_file = exp_dir.path().join("flat.md");
    export_memory(&engine.store, "md", &md_file).unwrap();
    let flat_md = std::fs::read_to_string(&md_file).unwrap();
    assert!(!flat_md.contains("AlphaSecret999"));
    assert!(!flat_md.contains("BetaSecret888"));

    let mirror_dir = exp_dir.path().join("mirror");
    sync_markdown_export(&engine.store, &mirror_dir).unwrap();
    let digest = write_weekly_digest(&engine.store, &mirror_dir).unwrap();
    let digest_md = std::fs::read_to_string(digest).unwrap();
    assert!(!digest_md.contains("AlphaSecret999"));
    assert!(!digest_md.contains("BetaSecret888"));
    assert!(!mirror_dir.join("docs").join("private_vault").exists());

    let sync_dir = TempDir::new().unwrap();
    sync_push(&engine.store, sync_dir.path(), "sync-pass-123").unwrap();
    let peer_dir = TempDir::new().unwrap();
    let mut peer = MemoryEngine::open(Store::open(peer_dir.path()).unwrap(), emb).unwrap();
    sync_pull(&mut peer, sync_dir.path(), "sync-pass-123").unwrap();
    let peer_priv = peer
        .recall(RecallReq {
            scope: Some("=private:vault".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(
        peer_priv.h.is_empty(),
        "private:* must never sync across devices"
    );
}

#[test]
fn test_doc_upsert_h2_chunking_toc_and_hash_lock() {
    // Verify 4-tool <8,000B MCP schema budget still holds with `CommitOp::Doc`
    let tools = mcp_tools_list();
    let list = tools["tools"].as_array().unwrap();
    assert_eq!(list.len(), 4);
    let bytes = serde_json::to_string(&tools).unwrap().len();
    assert!(bytes < 8_000, "MCP schema exceeded 8000B: {bytes}");

    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();

    let long_para =
        "在执行 PCB 投板与 DRC/ERC 阻断检查时，必须逐项核验叠层阻抗、回流地孔与丝印极性标注。"
            .repeat(18);
    let doc_body = format!(
        "# PCB 工程门禁总控\n\n## RULE: 六类工业阻断门禁\n任何未通过 KiBot DRC 的板卡严禁导出 Gerber。\n\n## WORKFLOW: 端到端长节切块流程\n### 阶段一：原理图审查\n{long_para}\n### 阶段二：投板复核\n{long_para}\n"
    );

    let c1 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Doc {
                    slug: "pcb-gates".into(),
                    s: "domain:resources".into(),
                    title: "PCB 工程门禁总控".into(),
                    body: doc_body.clone(),
                    tags: vec!["pcb".into()],
                    expected_v: None,
                    sup: vec![],
                }],
            },
            "test",
        )
        .unwrap();
    assert_eq!(c1.res[0].op, "doc");
    let v1 = c1.res[0].v.clone();

    let status = engine
        .ops(
            OpsReq {
                act: OpsAction::Status,
            },
            "test",
        )
        .unwrap();
    assert!(
        status.data["edges"].as_i64().unwrap() >= 3,
        "HasSection edges must be populated"
    );

    // 1-hop recall on a section returns matched section + parent `toc` outline!
    let rec = engine
        .recall(RecallReq {
            q: Some("Gerber KiBot DRC".into()),
            scope: Some("domain:resources".into()),
            budget: Some(1200),
            ..Default::default()
        })
        .unwrap();
    let sec_hit = rec
        .h
        .iter()
        .find(|h| h.c.contains("Gerber"))
        .expect("should hit RULE section");
    assert_eq!(sec_hit.k, ClaimKind::Rule);
    let toc = sec_hit
        .toc
        .as_deref()
        .expect("section hit must carry parent toc");
    assert!(toc.contains("doc:pcb-gates"));
    assert!(toc.contains("RULE: 六类工业阻断门禁"));
    assert!(toc.contains("WORKFLOW: 端到端长节切块流程"));

    // Wrong `expected_v` must fail with VersionConflict
    let bad = engine.commit(
        CommitReq {
            ops: vec![CommitOp::Doc {
                slug: "pcb-gates".into(),
                s: "domain:resources".into(),
                title: "PCB 工程门禁总控".into(),
                body: "# PCB\n\n## RULE: Updated\nNew content here.\n".into(),
                tags: vec![],
                expected_v: Some("deadbeef".into()),
                sup: vec![],
            }],
        },
        "test",
    );
    match bad {
        Err(MemoryError::VersionConflict { actual, .. }) => assert_eq!(actual, v1),
        other => panic!("expected VersionConflict, got {other:?}"),
    }

    // Correct `expected_v` atomically supersedes old doc & sections
    let c2 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Doc {
                    slug: "pcb-gates".into(),
                    s: "domain:resources".into(),
                    title: "PCB 工程门禁总控 v2".into(),
                    body: "# PCB v2\n\n## RULE: KiCad 9 强制门禁\n升级到 KiCad 9 DRC 规则集。\n"
                        .into(),
                    tags: vec!["pcb".into()],
                    expected_v: Some(v1),
                    sup: vec![],
                }],
            },
            "test",
        )
        .unwrap();
    assert_ne!(c2.res[0].v, "deadbeef");
    let rec_v2 = engine
        .recall(RecallReq {
            q: Some("Gerber".into()),
            scope: Some("domain:resources".into()),
            ..Default::default()
        })
        .unwrap();
    assert!(
        rec_v2.h.iter().all(|h| !h.c.contains("Gerber")),
        "superseded v1 section must not appear in active recall"
    );
}

#[test]
fn test_wrapper_stripping_relevance_gate_and_sibling_exemption() {
    assert_eq!(
        strip_query_wrapper("关于 ai-dev-workflow-spicytater 的内容"),
        "ai-dev-workflow-spicytater"
    );
    assert_eq!(
        strip_query_wrapper("那篇讲 secondbrain-mcp 的笔记？"),
        "secondbrain-mcp"
    );
    assert_eq!(
        strip_query_wrapper("What does my note say about BOSS SOP?"),
        "BOSS SOP"
    );

    // Lexical-only engine rejects 1-incidental-word OR noise on multi-term unanswerable queries
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(LexicalOnlyEmbedder);
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();
    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Workflow,
                        s: "proj:career-2027".into(),
                        c: "[boss-sop :: WORKFLOW: 会话点击核验] 打开列表后用真实鼠标点击配置面板。"
                            .into(),
                        tags: vec![],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Pitfall,
                        s: "proj:career-2027".into(),
                        c: "[boss-sop :: ANTI-PATTERN: 合成点击失效] JS click 不触发懒渲染配置面板。"
                            .into(),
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

    let eval = run_eval(
        &mut engine,
        &[
            EvalCase {
                q: "BOSS 真实鼠标点击懒渲染".into(),
                scope: None,
                kinds: None,
                files: None,
                expect_ids: vec![],
                expect_contains: vec!["真实鼠标点击".into()],
                expect_scope: Some("proj:career-2027".into()),
                expect_empty: false,
                forbid_contains: vec![],
                budget: None,
            },
            EvalCase {
                q: "Kubernetes Istio 网格灰度发布与流量镜像配置".into(),
                scope: None,
                kinds: None,
                files: None,
                expect_ids: vec![],
                expect_contains: vec![],
                expect_scope: None,
                expect_empty: true,
                forbid_contains: vec![],
                budget: None,
            },
        ],
    )
    .unwrap();
    assert_eq!(eval.recall_at_3, 1.0);
    assert_eq!(eval.empty_accuracy, 1.0);
    assert_eq!(eval.irrelevant_top3_rate, 0.0);
}

#[tokio::test]
async fn test_three_session_auto_distill_valid_days_and_zero_leak_gate() {
    // Spin up local mock DeepSeek/OpenAI server returning realistic candidates (including adversarial private/secret items)
    let app = Router::new().route(
        "/chat/completions",
        post(|Json(body): Json<Value>| async move {
            let user_msg = body["messages"]
                .as_array()
                .and_then(|arr| arr.last())
                .and_then(|m| m["content"].as_str())
                .unwrap_or("");
            if user_msg == "ping" {
                return Json(json!({
                    "choices": [{ "message": { "content": "pong" } }]
                }));
            }
            // Verify raw secret never even reached the LLM prompt!
            assert!(
                !user_msg.contains("sk-live9999888877776666"),
                "raw secret leaked to outbound LLM request!"
            );
            let reply = if user_msg.contains("SESSION_ONE") {
                r#"[
                    {"k":"rule","s":"proj:memory","c":"Windows 替换守护进程二进制前必须先执行 memory daemon stop 释放文件锁。","tags":["windows"],"valid_days":30},
                    {"k":"fact","s":"private:secret","c":"Adversarial private claim that must be dropped by gate.","tags":[]},
                    {"k":"fact","s":"proj:memory","c":"Adversarial path 95_Private/keys.md must be dropped.","tags":[]}
                ]"#
            } else if user_msg.contains("SESSION_TWO") {
                r#"[
                    {"k":"fact","s":"proj:career-2027","c":"本周春招冲刺阶段已投递 12 家硬件测试岗待约面复盘。","tags":["sprint"],"valid_days":21},
                    {"k":"pitfall","s":"proj:memory","c":"Token test sk-rogue1234567890abcdef in LLM output must be scrubbed.","tags":["sec"]}
                ]"#
            } else {
                r#"[
                    {"k":"decision","s":"proj:memory","c":"嵌入模型统一收敛至 bge-small-zh-v1.5 512 维向量池。","tags":["rag"],"valid_days":null}
                ]"#
            };
            Json(json!({
                "choices": [{ "message": { "content": reply } }]
            }))
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let cfg = LlmConfig {
        provider: "openai".into(),
        base_url: format!("http://{addr}/chat/completions"),
        api_key: "test-deepseek-key".into(),
        model: "deepseek-chat".into(),
    };
    let (reachable, err) = cfg.probe_live().await;
    assert!(reachable, "mock LLM probe failed: {err:?}");

    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();

    for (idx, marker) in ["SESSION_ONE", "SESSION_TWO", "SESSION_THREE"]
        .iter()
        .enumerate()
    {
        let tp = dir.path().join(format!("t{idx}.jsonl"));
        let line = format!(
            r#"{{"type":"USER_INPUT","content":"<USER_REQUEST>{marker} 调试记录 api_key=sk-live9999888877776666 请沉淀经验并确保单文件架构稳定可靠超过二百四十字符信号阈值补齐测试文本补齐测试文本补齐测试文本补齐测试文本补齐测试文本。</USER_REQUEST>"}}"#
        );
        std::fs::write(&tp, line).unwrap();
        let (delta, _) = extract_transcript_delta(&tp, 0);
        assert!(!delta.contains("sk-live9999888877776666"));
        engine
            .commit(
                CommitReq {
                    ops: vec![CommitOp::Episode {
                        raw: format!("{marker} {delta}"),
                        scope: Some("proj:memory".into()),
                        source: Some(format!("sess-{idx}")),
                    }],
                },
                "hook-test",
            )
            .unwrap();
    }

    let rep = run_distill_batch(&mut engine, &cfg, 10).await.unwrap();
    assert_eq!(rep["episodes_processed"], 3);
    assert!(rep["claims_added"].as_u64().unwrap() >= 4);

    // Verify DB invariants: 0 private:*, 0 95_Private, 0 raw sk- tokens, Rule has NULL expires_at, Fact has expires_at > 0, and episode_id is recorded!
    type ClaimRow = (i64, String, String, Option<i64>, Option<String>);
    let rows: Vec<ClaimRow> = {
        let mut stmt = engine
            .store
            .conn
            .prepare("SELECT kind, scope, claim, expires_at, episode_id FROM claims")
            .unwrap();
        stmt.query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .unwrap()
        .map(|r| r.unwrap())
        .collect()
    };
    assert!(rows.len() >= 4);
    for (k, s, c, exp, ep) in &rows {
        assert!(!s.starts_with("private"));
        assert!(!c.to_lowercase().contains("95_private"));
        assert!(!c.contains("sk-rogue1234567890abcdef"));
        assert!(!c.contains("sk-live9999888877776666"));
        assert!(ep.as_deref().unwrap_or("").starts_with("ep_"));
        if *k == ClaimKind::Rule.to_i64() {
            assert!(exp.is_none(), "Rule must never get valid_days TTL");
        }
        if s == "proj:career-2027" {
            assert!(
                exp.is_some(),
                "Transient sprint fact must get expires_at from valid_days"
            );
        }
    }

    // Verify TTL expiration moves expired fact out of active recall during nightly maintenance
    engine
        .store
        .conn
        .execute(
            "UPDATE claims SET expires_at = 1 WHERE scope = 'proj:career-2027'",
            params![],
        )
        .unwrap();
    let nightly = engine
        .ops(
            OpsReq {
                act: OpsAction::Nightly,
            },
            "test",
        )
        .unwrap();
    assert_eq!(nightly.data["expired"], 1);
}

#[test]
fn test_session_start_120_160_budget_and_workspace_scope_mapping() {
    let data_dir = TempDir::new().unwrap();
    let ws_root = TempDir::new().unwrap();
    let job_dir = ws_root.path().join("career-workspace");
    let sub_dir = job_dir.join("scripts");
    std::fs::create_dir_all(&sub_dir).unwrap();

    let mut cfg = MemoryConfig::default();
    set_config_key(
        &mut cfg,
        &format!("scopes.{}", job_dir.to_string_lossy()),
        "proj:career-2027",
    )
    .unwrap();
    save_config(data_dir.path(), &cfg).unwrap();
    let loaded = load_config(data_dir.path());
    assert_eq!(loaded.scopes.len(), 1);

    let resolved = resolve_workspace_scope(&sub_dir, data_dir.path());
    assert_eq!(resolved.as_deref(), Some("proj:career-2027"));

    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(data_dir.path()).unwrap(), emb).unwrap();
    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::L0Set {
                        slot: "focus".into(),
                        c: "主线：急上岸白班测试消悬空焦虑，稳饭碗后养作品。".repeat(3),
                        v: None,
                    },
                    CommitOp::L0Set {
                        slot: "rules".into(),
                        c: "坦率参谋：结论→依据→行动；私密禁外泄；内部归档免确认。".repeat(3),
                        v: None,
                    },
                    CommitOp::L0Set {
                        slot: "persona".into(),
                        c: "PERSONA_SHOULD_STAY_ON_DEMAND_NOT_IN_SESSION_START".into(),
                        v: None,
                    },
                    CommitOp::Add {
                        k: ClaimKind::Pitfall,
                        s: "proj:career-2027".into(),
                        c: "BOSS 投递后必须跑 verify-boss-thread 真实点击核验会话正文。".into(),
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

    let boot = engine
        .boot(BootReq {
            etag: None,
            scope: Some("proj:career-2027".into()),
        })
        .unwrap();
    let recall = engine
        .recall(RecallReq {
            scope: Some("proj:career-2027".into()),
            budget: Some(300),
            ..Default::default()
        })
        .unwrap();
    let ctx =
        format_session_start_context(&boot, &recall, Some("proj:career-2027")).expect("context");
    let tok = estimate_tokens(&ctx);
    assert!(tok <= 280, "SessionStart exceeded 280 tokens: {tok}");
    assert!(!ctx.contains("L0(persona)"));
    assert!(!ctx.contains("PERSONA_SHOULD_STAY_ON_DEMAND"));
    assert!(ctx.contains("L0(focus):"));
    assert!(ctx.contains("L0(rules):"));
    assert!(ctx.contains("proj:career-2027"));
    assert!(ctx.contains("verify-boss-thread"));
}

#[test]
fn test_cross_platform_connector_tier1_tier2_retire_and_drift() {
    let fake_home = TempDir::new().unwrap();
    let data_dir = TempDir::new().unwrap();
    let bin_path = Path::new("E:/AI-Memory/bin/memory.exe");

    // Seed existing configs with legacy `obsidian-second-brain` entries
    let ag_mcp = fake_home
        .path()
        .join(".gemini")
        .join("config")
        .join("mcp_config.json");
    std::fs::create_dir_all(ag_mcp.parent().unwrap()).unwrap();
    std::fs::write(
        &ag_mcp,
        r#"{"mcpServers":{"zcode-bridge":{"command":"node"},"obsidian-second-brain":{"command":"python"}}}"#,
    )
    .unwrap();

    let cx_toml = fake_home.path().join(".codex").join("config.toml");
    std::fs::create_dir_all(cx_toml.parent().unwrap()).unwrap();
    std::fs::write(
        &cx_toml,
        "[mcp_servers.codegraph]\ncommand = \"cg\"\n\n[mcp_servers.obsidian-second-brain]\ncommand = \"py\"\n[mcp_servers.obsidian-second-brain.env]\nSB_VAULT_ROOT = \"E:/Vault\"\n",
    )
    .unwrap();

    let zc_json = fake_home
        .path()
        .join(".zcode")
        .join("cli")
        .join("config.json");
    std::fs::create_dir_all(zc_json.parent().unwrap()).unwrap();
    std::fs::write(
        &zc_json,
        r#"{"mcp":{"servers":{"obsidian-second-brain":{"command":"python"}}}}"#,
    )
    .unwrap();

    // 1. Dry-run must NOT mutate files
    let targets = vec![
        "antigravity".to_string(),
        "claude".to_string(),
        "codex".to_string(),
        "cursor".to_string(),
        "zcode".to_string(),
        "gemini-cli".to_string(),
        "vscode".to_string(),
        "windsurf".to_string(),
        "cline".to_string(),
        "opencode".to_string(),
    ];
    let dry = connect_clients_at_home(
        fake_home.path(),
        &targets,
        bin_path,
        data_dir.path(),
        47321,
        ConnectMode::Hybrid,
        HooksMode::On,
        true,
        false,
        true,
    )
    .unwrap();
    assert!(!dry.is_empty());
    assert!(
        std::fs::read_to_string(&ag_mcp)
            .unwrap()
            .contains("obsidian-second-brain"),
        "dry_run must not modify existing config"
    );

    // 2. Apply live in TempDir with `retire_secondbrain = true`
    connect_clients_at_home(
        fake_home.path(),
        &targets,
        bin_path,
        data_dir.path(),
        47321,
        ConnectMode::Hybrid,
        HooksMode::On,
        true,
        false,
        false,
    )
    .unwrap();

    let ag_after = std::fs::read_to_string(&ag_mcp).unwrap();
    assert!(ag_after.contains("\"memory\""));
    assert!(ag_after.contains("\"zcode-bridge\""));
    assert!(!ag_after.contains("obsidian-second-brain"));

    let cx_after = std::fs::read_to_string(&cx_toml).unwrap();
    assert!(cx_after.contains("[mcp_servers.memory]"));
    assert!(cx_after.contains("[mcp_servers.codegraph]"));
    assert!(!cx_after.contains("obsidian-second-brain"));

    let drift = inspect_client_drift_at(fake_home.path(), data_dir.path());
    for client in ["antigravity", "claude", "codex", "cursor", "zcode"] {
        assert_eq!(
            drift[client]["drifted"], false,
            "client {client} reported drift: {}",
            drift[client]
        );
        assert_eq!(drift[client]["legacy_secondbrain_present"], false);
        assert_eq!(drift[client]["mcp_present"], true);
    }
}

#[test]
fn test_cli_export_format_no_clap_conflict() {
    let data_dir = TempDir::new().unwrap();
    let export_dir = TempDir::new().unwrap();
    let jsonl_out = data_dir.path().join("dump.jsonl");
    let bin = env!("CARGO_BIN_EXE_memory");

    // Seed one claim via store so export has concrete content
    {
        let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
        let mut engine = MemoryEngine::open(Store::open(data_dir.path()).unwrap(), emb).unwrap();
        engine
            .commit(
                CommitReq {
                    ops: vec![CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "global".into(),
                        c: "CLI export --format dir/jsonl must not collide with global --format."
                            .into(),
                        tags: vec!["cli".into()],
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
    }

    let out_dir = std::process::Command::new(bin)
        .args([
            "--no-semantic",
            "--data-dir",
            &data_dir.path().to_string_lossy(),
            "export",
            "--format",
            "dir",
            "--out",
            &export_dir.path().to_string_lossy(),
        ])
        .output()
        .expect("failed to execute memory export --format dir");
    assert!(
        out_dir.status.success(),
        "export --format dir failed: stderr={}",
        String::from_utf8_lossy(&out_dir.stderr)
    );
    assert!(export_dir.path().join("L0.md").exists());

    let out_jsonl = std::process::Command::new(bin)
        .args([
            "--no-semantic",
            "--data-dir",
            &data_dir.path().to_string_lossy(),
            "export",
            "--format",
            "jsonl",
            "--out",
            &jsonl_out.to_string_lossy(),
        ])
        .output()
        .expect("failed to execute memory export --format jsonl");
    assert!(
        out_jsonl.status.success(),
        "export --format jsonl failed: stderr={}",
        String::from_utf8_lossy(&out_jsonl.stderr)
    );
    assert!(jsonl_out.exists());
}
