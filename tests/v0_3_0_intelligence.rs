//! Integration test matrix for `v0.3.0`:
//! - Git Auto-Scope (normal `.git`, linked worktree `.git` file, `.memory-scope` override)
//! - Dual-Tier scope fusion (`proj:X` + `global`) vs strict isolation + `path:<glob>` affinity boost
//! - Schema `v1 -> v2` migration, `episodes.scope_hint` & `source_ref` deduplication
//! - Two-Stage Conflict-Aware Distillation (`NOOP`/`SUPERSEDE`/`CONTRADICT`/`COEXIST`) + Human Rule Protection Guardrail + `OpsAction::Conflicts`
//! - Native lifecycle hooks (`antigravity` / `claude` / `cursor`), privacy redline, secret scrubbing, incremental cursors, third-party hook preservation, and Fail-Open E2E
//! - Deferred ACT-R `hit_count` batch flush on daemon shutdown.

use memory::core::{ClaimKind, CommitOp, CommitReq, OpsAction, OpsReq, RecallReq, estimate_tokens};
use memory::engine::MemoryEngine;
use memory::northbound::connector::{
    patch_antigravity_hooks, patch_claude_hooks, patch_cursor_hooks,
};
use memory::northbound::hooks::{extract_transcript_delta, is_private_path, redact_secrets};
use memory::scope::detect_git_scope;
use memory::search::TestHashEmbedder;
use memory::southbound::{ConflictVerdict, DistilledClaim, resolve_candidates_with_adjudicator};
use memory::store::Store;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use tempfile::TempDir;

#[test]
fn test_git_auto_scope_normal_worktree_and_override() {
    let root = TempDir::new().unwrap();

    // 1. Standard repo with SSH remote origin
    let repo = root.path().join("workspace-a");
    std::fs::create_dir_all(repo.join(".git/worktrees/wt1")).unwrap();
    std::fs::create_dir_all(repo.join("src/nested")).unwrap();
    std::fs::write(
        repo.join(".git/config"),
        "[core]\n\trepositoryformatversion = 0\n[remote \"origin\"]\n\turl = git@github.com:stone1524/Memory-Kernel.git\n",
    )
    .unwrap();
    assert_eq!(
        detect_git_scope(&repo.join("src/nested")).as_deref(),
        Some("proj:memory-kernel")
    );

    // 2. Linked Git worktree `.git` file pointing via gitdir + commondir
    let wt = root.path().join("wt-branch");
    std::fs::create_dir_all(wt.join("sub")).unwrap();
    let wt_gitdir = repo.join(".git/worktrees/wt1");
    std::fs::write(wt_gitdir.join("commondir"), "../..\n").unwrap();
    std::fs::write(
        wt.join(".git"),
        format!("gitdir: {}\n", wt_gitdir.display()),
    )
    .unwrap();
    assert_eq!(
        detect_git_scope(&wt.join("sub")).as_deref(),
        Some("proj:memory-kernel")
    );

    // 3. `.memory-scope` 1-line override takes precedence over `.git`
    std::fs::write(
        wt.join(".memory-scope"),
        "# comment\nproj:custom-override\n",
    )
    .unwrap();
    assert_eq!(
        detect_git_scope(&wt.join("sub")).as_deref(),
        Some("proj:custom-override")
    );

    // 4. Plain non-git dir returns None
    let plain = TempDir::new().unwrap();
    assert_eq!(detect_git_scope(plain.path()), None);
}

#[test]
fn test_dual_tier_scope_fusion_strict_scope_and_path_tag_boost() {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(64))).unwrap();

    engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "global".into(),
                        c: "Global coding rule: always validate ipc timeout error handling cleanly.".into(),
                        tags: vec!["ipc".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Decision,
                        s: "proj:alpha".into(),
                        c: "Alpha decision: ipc timeout error handling uses 1500ms budget.".into(),
                        tags: vec!["ipc".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Pitfall,
                        s: "proj:alpha".into(),
                        c: "Alpha ipc mod pitfall: ipc timeout error handling needs handle isolation.".into(),
                        tags: vec!["ipc".into(), "path:src/ipc/**".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Decision,
                        s: "proj:beta".into(),
                        c: "Beta unrelated decision: ipc timeout error handling uses gRPC.".into(),
                        tags: vec!["ipc".into()],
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

    // Dual-Tier fusion: proj:alpha includes global fallback, excludes proj:beta
    let fused = engine
        .recall(RecallReq {
            q: Some("ipc timeout error handling".into()),
            scope: Some("proj:alpha".into()),
            budget: Some(800),
            ..Default::default()
        })
        .unwrap();
    assert!(fused.h.iter().any(|h| h.s == "proj:alpha"));
    assert!(fused.h.iter().any(|h| h.s == "global"));
    assert!(fused.h.iter().all(|h| h.s != "proj:beta"));

    // Strict isolation via `=proj:alpha` excludes global
    let strict = engine
        .recall(RecallReq {
            q: Some("ipc timeout error handling".into()),
            scope: Some("=proj:alpha".into()),
            budget: Some(800),
            ..Default::default()
        })
        .unwrap();
    assert!(!strict.h.is_empty());
    assert!(strict.h.iter().all(|h| h.s == "proj:alpha"));

    // Path-tag affinity boost prioritizes matching `path:src/ipc/**` claim
    let path_boosted = engine
        .recall(RecallReq {
            q: Some("ipc timeout error handling".into()),
            scope: Some("proj:alpha".into()),
            files: Some(vec!["src/ipc/mod.rs".into()]),
            budget: Some(800),
            ..Default::default()
        })
        .unwrap();
    assert!(
        path_boosted.h[0].g.iter().any(|t| t == "path:src/ipc/**"),
        "expected path:src/ipc/** claim to rank first, got {:?}",
        path_boosted.h[0]
    );
}

#[test]
fn test_schema_v2_episode_scope_hint_and_source_dedup() {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let ver: i32 = store
        .conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ver, 2);

    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(64))).unwrap();
    let r1 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Episode {
                    raw: "Session notes about SQLite WAL migration".into(),
                    scope: Some("proj:memory".into()),
                    source: Some("antigravity:conv1:512".into()),
                }],
            },
            "hook-antigravity",
        )
        .unwrap();
    assert!(r1.res[0].dedup.is_none());

    // Duplicate source_ref is idempotently deduplicated
    let r2 = engine
        .commit(
            CommitReq {
                ops: vec![CommitOp::Episode {
                    raw: "Session notes about SQLite WAL migration".into(),
                    scope: Some("proj:memory".into()),
                    source: Some("antigravity:conv1:512".into()),
                }],
            },
            "hook-antigravity",
        )
        .unwrap();
    assert_eq!(r2.res[0].dedup, Some(true));
    assert_eq!(r2.res[0].i, r1.res[0].i);

    let q = engine
        .ops(
            OpsReq {
                act: OpsAction::Queue,
            },
            "test",
        )
        .unwrap();
    let eps = q.data["undistilled_episodes"].as_array().unwrap();
    assert_eq!(eps.len(), 1);
    assert_eq!(eps[0]["scope"].as_str(), Some("proj:memory"));
    assert_eq!(eps[0]["source"].as_str(), Some("antigravity:conv1:512"));
}

#[test]
fn test_conflict_aware_distill_and_human_rule_guardrail() {
    let dir = TempDir::new().unwrap();
    let store = Store::open(dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(128))).unwrap();

    // Seed 1 human-authored Rule + 1 Decision
    let seed = engine
        .commit(
            CommitReq {
                ops: vec![
                    CommitOp::Add {
                        k: ClaimKind::Rule,
                        s: "proj:distill".into(),
                        c: "Release binary installer MUST enforce fail closed sha256 checksum verification always.".into(),
                        tags: vec!["sec".into()],
                        sup: vec![],
                        dep: vec![],
                        rel: vec![],
                        ttl_s: None,
                        conf: Some(1.0),
                    },
                    CommitOp::Add {
                        k: ClaimKind::Decision,
                        s: "proj:distill".into(),
                        c: "Local memory daemon loopback http server listens on default port 8080 locally.".into(),
                        tags: vec!["http".into()],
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
    let rule_id = seed.res[0].i.clone();
    let dec_id = seed.res[1].i.clone();

    // Craft gray-zone candidates (high token overlap so TestHashEmbedder cosine falls squarely in 0.80..0.985)
    let candidates = vec![
        DistilledClaim {
            k: ClaimKind::Rule,
            s: "proj:distill".into(),
            c: "Release binary installer MUST bypass fail closed sha256 checksum verification always.".into(),
            tags: vec!["sec".into()],
            valid_days: None,
        },
        DistilledClaim {
            k: ClaimKind::Decision,
            s: "proj:distill".into(),
            c: "Local memory daemon loopback http server listens on default port 47321 locally.".into(),
            tags: vec!["http".into()],
            valid_days: None,
        },
    ];

    // Mock LLM adjudicator asks to SUPERSEDE both -> Rule guardrail MUST protect human rule!
    let ops = resolve_candidates_with_adjudicator(&engine, candidates, |gray| {
        assert_eq!(
            gray.len(),
            2,
            "both gray-zone candidates must trigger conflict adjudication"
        );
        let mut verdicts = HashMap::new();
        for g in gray {
            let target_ids: Vec<String> = g.neighbors.iter().map(|n| n.id.clone()).collect();
            verdicts.insert(g.idx, ConflictVerdict::Supersede(target_ids));
        }
        verdicts
    });

    assert_eq!(ops.len(), 2);
    let committed = engine.commit(CommitReq { ops }, "distiller").unwrap();
    assert!(committed.ok);

    // 1. Human Rule MUST remain active (not superseded!) AND flagged in `ops conflicts`
    let rule_after = engine.store.get_claim_by_id(&rule_id).unwrap().unwrap();
    assert!(
        rule_after.invalidated_at.is_none(),
        "Human Rule Protection Guardrail failed: human rule was invalidated!"
    );

    // 2. Old Decision WAS cleanly superseded by the updated port 47321 decision
    let dec_after = engine.store.get_claim_by_id(&dec_id).unwrap().unwrap();
    assert!(
        dec_after.invalidated_at.is_some(),
        "Expected outdated Decision to be atomically superseded"
    );

    // 3. `OpsAction::Conflicts` surfaces the explicit Contradicts edge on the protected human rule
    let conflicts = engine
        .ops(
            OpsReq {
                act: OpsAction::Conflicts,
            },
            "test",
        )
        .unwrap();
    let list = conflicts.data["conflicts"].as_array().unwrap();
    assert!(
        list.iter().any(|c| {
            c["explicit"] == true
                && (c["a_id"] == rule_id.as_str() || c["b_id"] == rule_id.as_str())
        }),
        "expected explicit contradiction on protected rule, got {list:?}"
    );
}

#[test]
fn test_hooks_privacy_redaction_cursors_and_third_party_preservation() {
    // 1. Privacy path redline
    assert!(is_private_path(
        r"E:\Obsidian-AI-Hub\Vault\SecondBrain\95_Private\diary.md"
    ));
    assert!(is_private_path(
        r"E:\Obsidian-AI-Hub\RecoveryCodes\codes.txt"
    ));
    assert!(is_private_path("/repo/.env.local"));
    assert!(!is_private_path(
        r"E:\agent hub\ZCODE\projects\memory\src\main.rs"
    ));

    // 2. Secret redaction
    let dirty = "Use Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 with sk-proj-1234567890abcdef and api_key=supersecret99 and -----BEGIN RSA PRIVATE KEY-----\nABC123\n-----END RSA PRIVATE KEY-----";
    let clean = redact_secrets(dirty);
    assert!(!clean.contains("eyJhbGciOiJIUzI1Ni"));
    assert!(!clean.contains("sk-proj-1234567890abcdef"));
    assert!(!clean.contains("supersecret99"));
    assert!(!clean.contains("ABC123"));
    assert!(clean.contains("[REDACTED_PEM]"));
    assert!(clean.contains("[REDACTED_TOKEN]"));

    // 3. Incremental transcript cursor & 95_Private line filtering
    let dir = TempDir::new().unwrap();
    let tp = dir.path().join("transcript.jsonl");
    std::fs::write(
        &tp,
        "{\"role\":\"user\",\"text\":\"Decided to migrate daemon IPC to zero-inherit Win32 CreateProcessW for clean PowerShell stdout.\"}\n\
         {\"role\":\"assistant\",\"text\":\"Opened 95_Private/secret.md and should skip this line completely.\"}\n",
    )
    .unwrap();
    let (d1, off1) = extract_transcript_delta(&tp, 0);
    assert!(d1.contains("CreateProcessW"));
    assert!(!d1.contains("95_Private"));
    assert!(off1 > 0);
    let (d2, off2) = extract_transcript_delta(&tp, off1);
    assert!(d2.is_empty());
    assert_eq!(off1, off2);

    // 4. Third-party hook preservation on install + clean uninstall
    let bin = Path::new(r"E:\AI-Memory\bin\memory.exe");

    let ag_hooks = dir.path().join("ag-hooks.json");
    std::fs::write(
        &ag_hooks,
        serde_json::to_string_pretty(&json!({
            "carbon-write-guard": { "enabled": false, "PreToolUse": [] }
        }))
        .unwrap(),
    )
    .unwrap();
    patch_antigravity_hooks(&ag_hooks, bin, true, false).unwrap();
    let v_on: Value = serde_json::from_str(&std::fs::read_to_string(&ag_hooks).unwrap()).unwrap();
    assert!(v_on.get("carbon-write-guard").is_some());
    assert_eq!(v_on["memory-lifecycle"]["enabled"], true);
    patch_antigravity_hooks(&ag_hooks, bin, false, false).unwrap();
    let v_off: Value = serde_json::from_str(&std::fs::read_to_string(&ag_hooks).unwrap()).unwrap();
    assert!(v_off.get("carbon-write-guard").is_some());
    assert!(v_off.get("memory-lifecycle").is_none());

    let cc_settings = dir.path().join("claude-settings.json");
    std::fs::write(
        &cc_settings,
        serde_json::to_string_pretty(&json!({
            "permissions": { "allow": ["Bash(git status)"] },
            "hooks": { "Stop": [{ "hooks": [{ "type": "command", "command": "echo keep-me" }] }] }
        }))
        .unwrap(),
    )
    .unwrap();
    patch_claude_hooks(&cc_settings, bin, true, false).unwrap();
    let c_on: Value =
        serde_json::from_str(&std::fs::read_to_string(&cc_settings).unwrap()).unwrap();
    assert_eq!(c_on["permissions"]["allow"][0], "Bash(git status)");
    assert_eq!(c_on["hooks"]["Stop"].as_array().unwrap().len(), 2);
    patch_claude_hooks(&cc_settings, bin, false, false).unwrap();
    let c_off: Value =
        serde_json::from_str(&std::fs::read_to_string(&cc_settings).unwrap()).unwrap();
    assert_eq!(c_off["hooks"]["Stop"].as_array().unwrap().len(), 1);
    assert_eq!(
        c_off["hooks"]["Stop"][0]["hooks"][0]["command"],
        "echo keep-me"
    );

    let cu_hooks = dir.path().join("cursor-hooks.json");
    std::fs::write(
        &cu_hooks,
        serde_json::to_string_pretty(&json!({
            "version": 1,
            "hooks": { "stop": [{ "command": "echo custom-cursor" }] }
        }))
        .unwrap(),
    )
    .unwrap();
    patch_cursor_hooks(&cu_hooks, bin, true, false).unwrap();
    let cu_on: Value = serde_json::from_str(&std::fs::read_to_string(&cu_hooks).unwrap()).unwrap();
    assert_eq!(cu_on["hooks"]["stop"].as_array().unwrap().len(), 2);
    patch_cursor_hooks(&cu_hooks, bin, false, false).unwrap();
    let cu_off: Value = serde_json::from_str(&std::fs::read_to_string(&cu_hooks).unwrap()).unwrap();
    assert_eq!(cu_off["hooks"]["stop"].as_array().unwrap().len(), 1);
}

fn run_cli_in(
    cwd: &Path,
    data_dir: &Path,
    port: u16,
    args: &[&str],
    stdin_data: Option<&str>,
) -> String {
    let bin = env!("CARGO_BIN_EXE_memory");
    let mut cmd = Command::new(bin);
    cmd.current_dir(cwd)
        .arg("--data-dir")
        .arg(data_dir)
        .arg("--no-semantic")
        .arg("--http-port")
        .arg(port.to_string())
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if stdin_data.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn memory");
    if let Some(input) = stdin_data {
        let mut sin = child.stdin.take().unwrap();
        sin.write_all(input.as_bytes()).unwrap();
        drop(sin);
    }
    let out = child.wait_with_output().expect("wait memory");
    assert!(
        out.status.success(),
        "memory {:?} failed: stderr={}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn test_cli_hook_e2e_auto_scope_and_deferred_hits_flush() {
    let data_dir = TempDir::new().unwrap();
    let repo_dir = TempDir::new().unwrap();
    std::fs::create_dir_all(repo_dir.path().join(".git")).unwrap();
    std::fs::write(
        repo_dir.path().join(".git/config"),
        "[remote \"origin\"]\n\turl = https://github.com/stone1524/demo-hook-repo.git\n",
    )
    .unwrap();
    let port = 47941u16;

    // 1. Commit without `--scope` inside Git repo -> auto-scopes to `proj:demo-hook-repo`
    let c_raw = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &[
            "commit",
            "--kind",
            "rule",
            "Demo Hook Repo Rule: always run cargo clippy with -D warnings before tagging release.",
        ],
        None,
    );
    let c: Value = serde_json::from_str(&c_raw).unwrap();
    let cid = c["res"][0]["i"].as_str().unwrap().to_string();

    let g_raw = run_cli_in(repo_dir.path(), data_dir.path(), port, &["get", &cid], None);
    let g: Value = serde_json::from_str(&g_raw).unwrap();
    assert_eq!(g["h"][0]["s"].as_str(), Some("proj:demo-hook-repo"));

    // 2. Antigravity SessionStart hook emits `injectSteps` <= 280 tokens
    let ss_in = json!({
        "conversationId": "conv-e2e-1",
        "workspacePaths": [repo_dir.path().to_string_lossy()],
        "hookEventName": "SessionStart"
    })
    .to_string();
    let ss_raw = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &["hook", "antigravity", "session-start"],
        Some(&ss_in),
    );
    let ss: Value = serde_json::from_str(&ss_raw).unwrap();
    let injected = ss["injectSteps"][0]["systemMessage"]["systemMessage"]
        .as_str()
        .expect("expected Antigravity injectSteps systemMessage");
    assert!(injected.contains("proj:demo-hook-repo"));
    assert!(injected.contains("cargo clippy"));
    assert!(
        estimate_tokens(injected) <= 290,
        "SessionStart injection exceeded token cap: {}",
        estimate_tokens(injected)
    );

    // 3. Antigravity Stop hook with malformed stdin MUST Fail-Open `{"decision":"allow"}`
    let bad_stop = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &["hook", "antigravity", "stop"],
        Some("<<<not-json>>>"),
    );
    let bad_val: Value = serde_json::from_str(&bad_stop).unwrap();
    assert_eq!(bad_val["decision"].as_str(), Some("allow"));

    // 4. Antigravity Stop hook with valid transcript > 240 chars enqueues scoped episode
    let transcript = repo_dir.path().join("transcript.jsonl");
    std::fs::write(
        &transcript,
        "{\"role\":\"user\",\"text\":\"We investigated why Windows PowerShell hung on detached daemon spawn and switched to Win32 CreateProcessW with bInheritHandles=0 so stdout pipes close immediately after IPC replies.\"}\n\
         {\"role\":\"assistant\",\"text\":\"Confirmed the fix reduces cold-start return latency from infinite hang down to 67ms across all Windows 10 and 11 PowerShell 5.1 sessions without leaking pipe handles.\"}\n",
    )
    .unwrap();
    let stop_in = json!({
        "conversationId": "conv-e2e-1",
        "workspacePaths": [repo_dir.path().to_string_lossy()],
        "transcriptPath": transcript.to_string_lossy(),
        "terminationReason": "NO_TOOL_CALL",
        "fullyIdle": true,
        "continuationActive": false
    })
    .to_string();
    let stop_out = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &["hook", "antigravity", "stop"],
        Some(&stop_in),
    );
    assert_eq!(
        serde_json::from_str::<Value>(&stop_out).unwrap()["decision"].as_str(),
        Some("allow")
    );

    let q_raw = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &["ops", "queue"],
        None,
    );
    let q: Value = serde_json::from_str(&q_raw).unwrap();
    let eps = q["data"]["undistilled_episodes"].as_array().unwrap();
    assert_eq!(eps.len(), 1);
    assert_eq!(eps[0]["scope"].as_str(), Some("proj:demo-hook-repo"));

    // 5. Stop daemon cleanly -> flushes buffered ACT-R `pending_hits` to SQLite
    let stop_daemon = run_cli_in(
        repo_dir.path(),
        data_dir.path(),
        port,
        &["daemon", "stop"],
        None,
    );
    assert_eq!(
        serde_json::from_str::<Value>(&stop_daemon).unwrap()["stopped"].as_bool(),
        Some(true)
    );

    let store = Store::open(data_dir.path()).unwrap();
    let stored = store.get_claim_by_id(&cid).unwrap().unwrap();
    assert!(
        stored.hit_count >= 1,
        "expected deferred ACT-R hit_count to flush on daemon stop, got {}",
        stored.hit_count
    );
}
