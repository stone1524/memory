use memory::core::{ClaimKind, CommitOp, CommitReq, OpsAction, OpsReq};
use memory::engine::MemoryEngine;
use memory::ipc::normalize_data_dir_key;
use memory::northbound::connector::{
    ConnectMode, ConnectState, load_connect_state, save_connect_state,
};
use memory::search::{LexicalOnlyEmbedder, TestHashEmbedder};
use memory::store::Store;
use serde_json::Value;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::sync::Arc;
use tempfile::TempDir;

#[test]
fn ops_reindex_and_reload_from_disk() {
    let dir = TempDir::new().unwrap();

    // 1. Write 5 claims under LexicalOnlyEmbedder (0 vectors stored)
    {
        let store = Store::open(dir.path()).unwrap();
        let mut engine = MemoryEngine::open(store, Arc::new(LexicalOnlyEmbedder)).unwrap();
        let ops: Vec<CommitOp> = (1..=5)
            .map(|n| CommitOp::Add {
                k: ClaimKind::Decision,
                s: "proj:cli".into(),
                c: format!("Reindex test claim #{n}: unique token alpha_{n} beta_{n}"),
                tags: vec!["reindex".into()],
                sup: vec![],
                dep: vec![],
                rel: vec![],
                ttl_s: None,
                conf: None,
            })
            .collect();
        engine.commit(CommitReq { ops }, "test").unwrap();
        let st = engine
            .ops(
                OpsReq {
                    act: OpsAction::Status,
                },
                "test",
            )
            .unwrap();
        assert_eq!(st.data["active"].as_i64(), Some(5));
        assert_eq!(st.data["vecs_loaded"].as_i64(), Some(0));
    }

    // 2. Reopen with semantic embedder and backfill missing vectors via OpsAction::Reindex
    let store = Store::open(dir.path()).unwrap();
    let mut engine = MemoryEngine::open(store, Arc::new(TestHashEmbedder::new(64))).unwrap();
    let st_before = engine
        .ops(
            OpsReq {
                act: OpsAction::Status,
            },
            "test",
        )
        .unwrap();
    assert_eq!(st_before.data["vecs_loaded"].as_i64(), Some(0));

    let r1 = engine
        .ops(
            OpsReq {
                act: OpsAction::Reindex,
            },
            "test",
        )
        .unwrap();
    assert_eq!(r1.data["indexed"].as_u64(), Some(5));
    assert_eq!(r1.data["vecs_loaded"].as_u64(), Some(5));

    // Second incremental Reindex should be a 0-work no-op
    let r2 = engine
        .ops(
            OpsReq {
                act: OpsAction::Reindex,
            },
            "test",
        )
        .unwrap();
    assert_eq!(r2.data["indexed"].as_u64(), Some(0));
    assert_eq!(r2.data["vecs_loaded"].as_u64(), Some(5));

    // ReindexAll recomputes all 5 active claims
    let r3 = engine
        .ops(
            OpsReq {
                act: OpsAction::ReindexAll,
            },
            "test",
        )
        .unwrap();
    assert_eq!(r3.data["indexed"].as_u64(), Some(5));
    assert_eq!(r3.data["rebuild_all"].as_bool(), Some(true));

    // reload_from_disk refreshes pool & ETag cleanly
    let rel = engine.reload_from_disk().unwrap();
    assert_eq!(rel["reloaded"].as_bool(), Some(true));
    assert_eq!(rel["vecs_loaded"].as_u64(), Some(5));
}

#[test]
fn normalize_data_dir_key_consistency_and_connect_state() {
    let dir = TempDir::new().unwrap();
    let base = dir.path();
    let with_slash = Path::new(&format!("{}/", base.display())).to_path_buf();
    assert_eq!(
        normalize_data_dir_key(base),
        normalize_data_dir_key(&with_slash)
    );

    #[cfg(windows)]
    {
        let upper = Path::new(&base.to_string_lossy().to_uppercase()).to_path_buf();
        let fwd = Path::new(&base.to_string_lossy().replace('\\', "/")).to_path_buf();
        assert_eq!(normalize_data_dir_key(base), normalize_data_dir_key(&upper));
        assert_eq!(normalize_data_dir_key(base), normalize_data_dir_key(&fwd));
    }

    assert_eq!(ConnectMode::from_str("mcp").unwrap(), ConnectMode::Mcp);
    assert_eq!(ConnectMode::from_str("CLI").unwrap(), ConnectMode::Cli);
    assert_eq!(
        ConnectMode::from_str("hybrid").unwrap(),
        ConnectMode::Hybrid
    );
    assert_eq!(ConnectMode::from_str("auto").unwrap(), ConnectMode::Auto);
    assert!(ConnectMode::from_str("invalid").is_err());

    // Auto mode resolution: PATH present vs PATH absent
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("antigravity", true),
        ConnectMode::Hybrid
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("cursor", true),
        ConnectMode::Hybrid
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("claude", true),
        ConnectMode::Cli
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("codex", true),
        ConnectMode::Cli
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("zcode", true),
        ConnectMode::Cli
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("windsurf", true),
        ConnectMode::Mcp
    );
    // When binary is NOT in PATH, Auto safely defaults to MCP to prevent "command not found"
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("claude", false),
        ConnectMode::Mcp
    );
    assert_eq!(
        ConnectMode::Auto.resolve_for_target("antigravity", false),
        ConnectMode::Mcp
    );

    let mut state = ConnectState {
        default_mode: ConnectMode::Cli,
        ..Default::default()
    };
    state.targets.insert("claude".into(), ConnectMode::Cli);
    state
        .targets
        .insert("antigravity".into(), ConnectMode::Hybrid);
    save_connect_state(base, &state).unwrap();
    let loaded = load_connect_state(base).expect("connect-state.json should load");
    assert_eq!(loaded.default_mode, ConnectMode::Cli);
    assert_eq!(loaded.targets.get("claude"), Some(&ConnectMode::Cli));
    assert_eq!(
        loaded.targets.get("antigravity"),
        Some(&ConnectMode::Hybrid)
    );
}

fn run_cli(data_dir: &Path, port: u16, args: &[&str], stdin_data: Option<&str>) -> String {
    let bin = env!("CARGO_BIN_EXE_memory");
    let mut cmd = Command::new(bin);
    cmd.arg("--data-dir")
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

    let mut child = cmd.spawn().expect("failed to spawn memory binary");
    if let Some(input) = stdin_data {
        let mut sin = child.stdin.take().unwrap();
        sin.write_all(input.as_bytes()).unwrap();
        drop(sin);
    }
    let out = child.wait_with_output().expect("failed to wait for memory");
    assert!(
        out.status.success(),
        "memory {:?} failed (code {:?}): stderr={}",
        args,
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn cli_binary_e2e_crud_stdin_tsv_and_daemon_lifecycle() {
    let dir = TempDir::new().unwrap();
    let port = 47931u16;

    // 1. Cold auto-spawn commit via --stdin with UTF-8 Chinese text (verifies Windows zero-inherit spawn!)
    let c1_raw = run_cli(
        dir.path(),
        port,
        &[
            "commit",
            "--stdin",
            "--kind",
            "rule",
            "--scope",
            "proj:security",
            "--tags",
            "sec,utf8",
        ],
        Some("中文测试规则：严禁在仓库中硬编码任何明文密钥"),
    );
    let c1: Value = serde_json::from_str(&c1_raw).unwrap();
    assert_eq!(c1["ok"].as_bool(), Some(true));
    let id1 = c1["res"][0]["i"].as_str().unwrap().to_string();
    let v1 = c1["res"][0]["v"].as_str().unwrap().to_string();

    // 2. Direct get by ID
    let g1_raw = run_cli(dir.path(), port, &["get", &id1], None);
    let g1: Value = serde_json::from_str(&g1_raw).unwrap();
    assert_eq!(g1["h"][0]["i"].as_str(), Some(id1.as_str()));
    assert!(g1["h"][0]["c"].as_str().unwrap().contains("明文密钥"));

    // 3. Recall with --format tsv
    let tsv = run_cli(
        dir.path(),
        port,
        &["recall", "明文密钥", "--format", "tsv"],
        None,
    );
    assert!(tsv.contains(&id1), "TSV output missing id: {tsv}");
    assert!(tsv.contains('\t'), "TSV output missing tabs: {tsv}");

    // 4. Version-locked set + --force set
    let s1_raw = run_cli(
        dir.path(),
        port,
        &["set", &id1, "--ver", &v1, "更新后的安全规则：使用环境变量"],
        None,
    );
    let s1: Value = serde_json::from_str(&s1_raw).unwrap();
    assert_eq!(s1["ok"].as_bool(), Some(true));

    let s2_raw = run_cli(
        dir.path(),
        port,
        &["set", &id1, "--force", "强制更新后的安全规则"],
        None,
    );
    let s2: Value = serde_json::from_str(&s2_raw).unwrap();
    let v3 = s2["res"][0]["v"].as_str().unwrap().to_string();

    // 5. Soft-invalidate using <id>:<ver> pair, then restore
    let pair = format!("{id1}:{v3}");
    let inv_raw = run_cli(
        dir.path(),
        port,
        &["inval", &pair, "--reason", "test"],
        None,
    );
    let inv: Value = serde_json::from_str(&inv_raw).unwrap();
    assert_eq!(inv["ok"].as_bool(), Some(true));

    let rst_raw = run_cli(dir.path(), port, &["restore", &id1], None);
    let rst: Value = serde_json::from_str(&rst_raw).unwrap();
    assert_eq!(rst["ok"].as_bool(), Some(true));

    // 6. L0 set/get + episode + audit verify
    run_cli(
        dir.path(),
        port,
        &["l0", "set", "persona", "--stdin"],
        Some("Rust AI systems engineer"),
    );
    let l0_raw = run_cli(dir.path(), port, &["l0", "get", "persona"], None);
    let l0: Value = serde_json::from_str(&l0_raw).unwrap();
    assert_eq!(
        l0["l0"]["persona"].as_str(),
        Some("Rust AI systems engineer")
    );

    run_cli(dir.path(), port, &["episode", "raw transcript item"], None);
    let q_raw = run_cli(dir.path(), port, &["ops", "queue"], None);
    let q: Value = serde_json::from_str(&q_raw).unwrap();
    assert_eq!(
        q["data"]["undistilled_episodes"].as_array().unwrap().len(),
        1
    );

    let aud_raw = run_cli(dir.path(), port, &["ops", "verify-audit"], None);
    let aud: Value = serde_json::from_str(&aud_raw).unwrap();
    assert_eq!(aud["data"]["ok"].as_bool(), Some(true));

    // 7. Daemon status & graceful stop (cleanly terminates background test daemon)
    let st_raw = run_cli(dir.path(), port, &["daemon", "status"], None);
    let st: Value = serde_json::from_str(&st_raw).unwrap();
    assert_eq!(st["running"].as_bool(), Some(true));

    let stop_raw = run_cli(dir.path(), port, &["daemon", "stop"], None);
    let stop: Value = serde_json::from_str(&stop_raw).unwrap();
    assert_eq!(stop["stopped"].as_bool(), Some(true));
}
