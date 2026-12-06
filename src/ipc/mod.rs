//! Cross-platform local IPC (Windows Named Pipe / Unix Domain Socket),
//! auto-spawning warm single-instance daemon, protocol build-ID hot handoff,
//! and 30-minute idle auto-sleep watchdog.

use crate::core::{
    BUILD_ID, BootReq, BootResp, CommitOp, CommitReq, MemoryError, OpsReq, RecallReq, Result,
    now_unix, sha256_hex,
};
use crate::engine::{MemoryEngine, strip_query_wrapper};
use crate::northbound::http;
use crate::scope::{detect_git_scope, resolve_workspace_scope};
use crate::search::Embedder;
use crate::southbound::{LlmConfig, run_distill_batch_off_lock};
#[cfg(not(windows))]
use interprocess::local_socket::{GenericFilePath, ToFsName};
#[cfg(windows)]
use interprocess::local_socket::{GenericNamespaced, ToNsName};
use interprocess::local_socket::{
    ListenerOptions, Name,
    tokio::{Stream, prelude::*},
};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Notify};

pub const DEFAULT_IDLE_SLEEP_SECS: u64 = 1800; // 30 minutes
const IDLE_AUTO_DISTILL_SECS: i64 = 45;
const AUTO_NIGHTLY_INTERVAL_SECS: i64 = 86_400;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcRequest {
    pub build_id: String,
    pub agent: String,
    pub method: String,
    pub params: serde_json::Value,
    /// Caller working directory (injected by CLI / MCP stdio shim / hooks for Git Auto-Scope).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcResponse {
    pub ok: bool,
    pub build_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<serde_json::Value>,
}

/// Canonicalize & normalize a data directory path so equivalent spellings
/// (`E:\AI-Memory\data`, `e:\ai-memory\data\`, `E:/AI-Memory/data`) always hash to
/// the exact same IPC endpoint and never spawn split-brain daemons.
pub fn normalize_data_dir_key(data_dir: &Path) -> String {
    let resolved = if data_dir.exists() {
        std::fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf())
    } else if data_dir.is_absolute() {
        data_dir.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(data_dir)
    } else {
        data_dir.to_path_buf()
    };

    let mut s = resolved.to_string_lossy().replace('\\', "/");
    if let Some(stripped) = s.strip_prefix("//?/") {
        s = stripped.to_string();
    }
    while s.len() > 1 && s.ends_with('/') {
        #[cfg(windows)]
        if s.len() == 3 && s.as_bytes()[1] == b':' {
            break;
        }
        s.pop();
    }
    #[cfg(windows)]
    {
        s = s.to_lowercase();
    }
    s
}

/// Deterministic per-data-dir local IPC endpoint name (Windows Named Pipe / Unix Socket).
pub fn ipc_name_for(data_dir: &Path) -> Result<Name<'static>> {
    let norm = normalize_data_dir_key(data_dir);
    let key = &sha256_hex(norm.as_bytes())[..12];
    #[cfg(windows)]
    {
        let pipe_name = format!("stone1524-memory-{key}");
        pipe_name
            .to_ns_name::<GenericNamespaced>()
            .map_err(|e| MemoryError::Internal(format!("invalid pipe name: {e}")))
    }
    #[cfg(not(windows))]
    {
        let sock_path = data_dir.join(format!("memory-{key}.sock"));
        sock_path
            .to_fs_name::<GenericFilePath>()
            .map_err(|e| MemoryError::Internal(format!("invalid socket path: {e}")))
    }
}

#[cfg(not(windows))]
fn socket_file_path(data_dir: &Path) -> PathBuf {
    let norm = normalize_data_dir_key(data_dir);
    let key = &sha256_hex(norm.as_bytes())[..12];
    data_dir.join(format!("memory-{key}.sock"))
}

#[cfg(not(windows))]
fn cleanup_stale_socket(data_dir: &Path) {
    let _ = std::fs::remove_file(socket_file_path(data_dir));
}

#[cfg(windows)]
fn cleanup_stale_socket(_data_dir: &Path) {}

/// Dispatch a request directly against an in-process `MemoryEngine`.
pub fn dispatch_in_process(
    engine: &mut MemoryEngine,
    method: &str,
    params: serde_json::Value,
    agent: &str,
) -> Result<serde_json::Value> {
    dispatch_in_process_with_cwd(engine, method, params, agent, None)
}

pub fn dispatch_in_process_with_cwd(
    engine: &mut MemoryEngine,
    method: &str,
    params: serde_json::Value,
    agent: &str,
    cwd: Option<&str>,
) -> Result<serde_json::Value> {
    let auto_scope =
        cwd.and_then(|c| resolve_workspace_scope(Path::new(c), &engine.store.data_dir));
    match method {
        "mem_boot" => {
            let mut req: BootReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            if req.scope.is_none() {
                req.scope = auto_scope;
            }
            let resp = engine.boot(req)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_recall" => {
            let mut req: RecallReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            if req.scope.is_none()
                && req.prefer_scope.is_none()
                && req.ids.as_ref().map(|v| v.is_empty()).unwrap_or(true)
            {
                req.prefer_scope = auto_scope;
            }
            let resp = engine.recall(req)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_commit" => {
            let mut req: CommitReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            if let Some(ref sc) = auto_scope {
                for op in &mut req.ops {
                    if let CommitOp::Episode { scope, .. } = op {
                        if scope.is_none() {
                            *scope = Some(sc.clone());
                        }
                    }
                }
            }
            let resp = engine.commit(req, agent)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_ops" => {
            let req: OpsReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let resp = engine.ops(req, agent)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "__ping" => Ok(serde_json::json!({
            "pong": true,
            "build_id": BUILD_ID,
            "version": crate::core::VERSION,
            "pid": std::process::id()
        })),
        "__reload" => engine.reload_from_disk(),
        _ => Err(MemoryError::InvalidArgs(format!(
            "unknown method: {method}"
        ))),
    }
}

/// Async off-lock dispatcher shared by IPC and HTTP:
/// 1) Lock-free `mem_boot` ETag fast path (`<0.2ms`, never waits on `engine` mutex)
/// 2) Off-lock `spawn_blocking` ONNX embedding for `mem_recall` and `mem_commit`
/// 3) Auto-injects Git Auto-Scope from caller `cwd` when `scope` is omitted.
pub async fn dispatch_daemon_async(
    engine: &Arc<Mutex<MemoryEngine>>,
    embedder: &Arc<dyn Embedder>,
    boot_etag_snap: &Arc<RwLock<String>>,
    method: &str,
    params: serde_json::Value,
    agent: &str,
    cwd: Option<&str>,
) -> Result<serde_json::Value> {
    let auto_scope = match cwd {
        Some(c) => match detect_git_scope(Path::new(c)) {
            Some(sc) => Some(sc),
            None => {
                let ddir = engine.lock().await.store.data_dir.clone();
                resolve_workspace_scope(Path::new(c), &ddir)
            }
        },
        None => None,
    };

    match method {
        "mem_boot" => {
            let mut req: BootReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            // True lock-free ETag short-circuit (<0.2ms even while background reindex/distill runs)
            if let Some(ref client_etag) = req.etag {
                if let Ok(cur) = boot_etag_snap.read() {
                    if client_etag == cur.as_str() {
                        let resp = BootResp {
                            u: 1,
                            e: cur.clone(),
                            uc: Some(true),
                            l0: None,
                            scopes: None,
                            q: None,
                        };
                        return Ok(serde_json::to_value(resp).unwrap_or_default());
                    }
                }
            }
            if req.scope.is_none() {
                req.scope = auto_scope;
            }
            let guard = engine.lock().await;
            let resp = guard.boot(req)?;
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_recall" => {
            let mut req: RecallReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            if req.scope.is_none()
                && req.prefer_scope.is_none()
                && req.ids.as_ref().map(|v| v.is_empty()).unwrap_or(true)
            {
                req.prefer_scope = auto_scope;
            }
            // Off-lock ONNX query encoding so concurrent readers/writers don't stall
            let precomputed_qvec = if embedder.is_semantic()
                && req.ids.as_ref().map(|v| v.is_empty()).unwrap_or(true)
            {
                if let Some(qtext) = req.q.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    let q_owned = strip_query_wrapper(qtext).to_string();
                    let emb = embedder.clone();
                    tokio::task::spawn_blocking(move || emb.encode_query(&q_owned))
                        .await
                        .ok()
                        .and_then(|r| r.ok())
                } else {
                    None
                }
            } else {
                None
            };
            let mut guard = engine.lock().await;
            let resp = guard.recall_with_precomputed(req, precomputed_qvec)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_commit" => {
            let mut req: CommitReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            if let Some(ref sc) = auto_scope {
                for op in &mut req.ops {
                    if let CommitOp::Episode { scope, .. } = op {
                        if scope.is_none() {
                            *scope = Some(sc.clone());
                        }
                    }
                }
            }
            // Off-lock batched ONNX passage encoding
            let precomputed = if embedder.is_semantic() {
                let req_clone = req.clone();
                let emb = embedder.clone();
                tokio::task::spawn_blocking(move || {
                    MemoryEngine::precompute_commit_vecs(emb.as_ref(), &req_clone)
                })
                .await
                .ok()
            } else {
                None
            };
            let mut guard = engine.lock().await;
            let resp = guard.commit_with_precomputed(req, agent, precomputed)?;
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_ops" => {
            let req: OpsReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let mut guard = engine.lock().await;
            let resp = guard.ops(req, agent)?;
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "__boot_context" => {
            let req_scope = params
                .get("scope")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(String::from)
                .or(auto_scope);
            let budget = params
                .get("budget")
                .and_then(|v| v.as_u64())
                .map(|b| b as u32)
                .unwrap_or(220);
            let mut guard = engine.lock().await;
            let boot = guard.boot(BootReq {
                etag: None,
                scope: req_scope.clone(),
            })?;
            let recall = guard.recall_with_precomputed(
                RecallReq {
                    q: None,
                    scope: req_scope,
                    kinds: Some(vec![
                        crate::core::ClaimKind::Rule,
                        crate::core::ClaimKind::Pitfall,
                        crate::core::ClaimKind::Decision,
                        crate::core::ClaimKind::Workflow,
                        crate::core::ClaimKind::Fact,
                    ]),
                    budget: Some(budget),
                    hop: Some(0),
                    ..Default::default()
                },
                None,
            )?;
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(serde_json::json!({ "boot": boot, "recall": recall }))
        }
        "__ping" => Ok(serde_json::json!({
            "pong": true,
            "build_id": BUILD_ID,
            "version": crate::core::VERSION,
            "pid": std::process::id()
        })),
        "__reload" => {
            let mut guard = engine.lock().await;
            let res = guard.reload_from_disk()?;
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(res)
        }
        _ => Err(MemoryError::InvalidArgs(format!(
            "unknown method: {method}"
        ))),
    }
}

/// Connect to the warm daemon (auto-spawning it detached if absent), performing build-ID
/// hot handoff if the running daemon is an older version.
pub async fn send_or_spawn(
    data_dir: &Path,
    req: IpcRequest,
    semantic: bool,
    model: Option<&str>,
    http_port: Option<u16>,
) -> Result<IpcResponse> {
    // 1. Fast path: try connecting to already-warm daemon (<3ms)
    if let Ok(resp) = try_send_once(data_dir, &req).await {
        if resp.build_id == BUILD_ID || req.method == "__drain" {
            return Ok(resp);
        }
        // Build mismatch: gracefully drain old daemon for zero-downtime hot handoff
        let drain = IpcRequest {
            build_id: BUILD_ID.to_string(),
            agent: "handoff".to_string(),
            method: "__drain".to_string(),
            params: serde_json::json!({}),
            cwd: None,
        };
        let _ = try_send_once(data_dir, &drain).await;
        tokio::time::sleep(Duration::from_millis(80)).await;
    }

    // 2. Spawn detached warm daemon in background
    spawn_daemon_detached(data_dir, semantic, model, http_port)?;

    // 3. Poll briefly until pipe/socket accepts connections
    for attempt in 0..40 {
        tokio::time::sleep(Duration::from_millis(if attempt < 10 { 25 } else { 75 })).await;
        if let Ok(resp) = try_send_once(data_dir, &req).await {
            return Ok(resp);
        }
    }

    Err(MemoryError::Internal(
        "timed out waiting for local memory daemon to start".into(),
    ))
}

async fn try_send_once(data_dir: &Path, req: &IpcRequest) -> Result<IpcResponse> {
    let name = ipc_name_for(data_dir)?;
    let stream = Stream::connect(name).await.map_err(|e| {
        MemoryError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionRefused,
            e,
        ))
    })?;
    let (reader, mut writer) = tokio::io::split(stream);
    let mut line = serde_json::to_string(req).map_err(|e| MemoryError::Internal(e.to_string()))?;
    line.push('\n');
    writer.write_all(line.as_bytes()).await?;
    writer.flush().await?;

    let mut buf_reader = BufReader::new(reader);
    let mut resp_line = String::new();
    buf_reader.read_line(&mut resp_line).await?;
    if resp_line.trim().is_empty() {
        return Err(MemoryError::Internal("empty IPC reply".into()));
    }
    serde_json::from_str(&resp_line).map_err(|e| MemoryError::Internal(e.to_string()))
}

/// Probe whether a warm daemon is currently running for `data_dir` without spawning one.
pub async fn try_ping(data_dir: &Path) -> Result<IpcResponse> {
    let req = IpcRequest {
        build_id: BUILD_ID.to_string(),
        agent: "cli".to_string(),
        method: "__ping".to_string(),
        params: serde_json::json!({}),
        cwd: None,
    };
    try_send_once(data_dir, &req).await
}

/// Gracefully stop a running warm daemon if present (returns `true` if a daemon acknowledged).
pub async fn try_drain(data_dir: &Path) -> bool {
    let req = IpcRequest {
        build_id: BUILD_ID.to_string(),
        agent: "cli".to_string(),
        method: "__drain".to_string(),
        params: serde_json::json!({}),
        cwd: None,
    };
    try_send_once(data_dir, &req).await.is_ok()
}

/// Ask an already-running warm daemon to reload its in-memory VectorPool & ETag from SQLite.
pub async fn try_reload(data_dir: &Path) -> bool {
    let req = IpcRequest {
        build_id: BUILD_ID.to_string(),
        agent: "cli".to_string(),
        method: "__reload".to_string(),
        params: serde_json::json!({}),
        cwd: None,
    };
    try_send_once(data_dir, &req)
        .await
        .map(|r| r.ok)
        .unwrap_or(false)
}

/// Spawn a detached background daemon (public for `memory daemon start|restart`).
pub fn spawn_daemon_detached(
    data_dir: &Path,
    semantic: bool,
    model: Option<&str>,
    http_port: Option<u16>,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    let mut args: Vec<String> = vec![
        "--data-dir".to_string(),
        data_dir.to_string_lossy().into_owned(),
    ];
    if !semantic {
        args.push("--no-semantic".to_string());
    }
    let cfg_model = crate::config::load_config(data_dir).daemon.model;
    let effective_model = model.map(str::trim).filter(|s| !s.is_empty()).or_else(|| {
        let m = cfg_model.trim();
        if m.is_empty() { None } else { Some(m) }
    });
    if let Some(m) = effective_model {
        args.push("--model".to_string());
        args.push(m.to_string());
    }
    if let Some(port) = http_port {
        args.push("--http-port".to_string());
        args.push(port.to_string());
    }
    args.push("daemon".to_string());

    #[cfg(windows)]
    {
        win_spawn::spawn_no_inherit(&exe, &args)
    }

    #[cfg(not(windows))]
    {
        let mut cmd = std::process::Command::new(exe);
        cmd.args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        cmd.spawn()?;
        Ok(())
    }
}

#[cfg(windows)]
mod win_spawn {
    use crate::core::{MemoryError, Result};
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        lp_reserved: *mut u16,
        lp_desktop: *mut u16,
        lp_title: *mut u16,
        dw_x: u32,
        dw_y: u32,
        dw_x_size: u32,
        dw_y_size: u32,
        dw_x_count_chars: u32,
        dw_y_count_chars: u32,
        dw_fill_attribute: u32,
        dw_flags: u32,
        w_show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        h_std_input: isize,
        h_std_output: isize,
        h_std_error: isize,
    }

    #[repr(C)]
    struct ProcessInformation {
        h_process: isize,
        h_thread: isize,
        dw_process_id: u32,
        dw_thread_id: u32,
    }

    unsafe extern "system" {
        fn CreateProcessW(
            lp_application_name: *const u16,
            lp_command_line: *mut u16,
            lp_process_attributes: *const core::ffi::c_void,
            lp_thread_attributes: *const core::ffi::c_void,
            b_inherit_handles: i32,
            dw_creation_flags: u32,
            lp_environment: *const core::ffi::c_void,
            lp_current_directory: *const u16,
            lp_startup_info: *const StartupInfoW,
            lp_process_information: *mut ProcessInformation,
        ) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    fn quote_arg(arg: &str) -> String {
        if !arg.is_empty()
            && !arg
                .chars()
                .any(|c| matches!(c, ' ' | '\t' | '"' | '\n' | '\r'))
        {
            return arg.to_string();
        }
        let mut out = String::with_capacity(arg.len() + 2);
        out.push('"');
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => backslashes += 1,
                '"' => {
                    for _ in 0..(backslashes * 2 + 1) {
                        out.push('\\');
                    }
                    out.push('"');
                    backslashes = 0;
                }
                _ => {
                    for _ in 0..backslashes {
                        out.push('\\');
                    }
                    backslashes = 0;
                    out.push(ch);
                }
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push('\\');
        }
        out.push('"');
        out
    }

    fn to_wide_null(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    /// Spawn a Windows process with `bInheritHandles = FALSE` so PowerShell stdout capture pipes
    /// are never inherited by the background daemon.
    pub fn spawn_no_inherit(exe: &Path, args: &[String]) -> Result<()> {
        let app_wide = to_wide_null(exe.as_os_str());
        let mut cmdline = quote_arg(&exe.to_string_lossy());
        for a in args {
            cmdline.push(' ');
            cmdline.push_str(&quote_arg(a));
        }
        let mut cmd_wide = to_wide_null(OsStr::new(&cmdline));

        let si = StartupInfoW {
            cb: std::mem::size_of::<StartupInfoW>() as u32,
            lp_reserved: std::ptr::null_mut(),
            lp_desktop: std::ptr::null_mut(),
            lp_title: std::ptr::null_mut(),
            dw_x: 0,
            dw_y: 0,
            dw_x_size: 0,
            dw_y_size: 0,
            dw_x_count_chars: 0,
            dw_y_count_chars: 0,
            dw_fill_attribute: 0,
            dw_flags: 0,
            w_show_window: 0,
            cb_reserved2: 0,
            lp_reserved2: std::ptr::null_mut(),
            h_std_input: 0,
            h_std_output: 0,
            h_std_error: 0,
        };
        let mut pi = ProcessInformation {
            h_process: 0,
            h_thread: 0,
            dw_process_id: 0,
            dw_thread_id: 0,
        };

        let ok = unsafe {
            CreateProcessW(
                app_wide.as_ptr(),
                cmd_wide.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0, // bInheritHandles = FALSE
                DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
                std::ptr::null(),
                std::ptr::null(),
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            return Err(MemoryError::Io(std::io::Error::last_os_error()));
        }
        unsafe {
            if pi.h_thread != 0 {
                CloseHandle(pi.h_thread);
            }
            if pi.h_process != 0 {
                CloseHandle(pi.h_process);
            }
        }
        Ok(())
    }
}

/// Run the single-instance warm daemon serving local IPC + optional loopback HTTP (MCP Streamable HTTP + REST/OpenAPI).
pub async fn run_daemon(
    data_dir: PathBuf,
    engine: MemoryEngine,
    idle_sleep_secs: u64,
    http_port: Option<u16>,
) -> Result<()> {
    // Sweep any leftover `.old.exe` from prior self-upgrade on Windows
    cleanup_old_binary();

    // Background ONNX prewarm so first semantic query runs in ~2ms
    let embedder = engine.embedder.clone();
    let prewarm_emb = embedder.clone();
    std::thread::Builder::new()
        .name("memory-prewarm".into())
        .spawn(move || {
            let _ = crate::store::tokenize_for_fts("warmup");
            let _ = prewarm_emb.prewarm();
        })
        .ok();

    let boot_etag_snap = Arc::new(RwLock::new(engine.current_boot_etag()));
    let engine = Arc::new(Mutex::new(engine));
    let last_active = Arc::new(AtomicI64::new(now_unix()));
    let shutdown = Arc::new(Notify::new());

    // Bind local IPC listener
    cleanup_stale_socket(&data_dir);
    let name = ipc_name_for(&data_dir)?;
    let listener = ListenerOptions::new()
        .name(name)
        .create_tokio()
        .map_err(|e| MemoryError::Internal(format!("failed to bind local IPC: {e}")))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(
            socket_file_path(&data_dir),
            std::fs::Permissions::from_mode(0o600),
        );
    }

    // Optional loopback HTTP server (MCP Streamable HTTP + REST + OpenAPI 3.1)
    if let Some(port) = http_port {
        let http_engine = engine.clone();
        let http_embedder = embedder.clone();
        let http_etag = boot_etag_snap.clone();
        let http_active = last_active.clone();
        let http_dir = data_dir.clone();
        let http_shutdown = shutdown.clone();
        tokio::spawn(async move {
            if let Err(e) = http::serve_http(
                http_dir,
                port,
                http_engine,
                http_embedder,
                http_etag,
                http_active,
                http_shutdown,
            )
            .await
            {
                tracing::warn!("HTTP server stopped: {e}");
            }
        });
    }

    // Background 30s maintenance loop:
    // 1) Flush buffered ACT-R recall hit_count in a single SQLite transaction
    // 2) Idle auto-distill (off-lock, >=45s idle, exponential backoff on failure)
    // 3) Daily auto-nightly GC (every 24h when idle >=60s)
    // 4) Idle auto-sleep watchdog (when idle_sleep_secs > 0)
    {
        let bg_engine = engine.clone();
        let bg_etag = boot_etag_snap.clone();
        let bg_active = last_active.clone();
        let bg_shutdown = shutdown.clone();
        let bg_data_dir = data_dir.clone();
        let file_cfg = crate::config::load_config(&data_dir);
        let auto_distill_enabled = std::env::var("MEMORY_AUTO_DISTILL")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(file_cfg.daemon.auto_distill);
        let effective_idle_sleep = if idle_sleep_secs > 0 {
            idle_sleep_secs
        } else {
            file_cfg.daemon.idle_sleep_secs
        };

        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            let mut distill_backoff_until: i64 = 0;
            let mut distill_fail_streak: u32 = 0;

            loop {
                interval.tick().await;
                let now = now_unix();
                let idle = now - bg_active.load(Ordering::Relaxed);

                // 1) Periodic batched hit_count flush
                {
                    let mut guard = bg_engine.lock().await;
                    let _ = guard.flush_pending_hits();
                }

                // 2) Off-lock idle auto-distillation (if LLM endpoint configured via env or config.toml)
                if auto_distill_enabled
                    && idle >= IDLE_AUTO_DISTILL_SECS
                    && now >= distill_backoff_until
                {
                    if let Some(cfg) = LlmConfig::from_env_or_config(&bg_data_dir) {
                        let has_pending = {
                            let guard = bg_engine.lock().await;
                            guard
                                .store
                                .conn
                                .query_row(
                                    "SELECT COUNT(*) FROM episodes WHERE distilled = 0",
                                    [],
                                    |r| r.get::<_, i64>(0),
                                )
                                .unwrap_or(0)
                                > 0
                        };
                        if has_pending {
                            match run_distill_batch_off_lock(
                                bg_engine.clone(),
                                bg_etag.clone(),
                                &cfg,
                                5,
                            )
                            .await
                            {
                                Ok(_) => {
                                    distill_fail_streak = 0;
                                    distill_backoff_until = 0;
                                }
                                Err(e) => {
                                    tracing::warn!("idle auto-distill error: {e}");
                                    distill_fail_streak = (distill_fail_streak + 1).min(4);
                                    let wait_s = match distill_fail_streak {
                                        1 => 60,
                                        2 => 300,
                                        3 => 900,
                                        _ => 1800,
                                    };
                                    distill_backoff_until = now + wait_s;
                                }
                            }
                        }
                    }
                }

                // 3) Daily 24h auto-nightly maintenance when idle
                if idle >= 60 {
                    let should_nightly = {
                        let guard = bg_engine.lock().await;
                        let last = guard
                            .store
                            .get_kv("last_nightly_at")
                            .ok()
                            .flatten()
                            .and_then(|s| s.parse::<i64>().ok())
                            .unwrap_or(0);
                        now - last >= AUTO_NIGHTLY_INTERVAL_SECS
                    };
                    if should_nightly {
                        let mut guard = bg_engine.lock().await;
                        if guard
                            .ops(
                                OpsReq {
                                    act: crate::core::OpsAction::Nightly,
                                },
                                "daemon-auto",
                            )
                            .is_ok()
                        {
                            if let Ok(mut snap) = bg_etag.write() {
                                *snap = guard.current_boot_etag();
                            }
                        }
                    }
                }

                // 4) Idle auto-sleep
                if effective_idle_sleep > 0 && idle >= effective_idle_sleep as i64 {
                    tracing::info!("daemon idle for {idle}s; shutting down cleanly");
                    bg_shutdown.notify_waiters();
                    break;
                }
            }
        });
    }

    loop {
        tokio::select! {
            _ = shutdown.notified() => {
                break;
            }
            _ = tokio::signal::ctrl_c() => {
                break;
            }
            accepted = listener.accept() => {
                let Ok(stream) = accepted else { continue };
                let eng = engine.clone();
                let emb = embedder.clone();
                let etag = boot_etag_snap.clone();
                let active = last_active.clone();
                let sd = shutdown.clone();
                tokio::spawn(async move {
                    handle_ipc_client(stream, eng, emb, etag, active, sd).await;
                });
            }
        }
    }

    // Flush any pending in-memory ACT-R hits before daemon exits cleanly
    {
        let mut guard = engine.lock().await;
        let _ = guard.flush_pending_hits();
    }
    cleanup_stale_socket(&data_dir);
    Ok(())
}

async fn handle_ipc_client(
    stream: Stream,
    engine: Arc<Mutex<MemoryEngine>>,
    embedder: Arc<dyn Embedder>,
    boot_etag_snap: Arc<RwLock<String>>,
    last_active: Arc<AtomicI64>,
    shutdown: Arc<Notify>,
) {
    let (reader, mut writer) = tokio::io::split(stream);
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        last_active.store(now_unix(), Ordering::Relaxed);
        let req: IpcRequest = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                let err_resp = IpcResponse {
                    ok: false,
                    build_id: BUILD_ID.to_string(),
                    data: None,
                    error: Some(MemoryError::InvalidArgs(e.to_string()).to_wire_json()),
                };
                let _ = write_ipc_reply(&mut writer, &err_resp).await;
                continue;
            }
        };

        if req.method == "__drain" {
            {
                let mut guard = engine.lock().await;
                let _ = guard.flush_pending_hits();
            }
            let ok_resp = IpcResponse {
                ok: true,
                build_id: BUILD_ID.to_string(),
                data: Some(serde_json::json!({"draining": true})),
                error: None,
            };
            let _ = write_ipc_reply(&mut writer, &ok_resp).await;
            shutdown.notify_waiters();
            break;
        }

        let reply = match dispatch_daemon_async(
            &engine,
            &embedder,
            &boot_etag_snap,
            &req.method,
            req.params,
            &req.agent,
            req.cwd.as_deref(),
        )
        .await
        {
            Ok(data) => IpcResponse {
                ok: true,
                build_id: BUILD_ID.to_string(),
                data: Some(data),
                error: None,
            },
            Err(err) => IpcResponse {
                ok: false,
                build_id: BUILD_ID.to_string(),
                data: None,
                error: Some(err.to_wire_json()),
            },
        };
        if write_ipc_reply(&mut writer, &reply).await.is_err() {
            break;
        }
    }
}

async fn write_ipc_reply<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    resp: &IpcResponse,
) -> std::io::Result<()> {
    let mut s =
        serde_json::to_string(resp).unwrap_or_else(|_| r#"{"ok":false,"build_id":""}"#.into());
    s.push('\n');
    writer.write_all(s.as_bytes()).await?;
    writer.flush().await
}

fn cleanup_old_binary() {
    if let Ok(exe) = std::env::current_exe() {
        let mut old_os = exe.as_os_str().to_os_string();
        old_os.push(".old");
        let old = PathBuf::from(old_os);
        if old.exists() {
            let _ = std::fs::remove_file(old);
        }
        // Also sweep legacy v0.1.0 `.old.exe` suffix if present
        let legacy = exe.with_extension("old.exe");
        if legacy != exe && legacy.exists() {
            let _ = std::fs::remove_file(legacy);
        }
    }
}
