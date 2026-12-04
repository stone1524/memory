//! Cross-platform local IPC (Windows Named Pipe / Unix Domain Socket),
//! auto-spawning warm single-instance daemon, protocol build-ID hot handoff,
//! and 30-minute idle auto-sleep watchdog.

use crate::core::{
    BUILD_ID, BootReq, CommitReq, MemoryError, OpsReq, RecallReq, Result, sha256_hex,
};
use crate::engine::MemoryEngine;
use crate::northbound::http;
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
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Notify};

pub const DEFAULT_IDLE_SLEEP_SECS: u64 = 1800; // 30 minutes

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IpcRequest {
    pub build_id: String,
    pub agent: String,
    pub method: String,
    pub params: serde_json::Value,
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

/// Deterministic per-data-dir local IPC endpoint name (Windows Named Pipe / Unix Socket).
pub fn ipc_name_for(data_dir: &Path) -> Result<Name<'static>> {
    let key = &sha256_hex(data_dir.to_string_lossy().as_bytes())[..12];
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
fn cleanup_stale_socket(data_dir: &Path) {
    let key = &sha256_hex(data_dir.to_string_lossy().as_bytes())[..12];
    let sock_path = data_dir.join(format!("memory-{key}.sock"));
    let _ = std::fs::remove_file(sock_path);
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
    match method {
        "mem_boot" => {
            let req: BootReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let resp = engine.boot(req)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_recall" => {
            let req: RecallReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let resp = engine.recall(req)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_commit" => {
            let req: CommitReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let resp = engine.commit(req, agent)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "mem_ops" => {
            let req: OpsReq = serde_json::from_value(params)
                .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?;
            let resp = engine.ops(req, agent)?;
            Ok(serde_json::to_value(resp).unwrap_or_default())
        }
        "__ping" => Ok(serde_json::json!({ "pong": true, "build_id": BUILD_ID })),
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

fn spawn_daemon_detached(
    data_dir: &Path,
    semantic: bool,
    model: Option<&str>,
    http_port: Option<u16>,
) -> Result<()> {
    let exe = std::env::current_exe()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--data-dir").arg(data_dir);
    if !semantic {
        cmd.arg("--no-semantic");
    }
    if let Some(m) = model {
        cmd.arg("--model").arg(m);
    }
    if let Some(port) = http_port {
        cmd.arg("--http-port").arg(port.to_string());
    }
    cmd.arg("daemon");
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x00000008;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NO_WINDOW);
    }

    cmd.spawn()?;
    Ok(())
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
    std::thread::Builder::new()
        .name("memory-prewarm".into())
        .spawn(move || {
            let _ = embedder.prewarm();
        })
        .ok();

    let engine = Arc::new(Mutex::new(engine));
    let last_active = Arc::new(AtomicI64::new(crate::core::now_unix()));
    let shutdown = Arc::new(Notify::new());

    // Bind local IPC listener
    cleanup_stale_socket(&data_dir);
    let name = ipc_name_for(&data_dir)?;
    let listener = ListenerOptions::new()
        .name(name)
        .create_tokio()
        .map_err(|e| MemoryError::Internal(format!("failed to bind local IPC: {e}")))?;

    // Optional loopback HTTP server (MCP Streamable HTTP + REST + OpenAPI 3.1)
    if let Some(port) = http_port {
        let http_engine = engine.clone();
        let http_active = last_active.clone();
        let http_dir = data_dir.clone();
        let http_shutdown = shutdown.clone();
        tokio::spawn(async move {
            if let Err(e) =
                http::serve_http(http_dir, port, http_engine, http_active, http_shutdown).await
            {
                tracing::warn!("HTTP server stopped: {e}");
            }
        });
    }

    // Idle auto-sleep watchdog (0 = disable auto-sleep)
    if idle_sleep_secs > 0 {
        let watch_active = last_active.clone();
        let watch_shutdown = shutdown.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(30));
            loop {
                interval.tick().await;
                let idle = crate::core::now_unix() - watch_active.load(Ordering::Relaxed);
                if idle >= idle_sleep_secs as i64 {
                    tracing::info!("daemon idle for {idle}s; shutting down cleanly");
                    watch_shutdown.notify_waiters();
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
                let active = last_active.clone();
                let sd = shutdown.clone();
                tokio::spawn(async move {
                    handle_ipc_client(stream, eng, active, sd).await;
                });
            }
        }
    }

    cleanup_stale_socket(&data_dir);
    Ok(())
}

async fn handle_ipc_client(
    stream: Stream,
    engine: Arc<Mutex<MemoryEngine>>,
    last_active: Arc<AtomicI64>,
    shutdown: Arc<Notify>,
) {
    let (reader, mut writer) = tokio::io::split(stream);
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        if line.trim().is_empty() {
            continue;
        }
        last_active.store(crate::core::now_unix(), Ordering::Relaxed);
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

        let reply = {
            let mut guard = engine.lock().await;
            match dispatch_in_process(&mut guard, &req.method, req.params, &req.agent) {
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
            }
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
        let old = exe.with_extension("old.exe");
        if old.exists() {
            let _ = std::fs::remove_file(old);
        }
    }
}
