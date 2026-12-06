//! Universal loopback HTTP server hosting:
//! - `POST /mcp` (MCP Streamable HTTP for web/workflow agents: Claude Web, Dify, LangGraph)
//! - `POST /v1/{boot,recall,commit,ops}` (Universal REST API for OpenWebUI, ChatGPT Actions, SDKs)
//! - `GET /openapi.json` (Auto-generated OpenAPI 3.1 contract)
//! - `GET /health` (Liveness probe)
//!
//! Protected by a locally generated random Bearer token (`<data_dir>/http.token`).

use crate::core::{BUILD_ID, BootReq, CommitReq, OpsReq, RecallReq, Result, VERSION, now_unix};
use crate::engine::MemoryEngine;
use crate::ipc::dispatch_daemon_async;
use crate::northbound::mcp::handle_jsonrpc;
use crate::search::Embedder;
use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Html,
    routing::{get, post},
};
use rand::RngCore;
use schemars::schema_for;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, RwLock};
use tokio::sync::{Mutex, Notify};

const EMBEDDED_UI_HTML: &str = include_str!("ui.html");

#[derive(Clone)]
struct HttpState {
    engine: Arc<Mutex<MemoryEngine>>,
    embedder: Arc<dyn Embedder>,
    boot_etag_snap: Arc<RwLock<String>>,
    last_active: Arc<AtomicI64>,
    token: String,
    port: u16,
}

pub fn load_or_create_http_token(data_dir: &Path) -> Result<String> {
    let token_path = data_dir.join("http.token");
    if token_path.exists() {
        let existing = std::fs::read_to_string(&token_path)?.trim().to_string();
        if !existing.is_empty() {
            return Ok(existing);
        }
    }
    let mut bytes = [0u8; 24];
    rand::thread_rng().fill_bytes(&mut bytes);
    let token = format!("mem_{}", hex::encode(bytes));
    std::fs::write(&token_path, &token)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&token_path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(token)
}

pub async fn serve_http(
    data_dir: PathBuf,
    port: u16,
    engine: Arc<Mutex<MemoryEngine>>,
    embedder: Arc<dyn Embedder>,
    boot_etag_snap: Arc<RwLock<String>>,
    last_active: Arc<AtomicI64>,
    shutdown: Arc<Notify>,
) -> Result<()> {
    let token = load_or_create_http_token(&data_dir)?;
    let state = HttpState {
        engine,
        embedder,
        boot_etag_snap,
        last_active,
        token,
        port,
    };

    let app = Router::new()
        .route("/health", get(health))
        .route("/ui", get(ui_console))
        .route("/openapi.json", get(openapi_spec))
        .route("/mcp", post(mcp_http))
        .route("/v1/boot", post(rest_boot))
        .route("/v1/recall", post(rest_recall))
        .route("/v1/commit", post(rest_commit))
        .route("/v1/ops", post(rest_ops))
        .route("/v1/graph", get(rest_graph))
        .route("/v1/resolve", post(rest_resolve))
        .with_state(state);

    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("memory HTTP/MCP server listening on http://{addr}");
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown.notified().await;
        })
        .await?;
    Ok(())
}

fn check_auth(
    headers: &HeaderMap,
    expected: &str,
) -> std::result::Result<(), (StatusCode, Json<Value>)> {
    let auth = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if auth.strip_prefix("Bearer ").map(str::trim) == Some(expected) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(
                json!({"isError": true, "e": {"c": "AUTH_DENIED", "m": "missing or invalid Bearer token"}}),
            ),
        ))
    }
}

fn extract_agent(headers: &HeaderMap) -> String {
    headers
        .get("x-agent-label")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("http")
        .to_string()
}

async fn health() -> Json<Value> {
    Json(json!({ "ok": true, "name": "memory", "version": VERSION, "build_id": BUILD_ID }))
}

/// Serve the zero-dependency embedded local Web Console (`GET /ui`).
pub fn embedded_ui_html() -> &'static str {
    EMBEDDED_UI_HTML
}

async fn ui_console() -> Html<&'static str> {
    Html(EMBEDDED_UI_HTML)
}

async fn rest_graph(
    State(state): State<HttpState>,
    headers: HeaderMap,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    check_auth(&headers, &state.token)?;
    state.last_active.store(now_unix(), Ordering::Relaxed);
    let guard = state.engine.lock().await;
    let nodes: Vec<Value> = {
        let mut stmt = match guard.store.conn.prepare(
            "SELECT id, kind, scope, claim FROM claims
             WHERE invalidated_at IS NULL
               AND lower(scope) != 'private'
               AND lower(scope) NOT LIKE 'private:%'
             ORDER BY updated_at DESC LIMIT 80",
        ) {
            Ok(s) => s,
            Err(e) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"isError": true, "m": e.to_string()})),
                ));
            }
        };
        let rows = stmt
            .query_map([], |r| {
                let k = crate::core::ClaimKind::from_i64(r.get::<_, i64>(1)?);
                Ok(json!({
                    "id": r.get::<_, String>(0)?,
                    "kind": k.as_str(),
                    "scope": r.get::<_, String>(2)?,
                    "claim": r.get::<_, String>(3)?
                }))
            })
            .ok();
        rows.map(|it| it.filter_map(|r| r.ok()).collect())
            .unwrap_or_default()
    };
    let visible_ids: std::collections::HashSet<String> = nodes
        .iter()
        .filter_map(|n| n.get("id").and_then(|v| v.as_str()).map(String::from))
        .collect();
    let edges: Vec<Value> = {
        let mut stmt = match guard
            .store
            .conn
            .prepare("SELECT src_id, rel, dst_id FROM edges ORDER BY created_at DESC LIMIT 200")
        {
            Ok(s) => s,
            Err(e) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"isError": true, "m": e.to_string()})),
                ));
            }
        };
        let rows = stmt
            .query_map([], |r| {
                let rel = crate::core::EdgeRel::from_i64(r.get::<_, i64>(1)?);
                Ok(json!({
                    "src": r.get::<_, String>(0)?,
                    "rel": rel.as_str(),
                    "dst": r.get::<_, String>(2)?
                }))
            })
            .ok();
        rows.map(|it| {
            it.filter_map(|r| r.ok())
                .filter(|e| {
                    let s = e.get("src").and_then(|v| v.as_str()).unwrap_or("");
                    let d = e.get("dst").and_then(|v| v.as_str()).unwrap_or("");
                    visible_ids.contains(s) && visible_ids.contains(d)
                })
                .collect()
        })
        .unwrap_or_default()
    };
    Ok(Json(json!({ "nodes": nodes, "edges": edges })))
}

async fn rest_resolve(
    State(state): State<HttpState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    check_auth(&headers, &state.token)?;
    state.last_active.store(now_unix(), Ordering::Relaxed);
    let agent = extract_agent(&headers);
    let a_id = body["a_id"].as_str().unwrap_or("").trim().to_string();
    let b_id = body["b_id"].as_str().unwrap_or("").trim().to_string();
    let action = body["action"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if a_id.is_empty() || b_id.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({"isError": true, "m": "a_id and b_id are required"})),
        ));
    }
    let verdict = match action.as_str() {
        "supersede_a" => crate::southbound::PairVerdict::SupersedeA,
        "supersede_b" => crate::southbound::PairVerdict::SupersedeB,
        "contradict" => crate::southbound::PairVerdict::Contradict,
        "coexist" => crate::southbound::PairVerdict::Coexist,
        _ => {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"isError": true, "m": "action must be supersede_a|supersede_b|contradict|coexist"}),
                ),
            ));
        }
    };
    let mut verdicts = HashMap::new();
    verdicts.insert(0usize, verdict);
    let mut guard = state.engine.lock().await;
    match crate::southbound::apply_pair_adjudications(
        &mut guard,
        &[(a_id, b_id)],
        &verdicts,
        &agent,
    ) {
        Ok(res) => {
            if let Ok(mut snap) = state.boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
            Ok(Json(res))
        }
        Err(e) => Err((StatusCode::BAD_REQUEST, Json(e.to_wire_json()))),
    }
}

async fn openapi_spec(State(state): State<HttpState>) -> Json<Value> {
    Json(json!({
        "openapi": "3.1.0",
        "info": {
            "title": "memory — AI-Native Local Memory Kernel",
            "version": VERSION,
            "description": "Zero-prose Rust memory kernel exposing 4 compact primitives (boot, recall, commit, ops) plus MCP Streamable HTTP at /mcp."
        },
        "servers": [{ "url": format!("http://127.0.0.1:{}", state.port) }],
        "components": {
            "securitySchemes": {
                "bearerAuth": { "type": "http", "scheme": "bearer" }
            },
            "schemas": {
                "BootReq": serde_json::to_value(schema_for!(BootReq)).unwrap_or_default(),
                "RecallReq": serde_json::to_value(schema_for!(RecallReq)).unwrap_or_default(),
                "CommitReq": serde_json::to_value(schema_for!(CommitReq)).unwrap_or_default(),
                "OpsReq": serde_json::to_value(schema_for!(OpsReq)).unwrap_or_default()
            }
        },
        "security": [{ "bearerAuth": [] }],
        "paths": {
            "/v1/boot": { "post": { "operationId": "mem_boot", "summary": "L0 boot snapshot with ETag skip", "requestBody": { "content": { "application/json": { "schema": { "$ref": "#/components/schemas/BootReq" } } } }, "responses": { "200": { "description": "Compact boot payload" } } } },
            "/v1/recall": { "post": { "operationId": "mem_recall", "summary": "Hybrid RRF recall packed to token budget", "requestBody": { "content": { "application/json": { "schema": { "$ref": "#/components/schemas/RecallReq" } } } }, "responses": { "200": { "description": "Compact hits payload" } } } },
            "/v1/commit": { "post": { "operationId": "mem_commit", "summary": "Atomic batch write with dedup & version lock", "requestBody": { "content": { "application/json": { "schema": { "$ref": "#/components/schemas/CommitReq" } } } }, "responses": { "200": { "description": "Commit receipt + near-dup warnings" } } } },
            "/v1/ops": { "post": { "operationId": "mem_ops", "summary": "Status, queue, batches, audit verify, nightly GC", "requestBody": { "content": { "application/json": { "schema": { "$ref": "#/components/schemas/OpsReq" } } } }, "responses": { "200": { "description": "Ops result" } } } }
        }
    }))
}

async fn mcp_http(
    State(state): State<HttpState>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    check_auth(&headers, &state.token)?;
    state.last_active.store(now_unix(), Ordering::Relaxed);
    let agent = extract_agent(&headers);
    let eng = state.engine.clone();
    let emb = state.embedder.clone();
    let etag = state.boot_etag_snap.clone();

    let resp = handle_jsonrpc(body, move |tool, args| async move {
        dispatch_daemon_async(&eng, &emb, &etag, &tool, args, &agent, None)
            .await
            .map_err(|e| e.to_wire_json())
    })
    .await
    .unwrap_or_else(|| json!({"ok": true}));

    Ok(Json(resp))
}

async fn rest_dispatch(
    state: HttpState,
    headers: HeaderMap,
    method: &str,
    body: Value,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    check_auth(&headers, &state.token)?;
    state.last_active.store(now_unix(), Ordering::Relaxed);
    let agent = extract_agent(&headers);
    match dispatch_daemon_async(
        &state.engine,
        &state.embedder,
        &state.boot_etag_snap,
        method,
        body,
        &agent,
        None,
    )
    .await
    {
        Ok(val) => Ok(Json(val)),
        Err(err) => Err((StatusCode::BAD_REQUEST, Json(err.to_wire_json()))),
    }
}

async fn rest_boot(
    State(s): State<HttpState>,
    h: HeaderMap,
    Json(b): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    rest_dispatch(s, h, "mem_boot", b).await
}
async fn rest_recall(
    State(s): State<HttpState>,
    h: HeaderMap,
    Json(b): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    rest_dispatch(s, h, "mem_recall", b).await
}
async fn rest_commit(
    State(s): State<HttpState>,
    h: HeaderMap,
    Json(b): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    rest_dispatch(s, h, "mem_commit", b).await
}
async fn rest_ops(
    State(s): State<HttpState>,
    h: HeaderMap,
    Json(b): Json<Value>,
) -> std::result::Result<Json<Value>, (StatusCode, Json<Value>)> {
    rest_dispatch(s, h, "mem_ops", b).await
}
