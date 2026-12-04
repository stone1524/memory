//! Spec-compliant MCP JSON-RPC 2.0 handler shared by both `memory stdio` (<3ms thin IPC shim)
//! and `POST /mcp` (MCP Streamable HTTP). Publishes 4 deep primitives with exact compile-time
//! JSON Schemas (-86% token tax vs legacy 15-tool servers) and single-channel compact JSON output.

use crate::core::{BootReq, CommitReq, OpsReq, RecallReq, VERSION};
use crate::ipc::{IpcRequest, send_or_spawn};
use schemars::schema_for;
use serde_json::{Value, json};
use std::path::Path;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const PROTOCOL_VERSION: &str = "2025-06-18";

/// Exact `tools/list` payload with full compile-time enums & nested schemas preserved.
pub fn mcp_tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "mem_boot",
                "description": "L0 session boot: returns compiled core rules/persona, active scope counts, and pending queue count. Pass last etag (`e`) for 19-byte unchanged skip (0 SQL scans).",
                "inputSchema": serde_json::to_value(schema_for!(BootReq)).unwrap_or_default()
            },
            {
                "name": "mem_recall",
                "description": "1-step hybrid recall (FTS5 + local ONNX INT8 vectors + RRF + 1-hop graph + ACT-R utility) packed greedily into `budget` tokens. Automatically hides superseded/invalidated claims unless hist=true. Output carries `u:1` (untrusted data).",
                "inputSchema": serde_json::to_value(schema_for!(RecallReq)).unwrap_or_default()
            },
            {
                "name": "mem_commit",
                "description": "Single-transaction atomic batch writes: add (auto-dedups >=0.985, warns 0.86..0.985), set/inval (mandatory 8-hex version lock `v`), restore (hot or cold archive), l0_set, or episode. Physical delete does not exist.",
                "inputSchema": serde_json::to_value(schema_for!(CommitReq)).unwrap_or_default()
            },
            {
                "name": "mem_ops",
                "description": "Engine diagnostics & lifecycle control: status, queue, batches, verify_audit (SHA-256 chain), or nightly (TTL expire + 90d decay + 30d cold eviction + WAL truncate).",
                "inputSchema": serde_json::to_value(schema_for!(OpsReq)).unwrap_or_default()
            }
        ]
    })
}

/// Handle a single MCP JSON-RPC 2.0 request frame (used by both stdio shim and Streamable HTTP).
pub async fn handle_jsonrpc<F, Fut>(msg: Value, dispatch_tool: F) -> Option<Value>
where
    F: FnOnce(String, Value) -> Fut,
    Fut: std::future::Future<Output = std::result::Result<Value, Value>>,
{
    let id = msg.get("id").cloned();
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    // Notifications (no `id`) expect no response frame
    if id.is_none() && method.starts_with("notifications/") {
        return None;
    }

    let resp_id = id.unwrap_or(Value::Null);
    match method {
        "initialize" => Some(json!({
            "jsonrpc": "2.0",
            "id": resp_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {
                    "tools": { "listChanged": false }
                },
                "serverInfo": {
                    "name": "memory",
                    "version": VERSION
                }
            }
        })),
        "ping" => Some(json!({ "jsonrpc": "2.0", "id": resp_id, "result": {} })),
        "tools/list" => Some(json!({
            "jsonrpc": "2.0",
            "id": resp_id,
            "result": mcp_tools_list()
        })),
        "tools/call" => {
            let name = params
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string();
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match dispatch_tool(name, args).await {
                Ok(data) => {
                    let compact = serde_json::to_string(&data).unwrap_or_else(|_| "{}".into());
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": resp_id,
                        "result": {
                            "content": [{ "type": "text", "text": compact }],
                            "isError": false
                        }
                    }))
                }
                Err(err_payload) => {
                    let compact = serde_json::to_string(&err_payload)
                        .unwrap_or_else(|_| r#"{"isError":true}"#.into());
                    Some(json!({
                        "jsonrpc": "2.0",
                        "id": resp_id,
                        "result": {
                            "content": [{ "type": "text", "text": compact }],
                            "isError": true
                        }
                    }))
                }
            }
        }
        _ => Some(json!({
            "jsonrpc": "2.0",
            "id": resp_id,
            "error": {
                "code": -32601,
                "message": format!("Method not found: {method}")
            }
        })),
    }
}

/// Thin `<3ms` MCP `stdio` server forwarding tool calls over local IPC to the single warm daemon.
pub async fn run_mcp_stdio(
    data_dir: &Path,
    agent_label: &str,
    semantic: bool,
    model: Option<&str>,
    http_port: Option<u16>,
) -> crate::core::Result<()> {
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Ok(Some(line)) = lines.next_line().await {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({
                    "jsonrpc": "2.0",
                    "id": Value::Null,
                    "error": { "code": -32700, "message": format!("Parse error: {e}") }
                });
                let mut out = serde_json::to_string(&err).unwrap_or_default();
                out.push('\n');
                stdout.write_all(out.as_bytes()).await?;
                stdout.flush().await?;
                continue;
            }
        };

        let dir = data_dir.to_path_buf();
        let agent = agent_label.to_string();
        let model_owned = model.map(ToString::to_string);

        let reply = handle_jsonrpc(parsed, move |tool_name, args| async move {
            let caller_cwd = std::env::current_dir()
                .ok()
                .map(|p| p.to_string_lossy().to_string());
            let ipc_req = IpcRequest {
                build_id: crate::core::BUILD_ID.to_string(),
                agent,
                method: tool_name,
                params: args,
                cwd: caller_cwd,
            };
            match send_or_spawn(&dir, ipc_req, semantic, model_owned.as_deref(), http_port).await {
                Ok(resp) if resp.ok => Ok(resp.data.unwrap_or_else(|| json!({}))),
                Ok(resp) => Err(resp.error.unwrap_or_else(|| json!({"isError":true}))),
                Err(e) => Err(e.to_wire_json()),
            }
        })
        .await;

        if let Some(resp) = reply {
            let mut out = serde_json::to_string(&resp).unwrap_or_default();
            out.push('\n');
            stdout.write_all(out.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}
