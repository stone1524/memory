//! `memory` — Zero-prose, cross-platform Rust memory kernel for AI agents.

use clap::{Parser, Subcommand};
use memory::backup::{
    create_encrypted_backup, export_memory, import_obsidian_vault, restore_encrypted_backup,
};
use memory::core::{
    BUILD_ID, BootReq, ClaimKind, CommitOp, CommitReq, OpsAction, OpsReq, RecallReq,
};
use memory::engine::MemoryEngine;
use memory::ipc::{DEFAULT_IDLE_SLEEP_SECS, IpcRequest, run_daemon, send_or_spawn};
use memory::northbound::connector::connect_clients;
use memory::northbound::mcp::run_mcp_stdio;
use memory::search::build_embedder;
use memory::southbound::{LlmConfig, run_distill_batch};
use memory::store::Store;
use memory::upgrade::run_self_upgrade;
use std::path::{Path, PathBuf};

#[derive(Parser, Debug)]
#[command(
    name = "memory",
    version,
    about = "Zero-prose, ultra-fast Rust memory kernel for AI agents (MCP stdio/HTTP + OpenAPI + CLI)"
)]
struct Cli {
    /// Directory storing brain.db, cold/archive-YYYY.db, models/, and snapshots/
    #[arg(long, global = true, env = "MEMORY_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Agent label recorded in SHA-256 audit chain
    #[arg(long, global = true, env = "MEMORY_AGENT", default_value = "cli")]
    agent: String,

    /// Disable local ONNX semantic embeddings (pure FTS5 BM25 mode)
    #[arg(
        long,
        global = true,
        env = "MEMORY_NO_SEMANTIC",
        default_value_t = false
    )]
    no_semantic: bool,

    /// Local ONNX embedding model name (default: multilingual-e5-small)
    #[arg(long, global = true, env = "MEMORY_MODEL")]
    model: Option<String>,

    /// Loopback HTTP port for MCP Streamable HTTP (/mcp) & REST/OpenAPI (/v1/*)
    #[arg(long, global = true, env = "MEMORY_HTTP_PORT", default_value_t = 47321)]
    http_port: u16,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start thin <3ms MCP stdio server forwarding to the single warm local daemon
    Stdio,

    /// Run the single-instance warm daemon (local IPC + loopback MCP Streamable HTTP & REST/OpenAPI)
    Daemon {
        /// Auto-sleep after idle seconds (default 1800s = 30m; 0 disables)
        #[arg(long, default_value_t = DEFAULT_IDLE_SLEEP_SECS)]
        idle_secs: u64,
        /// Disable loopback HTTP server
        #[arg(long, default_value_t = false)]
        no_http: bool,
    },

    /// L0 boot snapshot (supports --etag for 19-byte 0-SQL skip)
    Boot {
        #[arg(long)]
        etag: Option<String>,
        #[arg(long)]
        scope: Option<String>,
    },

    /// Hybrid FTS5 + INT8 ONNX recall packed to token budget
    Recall {
        /// Free-text query (omit for structured filter-only query)
        query: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long, default_value_t = 800)]
        budget: u32,
        #[arg(long, default_value_t = false)]
        hist: bool,
    },

    /// Quick atomic claim add or raw JSON CommitReq via --json
    Commit {
        /// Claim text (when using quick CLI mode)
        claim: Option<String>,
        #[arg(long, default_value = "fact")]
        kind: String,
        #[arg(long, default_value = "global")]
        scope: String,
        #[arg(long)]
        tags: Vec<String>,
        #[arg(long)]
        sup: Vec<String>,
        /// Raw CommitReq JSON string (e.g. '{"ops":[...]}')
        #[arg(long)]
        json: Option<String>,
    },

    /// Engine ops: status | queue | batches | verify-audit | nightly
    Ops { action: String },

    /// Register memory MCP/SKILL/OpenAPI across AI clients (antigravity|zcode|codex|claude|cursor|windsurf|http|all)
    Connect {
        #[arg(long, default_value = "all")]
        target: Vec<String>,
        #[arg(long, default_value_t = false)]
        refresh_installed: bool,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Run off-hot-path async LLM distillation on queued L2 episodes
    Distill {
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },

    /// Create zstd + ChaCha20-Poly1305 encrypted snapshot (.sbk) with GFS rotation
    Backup {
        #[arg(long, env = "MEMORY_BACKUP_KEY")]
        key: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Decrypt, AEAD-verify, and restore a `.sbk` snapshot
    RestoreSnapshot {
        snapshot: PathBuf,
        #[arg(long, env = "MEMORY_BACKUP_KEY")]
        key: String,
    },

    /// On-demand human export (`md` or `jsonl`)
    Export {
        #[arg(long, default_value = "md")]
        format: String,
        #[arg(long)]
        out: PathBuf,
    },

    /// Cleanly migrate active notes from a legacy Obsidian vault (hard-skips 95_Private & 98_Archive)
    ImportVault { vault: PathBuf },

    /// Check or apply signed GitHub Release self-upgrade (Windows-safe hot replace)
    Upgrade {
        #[arg(long, default_value_t = false)]
        check: bool,
    },
}

fn default_data_dir() -> PathBuf {
    if let Some(dirs) = directories::ProjectDirs::from("io", "stone1524", "memory") {
        dirs.data_local_dir().to_path_buf()
    } else {
        PathBuf::from(".memory")
    }
}

fn open_engine(
    data_dir: &Path,
    semantic: bool,
    model: Option<&str>,
) -> memory::core::Result<MemoryEngine> {
    let store = Store::open(data_dir)?;
    let embedder = build_embedder(semantic, model, data_dir.join("models"));
    MemoryEngine::open(store, embedder)
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let data_dir = cli.data_dir.clone().unwrap_or_else(default_data_dir);
    let semantic = !cli.no_semantic;

    let res = run(cli, data_dir, semantic).await;
    if let Err(err) = res {
        eprintln!("{}", err.to_wire_json());
        std::process::exit(1);
    }
}

async fn run(cli: Cli, data_dir: PathBuf, semantic: bool) -> memory::core::Result<()> {
    match cli.command {
        Commands::Stdio => {
            run_mcp_stdio(
                &data_dir,
                &cli.agent,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await
        }
        Commands::Daemon { idle_secs, no_http } => {
            let engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let port = if no_http { None } else { Some(cli.http_port) };
            run_daemon(data_dir, engine, idle_secs, port).await
        }
        Commands::Boot { etag, scope } => {
            let params = serde_json::to_value(BootReq { etag, scope }).unwrap_or_default();
            ipc_print(
                &data_dir,
                &cli.agent,
                "mem_boot",
                params,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await
        }
        Commands::Recall {
            query,
            scope,
            budget,
            hist,
        } => {
            let params = serde_json::to_value(RecallReq {
                q: query,
                scope,
                budget: Some(budget),
                hist: Some(hist),
                ..Default::default()
            })
            .unwrap_or_default();
            ipc_print(
                &data_dir,
                &cli.agent,
                "mem_recall",
                params,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await
        }
        Commands::Commit {
            claim,
            kind,
            scope,
            tags,
            sup,
            json,
        } => {
            let req: CommitReq = if let Some(raw_json) = json {
                serde_json::from_str(&raw_json)
                    .map_err(|e| memory::core::MemoryError::InvalidArgs(e.to_string()))?
            } else {
                let text = claim.ok_or_else(|| {
                    memory::core::MemoryError::InvalidArgs("provide claim text or --json".into())
                })?;
                let k = match kind.to_lowercase().as_str() {
                    "rule" => ClaimKind::Rule,
                    "decision" => ClaimKind::Decision,
                    "pitfall" => ClaimKind::Pitfall,
                    "workflow" => ClaimKind::Workflow,
                    _ => ClaimKind::Fact,
                };
                CommitReq {
                    ops: vec![CommitOp::Add {
                        k,
                        s: scope,
                        c: text,
                        tags,
                        sup,
                        dep: Vec::new(),
                        rel: Vec::new(),
                        ttl_s: None,
                        conf: None,
                    }],
                }
            };
            let params = serde_json::to_value(req).unwrap_or_default();
            ipc_print(
                &data_dir,
                &cli.agent,
                "mem_commit",
                params,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await
        }
        Commands::Ops { action } => {
            let act = match action.to_lowercase().as_str() {
                "status" => OpsAction::Status,
                "queue" => OpsAction::Queue,
                "batches" => OpsAction::Batches,
                "verify-audit" | "verify_audit" => OpsAction::VerifyAudit,
                "nightly" => OpsAction::Nightly,
                other => {
                    return Err(memory::core::MemoryError::InvalidArgs(format!(
                        "unknown ops action: {other}"
                    )));
                }
            };
            let params = serde_json::to_value(OpsReq { act }).unwrap_or_default();
            ipc_print(
                &data_dir,
                &cli.agent,
                "mem_ops",
                params,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await
        }
        Commands::Connect {
            target,
            refresh_installed,
            dry_run,
        } => {
            let exe = std::env::current_exe()?;
            let res = connect_clients(
                &target,
                &exe,
                &data_dir,
                cli.http_port,
                refresh_installed,
                dry_run,
            )?;
            let out: Vec<serde_json::Value> = res
                .into_iter()
                .map(
                    |r| serde_json::json!({"target": r.target, "path": r.path, "status": r.status}),
                )
                .collect();
            println!("{}", serde_json::to_string_pretty(&out).unwrap_or_default());
            Ok(())
        }
        Commands::Distill { limit } => {
            let cfg = LlmConfig::from_env()?;
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let out = run_distill_batch(&mut engine, &cfg, limit).await?;
            println!("{}", serde_json::to_string(&out).unwrap_or_default());
            Ok(())
        }
        Commands::Backup { key, out } => {
            let store = Store::open(&data_dir)?;
            let rep = create_encrypted_backup(&store, &key, out.as_deref())?;
            println!("{}", serde_json::to_string(&rep).unwrap_or_default());
            Ok(())
        }
        Commands::RestoreSnapshot { snapshot, key } => {
            let rep = restore_encrypted_backup(&snapshot, &key, &data_dir)?;
            println!("{}", serde_json::to_string(&rep).unwrap_or_default());
            Ok(())
        }
        Commands::Export { format, out } => {
            let store = Store::open(&data_dir)?;
            let rep = export_memory(&store, &format, &out)?;
            println!("{}", serde_json::to_string(&rep).unwrap_or_default());
            Ok(())
        }
        Commands::ImportVault { vault } => {
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let rep = import_obsidian_vault(&mut engine, &vault)?;
            println!("{}", serde_json::to_string(&rep).unwrap_or_default());
            Ok(())
        }
        Commands::Upgrade { check } => {
            let rep = run_self_upgrade(&data_dir, cli.http_port, check).await?;
            println!("{}", serde_json::to_string_pretty(&rep).unwrap_or_default());
            Ok(())
        }
    }
}

async fn ipc_print(
    data_dir: &Path,
    agent: &str,
    method: &str,
    params: serde_json::Value,
    semantic: bool,
    model: Option<&str>,
    http_port: Option<u16>,
) -> memory::core::Result<()> {
    let req = IpcRequest {
        build_id: BUILD_ID.to_string(),
        agent: agent.to_string(),
        method: method.to_string(),
        params,
    };
    let resp = send_or_spawn(data_dir, req, semantic, model, http_port).await?;
    if resp.ok {
        println!(
            "{}",
            serde_json::to_string(&resp.data.unwrap_or_default()).unwrap_or_default()
        );
        Ok(())
    } else {
        eprintln!(
            "{}",
            serde_json::to_string(&resp.error.unwrap_or_default()).unwrap_or_default()
        );
        std::process::exit(1);
    }
}
