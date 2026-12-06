//! `memory` — Zero-prose, cross-platform Rust memory kernel for AI agents (MCP + CLI first-class).

use clap::{Parser, Subcommand};
use memory::backup::{
    create_encrypted_backup, export_memory, import_obsidian_vault, import_private_dir,
    restore_encrypted_backup,
};
use memory::config::{config_path, load_config, redacted_config_json, save_config, set_config_key};
use memory::core::{
    BUILD_ID, BootReq, ClaimKind, CommitOp, CommitReq, MemoryError, OpsAction, OpsReq, RecallReq,
    Result, VERSION,
};
use memory::engine::MemoryEngine;
use memory::eval::{load_eval_cases, run_builtin_eval, run_eval};
use memory::ipc::{
    DEFAULT_IDLE_SLEEP_SECS, IpcRequest, normalize_data_dir_key, run_daemon, send_or_spawn,
    spawn_daemon_detached, try_drain, try_ping, try_reload,
};
use memory::northbound::connector::{
    ConnectMode, HooksMode, connect_clients_full, inspect_client_drift, inspect_installed_hooks,
    is_binary_in_path, load_connect_state,
};
use memory::northbound::hooks::handle_hook_event;
use memory::northbound::http::load_or_create_http_token;
use memory::northbound::mcp::run_mcp_stdio;
use memory::rules_sync::run_sync_rules;
use memory::scope::{detect_git_scope, load_active_data_dir_pointer, resolve_workspace_scope};
use memory::search::{build_embedder, simd_backend_name};
use memory::southbound::{
    LlmConfig, run_adjudicate_conflicts, run_compact_claims, run_distill_batch,
};
use memory::store::Store;
use memory::sync::{sync_pull, sync_push, sync_status};
use memory::upgrade::run_self_upgrade;
use serde_json::{Value, json};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::str::FromStr;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum OutputFormat {
    /// Compact 1-line JSON (AI-first default)
    Json,
    /// Tab-separated flat rows (minimum tokens for shell pipes)
    Tsv,
    /// Indented JSON for human debugging
    Pretty,
}

fn parse_output_format(raw: Option<&str>) -> Result<OutputFormat> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => Ok(OutputFormat::Json),
        Some(s) if s.eq_ignore_ascii_case("json") => Ok(OutputFormat::Json),
        Some(s) if s.eq_ignore_ascii_case("tsv") => Ok(OutputFormat::Tsv),
        Some(s) if s.eq_ignore_ascii_case("pretty") => Ok(OutputFormat::Pretty),
        Some(other) => Err(MemoryError::InvalidArgs(format!(
            "invalid output format '{other}': expected json | tsv | pretty"
        ))),
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "memory",
    version,
    about = "Zero-prose, ultra-fast Rust memory kernel for AI agents (MCP stdio/HTTP + OpenAPI + First-Class CLI)"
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

    /// Local ONNX embedding model name (default: bge-small-zh-v1.5)
    #[arg(long, global = true, env = "MEMORY_MODEL")]
    model: Option<String>,

    /// Loopback HTTP port for MCP Streamable HTTP (/mcp) & REST/OpenAPI (/v1/*)
    #[arg(long, global = true, env = "MEMORY_HTTP_PORT", default_value_t = 47321)]
    http_port: u16,

    /// Output format (`json` compact 1-line default, `tsv`, `pretty`; or `md`/`dir`/`jsonl` for `memory export`)
    #[arg(long, global = true)]
    format: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum DaemonAction {
    /// Start detached background warm daemon if not already running
    Start,
    /// Gracefully stop running warm daemon
    Stop,
    /// Check warm daemon status without spawning one
    Status,
    /// Gracefully drain and restart warm daemon
    Restart,
}

#[derive(Subcommand, Debug)]
enum L0Action {
    /// Read all L0 working memory slots (or one specific slot)
    Get { slot: Option<String> },
    /// Set an L0 working memory slot (`persona`, `rules`, `focus`)
    Set {
        slot: String,
        text: Option<String>,
        #[arg(long, default_value_t = false)]
        stdin: bool,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        ver: Option<String>,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigAction {
    /// Display `<data_dir>/config.toml` (API key masked)
    Show,
    /// Set a dotted key (e.g. `llm.provider`, `llm.base_url`, `llm.api_key`, `llm.model`, `daemon.auto_distill`, `sync.dir`)
    Set { key: String, value: String },
    /// Create `<data_dir>/config.toml` with defaults if missing (or from current env vars)
    Init {
        /// Seed `[llm]` values from currently exported `MEMORY_LLM_*` environment variables
        #[arg(long, default_value_t = false)]
        from_env: bool,
    },
}

#[derive(Subcommand, Debug)]
enum SyncAction {
    /// Encrypt and append local delta frame (`.sbo`) to the shared sync directory
    Push {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long, env = "MEMORY_SYNC_KEY")]
        key: String,
    },
    /// Decrypt, verify, and conflict-free merge remote device `.sbo` frames
    Pull {
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long, env = "MEMORY_SYNC_KEY")]
        key: String,
    },
    /// Inspect local push watermark and remote pending delta frames
    Status {
        #[arg(long)]
        dir: Option<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start thin <3ms MCP stdio server forwarding to the single warm local daemon
    Stdio,

    /// Run foreground daemon (default) or manage background warm daemon (`start|stop|status|restart`)
    Daemon {
        #[command(subcommand)]
        action: Option<DaemonAction>,
        /// Auto-sleep after idle seconds (default 1800s = 30m; 0 disables)
        #[arg(long, default_value_t = DEFAULT_IDLE_SLEEP_SECS)]
        idle_secs: u64,
        /// Disable loopback HTTP server
        #[arg(long, default_value_t = false)]
        no_http: bool,
    },

    /// L0 boot snapshot (supports --etag for 32-byte 0-SQL skip)
    Boot {
        #[arg(long)]
        etag: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        /// Disable automatic Git repository scope detection from cwd
        #[arg(long, default_value_t = false)]
        no_auto_scope: bool,
    },

    /// Hybrid FTS5 + local ONNX recall packed to token budget (Dual-Tier proj+global fusion by default)
    Recall {
        /// Free-text query (omit for structured filter-only query)
        query: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        /// Filter by cognitive kind (repeatable or comma-separated)
        #[arg(long, value_delimiter = ',')]
        kind: Vec<String>,
        /// Filter requiring all listed tags (repeatable or comma-separated)
        #[arg(long, value_delimiter = ',')]
        tag: Vec<String>,
        /// Active file path(s) to boost matching `path:<glob>` claims
        #[arg(long, value_delimiter = ',')]
        file_ctx: Vec<String>,
        #[arg(long, default_value_t = 800)]
        budget: u32,
        /// Graph expansion hops (`0` or `1`, default `1`)
        #[arg(long)]
        hop: Option<u8>,
        #[arg(long, default_value_t = false)]
        hist: bool,
        /// Strict scope isolation (disable automatic `global` fallback alongside `proj:*`)
        #[arg(long, default_value_t = false)]
        strict_scope: bool,
        /// Disable automatic Git repository scope detection from cwd
        #[arg(long, default_value_t = false)]
        no_auto_scope: bool,
        /// Include per-hit retrieval score diagnostics (FTS/Cosine/Scope/Path/ACT-R breakdown)
        #[arg(long, default_value_t = false)]
        explain: bool,
    },

    /// Direct lookup of one or more claims by compact ID (`c_xxxxxxxx`)
    Get {
        #[arg(required = true)]
        ids: Vec<String>,
        #[arg(long, default_value_t = false)]
        hist: bool,
    },

    /// Quick atomic claim add (supports --stdin / --file) or raw JSON CommitReq via --json
    Commit {
        /// Claim text (pass `-` or `--stdin` to read from stdin)
        claim: Option<String>,
        #[arg(long, default_value_t = false)]
        stdin: bool,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long, default_value = "fact")]
        kind: String,
        /// Explicit scope (defaults to auto-detected `proj:<repo>` in Git repos, else `global`)
        #[arg(long)]
        scope: Option<String>,
        /// Disable automatic Git repository scope detection (defaults to `global`)
        #[arg(long, default_value_t = false)]
        no_auto_scope: bool,
        #[arg(long, value_delimiter = ',')]
        tags: Vec<String>,
        #[arg(long, value_delimiter = ',')]
        sup: Vec<String>,
        /// Optional TTL in seconds
        #[arg(long)]
        ttl: Option<i64>,
        /// Raw CommitReq JSON string (e.g. '{"ops":[...]}')
        #[arg(long)]
        json: Option<String>,
    },

    /// Update an existing claim under optimistic version lock (`--ver <8-hex>` or explicit `--force`)
    Set {
        id: String,
        claim: Option<String>,
        #[arg(long, default_value_t = false)]
        stdin: bool,
        #[arg(long)]
        file: Option<PathBuf>,
        #[arg(long)]
        ver: Option<String>,
        /// Fetch current version automatically before writing (for human/script convenience; audited)
        #[arg(long, default_value_t = false)]
        force: bool,
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long, value_delimiter = ',')]
        tags: Option<Vec<String>>,
    },

    /// Reversible soft-invalidation (single `<id> --ver <v>`, batch `<id:ver>...`, or `--force`)
    Inval {
        #[arg(required = true)]
        targets: Vec<String>,
        #[arg(long)]
        ver: Option<String>,
        /// Fetch current version(s) automatically before invalidating (audited)
        #[arg(long, default_value_t = false)]
        force: bool,
        #[arg(long)]
        reason: Option<String>,
    },

    /// Restore previously invalidated or cold-archived claim ID(s) or an archive batch
    Restore {
        ids: Vec<String>,
        #[arg(long)]
        batch: Option<String>,
    },

    /// Read or write L0 core working memory slots (`persona`, `rules`, `focus`)
    L0 {
        #[command(subcommand)]
        action: L0Action,
    },

    /// Queue raw episode context into L2 for off-hot-path async LLM distillation
    Episode {
        text: Option<String>,
        #[arg(long, default_value_t = false)]
        stdin: bool,
        #[arg(long)]
        file: Option<PathBuf>,
        /// Optional scope hint (defaults to auto-detected `proj:<repo>` in Git repos)
        #[arg(long)]
        scope: Option<String>,
        /// Optional idempotency source reference
        #[arg(long)]
        source: Option<String>,
        #[arg(long, default_value_t = false)]
        no_auto_scope: bool,
    },

    /// Native fail-open client lifecycle hook entrypoint (`antigravity|claude|cursor`, `session-start|pre-compact|stop`)
    Hook { client: String, event: String },

    /// Engine ops: status | queue | batches | verify-audit | nightly | reindex | reindex-all | conflicts
    Ops { action: String },

    /// One-command diagnostics: binary, PATH, IPC/HTTP daemon, vector coverage, audit chain, hooks, conflicts
    Doctor,

    /// Register memory across AI clients (`--mode auto|mcp|cli|hybrid`, `--hooks auto|on|off`)
    Connect {
        #[arg(long, default_value = "all", value_delimiter = ',')]
        target: Vec<String>,
        /// Integration mode: `auto` (per-client optimal), `mcp` (default), `cli` (0 MCP schema tokens), or `hybrid`
        #[arg(long, default_value = "mcp")]
        mode: String,
        /// Lifecycle hooks provisioning: `auto` (default), `on`, or `off`
        #[arg(long, default_value = "auto")]
        hooks: String,
        /// Also unregister legacy `obsidian-second-brain` MCP entries cleanly
        #[arg(long, default_value_t = false)]
        retire_secondbrain: bool,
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

    /// Compress verbose legacy claims (`token_est >= min_tokens`) into `<40`-token zero-prose atomic claims
    Compact {
        #[arg(long, default_value_t = 120)]
        min_tokens: u32,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Batch-adjudicate active conflict pairs via Stage-2 Conflict Adjudicator LLM (preserves human Rules)
    Adjudicate {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Manage persistent `<data_dir>/config.toml` (bridges GUI IDE env isolation for daemon auto-distill)
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },

    /// Run golden retrieval evaluation & latency regression gate (`Recall@1/3/5`, `MRR`, `p50/p95`)
    Eval {
        /// Path to JSON/JSONL evaluation dataset (omit to run built-in synthetic benchmark)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Run self-contained synthetic multilingual/code evaluation suite
        #[arg(long, default_value_t = false)]
        builtin: bool,
        /// Fail with non-zero exit code if Recall@5 is below this threshold (e.g. `0.90`)
        #[arg(long)]
        min_recall5: Option<f64>,
    },

    /// Project top global + repo `rule`/`pitfall` claims into `AGENTS.md`, `CLAUDE.md`, or `.cursor/rules/`
    SyncRules {
        /// Target(s): `all` (default), `agents`, `claude`, `cursor`
        #[arg(long, value_delimiter = ',')]
        target: Vec<String>,
        /// Target repository directory (defaults to current directory)
        #[arg(long)]
        dir: Option<PathBuf>,
        /// Override auto-detected Git scope
        #[arg(long)]
        scope: Option<String>,
        #[arg(long, default_value_t = 600)]
        budget: u32,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },

    /// Serverless multi-device E2EE append-only delta sync (`.sbo` frames over OneDrive/iCloud/Git)
    Sync {
        #[command(subcommand)]
        action: SyncAction,
    },

    /// Open (or print URL for) the embedded zero-dependency local Web Console (`GET /ui`)
    Ui {
        /// Print authenticated URL without launching the system browser
        #[arg(long, default_value_t = false)]
        no_open: bool,
    },

    /// Create zstd + ChaCha20-Poly1305 encrypted snapshot (.sbk) with GFS rotation
    Backup {
        #[arg(long, env = "MEMORY_BACKUP_KEY")]
        key: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Decrypt, AEAD-verify, and restore a `.sbk` snapshot (auto-drains running daemon first)
    RestoreSnapshot {
        snapshot: PathBuf,
        #[arg(long, env = "MEMORY_BACKUP_KEY")]
        key: String,
    },

    /// On-demand human export (`md`, `dir`, or `jsonl`)
    Export {
        /// Explicit export kind (`md`, `dir`, or `jsonl`); `--format md|dir|jsonl` is also supported
        #[arg(long = "fmt")]
        fmt: Option<String>,
        #[arg(long)]
        out: PathBuf,
    },

    /// Cleanly migrate active notes from a legacy Obsidian vault (hard-skips 95_Private & 98_Archive)
    ImportVault { vault: PathBuf },

    /// Import private Markdown notes offline into a sealed `private:*` scope (never exported/synced/sent to LLM)
    ImportPrivate {
        dir: PathBuf,
        #[arg(long, default_value = "private:vault")]
        scope: String,
    },

    /// Check or apply signed GitHub Release self-upgrade (fail-closed SHA-256 + Windows-safe replace)
    Upgrade {
        #[arg(long, default_value_t = false)]
        check: bool,
    },
}

fn default_data_dir() -> PathBuf {
    if let Some(pointed) = load_active_data_dir_pointer() {
        return pointed;
    }
    if let Some(dirs) = directories::ProjectDirs::from("io", "stone1524", "memory") {
        dirs.data_local_dir().to_path_buf()
    } else {
        PathBuf::from(".memory")
    }
}

fn open_engine(data_dir: &Path, semantic: bool, model: Option<&str>) -> Result<MemoryEngine> {
    let store = Store::open(data_dir)?;
    let cfg_model = load_config(data_dir).daemon.model;
    let effective_model = model.map(str::trim).filter(|s| !s.is_empty()).or_else(|| {
        let m = cfg_model.trim();
        if m.is_empty() { None } else { Some(m) }
    });
    let embedder = build_embedder(semantic, effective_model, data_dir.join("models"));
    MemoryEngine::open(store, embedder)
}

fn parse_kind(s: &str) -> Result<ClaimKind> {
    match s.trim().to_lowercase().as_str() {
        "rule" => Ok(ClaimKind::Rule),
        "decision" => Ok(ClaimKind::Decision),
        "pitfall" => Ok(ClaimKind::Pitfall),
        "workflow" => Ok(ClaimKind::Workflow),
        "fact" => Ok(ClaimKind::Fact),
        "doc" => Ok(ClaimKind::Doc),
        other => Err(MemoryError::InvalidArgs(format!(
            "invalid kind '{other}': expected rule | decision | pitfall | workflow | fact | doc"
        ))),
    }
}

fn decode_text_bytes(raw: &[u8]) -> Result<String> {
    let stripped = raw.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(raw);
    if let Ok(s) = std::str::from_utf8(stripped) {
        return Ok(s.to_string());
    }
    #[cfg(windows)]
    {
        win_acp_to_utf8(stripped)
    }
    #[cfg(not(windows))]
    {
        Err(MemoryError::InvalidArgs(
            "input is not valid UTF-8 text".into(),
        ))
    }
}

#[cfg(windows)]
fn win_acp_to_utf8(bytes: &[u8]) -> Result<String> {
    if bytes.is_empty() {
        return Ok(String::new());
    }
    const CP_ACP: u32 = 0;
    const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
    unsafe extern "system" {
        fn MultiByteToWideChar(
            code_page: u32,
            dw_flags: u32,
            lp_multi_byte_str: *const u8,
            cb_multi_byte: i32,
            lp_wide_char_str: *mut u16,
            cch_wide_char: i32,
        ) -> i32;
    }
    let len = i32::try_from(bytes.len())
        .map_err(|_| MemoryError::InvalidArgs("input too large".into()))?;
    let needed = unsafe {
        MultiByteToWideChar(
            CP_ACP,
            MB_ERR_INVALID_CHARS,
            bytes.as_ptr(),
            len,
            std::ptr::null_mut(),
            0,
        )
    };
    if needed <= 0 {
        return Err(MemoryError::InvalidArgs(
            "input is neither valid UTF-8 nor valid system ANSI/GBK text".into(),
        ));
    }
    let mut wide = vec![0u16; needed as usize];
    let written = unsafe {
        MultiByteToWideChar(
            CP_ACP,
            MB_ERR_INVALID_CHARS,
            bytes.as_ptr(),
            len,
            wide.as_mut_ptr(),
            needed,
        )
    };
    if written <= 0 {
        return Err(MemoryError::InvalidArgs(
            "failed to decode ANSI/GBK stdin bytes".into(),
        ));
    }
    Ok(String::from_utf16_lossy(&wide[..written as usize]))
}

fn read_text_input(
    inline: Option<String>,
    stdin_flag: bool,
    file: Option<PathBuf>,
) -> Result<Option<String>> {
    if let Some(path) = file {
        let raw = std::fs::read(&path)?;
        return Ok(Some(decode_text_bytes(&raw)?.trim_end().to_string()));
    }
    let use_stdin = stdin_flag || inline.as_deref() == Some("-");
    if use_stdin {
        let mut buf = Vec::new();
        std::io::stdin().read_to_end(&mut buf)?;
        return Ok(Some(decode_text_bytes(&buf)?.trim_end().to_string()));
    }
    Ok(inline)
}

fn sanitize_tsv(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

fn print_output(val: &Value, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!("{}", serde_json::to_string(val).unwrap_or_default());
        }
        OutputFormat::Pretty => {
            println!("{}", serde_json::to_string_pretty(val).unwrap_or_default());
        }
        OutputFormat::Tsv => {
            if let Some(hits) = val.get("h").and_then(|v| v.as_array()) {
                for h in hits {
                    println!(
                        "{}\t{}\t{}\t{}\t{}",
                        h["i"].as_str().unwrap_or(""),
                        h["v"].as_str().unwrap_or(""),
                        h["k"].as_str().unwrap_or(""),
                        h["s"].as_str().unwrap_or(""),
                        sanitize_tsv(h["c"].as_str().unwrap_or(""))
                    );
                }
            } else if let Some(l0) = val.get("l0").and_then(|v| v.as_object()) {
                for (slot, content) in l0 {
                    println!("{slot}\t{}", sanitize_tsv(content.as_str().unwrap_or("")));
                }
            } else if let Some(res) = val.get("res").and_then(|v| v.as_array()) {
                for r in res {
                    println!(
                        "{}\t{}\t{}\t{}",
                        r["op"].as_str().unwrap_or(""),
                        r["i"].as_str().unwrap_or(""),
                        r["v"].as_str().unwrap_or(""),
                        r["dedup"].as_bool().unwrap_or(false)
                    );
                }
            } else if let Some(arr) = val.as_array() {
                for item in arr {
                    if item.get("target").is_some() {
                        println!(
                            "{}\t{}\t{}",
                            item["target"].as_str().unwrap_or(""),
                            item["status"].as_str().unwrap_or(""),
                            item["path"].as_str().unwrap_or("")
                        );
                    } else {
                        println!("{}", serde_json::to_string(item).unwrap_or_default());
                    }
                }
            } else {
                println!("{}", serde_json::to_string(val).unwrap_or_default());
            }
        }
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    // Windows MSVC debug builds default to a 1 MB main-thread stack; run on an 8 MB stack
    // matching Linux/macOS so large async CLI state machines never overflow in debug tests.
    let handle = std::thread::Builder::new()
        .name("memory-main".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(|| {
            let cli = Cli::parse();
            let data_dir = cli.data_dir.clone().unwrap_or_else(default_data_dir);
            let semantic = !cli.no_semantic;

            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_stack_size(4 * 1024 * 1024)
                .build()
                .expect("failed to build Tokio runtime");

            let res = rt.block_on(Box::pin(run(cli, data_dir, semantic)));
            if let Err(err) = res {
                eprintln!("{}", err.to_wire_json());
                std::process::exit(1);
            }
        })
        .expect("failed to spawn memory main thread");

    if let Err(payload) = handle.join() {
        std::panic::resume_unwind(payload);
    }
}

struct IpcCtx<'a> {
    data_dir: &'a Path,
    agent: &'a str,
    semantic: bool,
    model: Option<&'a str>,
    http_port: Option<u16>,
    format: OutputFormat,
}

async fn ipc_call_with_cwd(
    ctx: &IpcCtx<'_>,
    method: &str,
    params: Value,
    send_cwd: bool,
) -> Result<Value> {
    let cwd = if send_cwd {
        std::env::current_dir()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
    } else {
        None
    };
    let req = IpcRequest {
        build_id: BUILD_ID.to_string(),
        agent: ctx.agent.to_string(),
        method: method.to_string(),
        params,
        cwd,
    };
    let resp = send_or_spawn(ctx.data_dir, req, ctx.semantic, ctx.model, ctx.http_port).await?;
    if resp.ok {
        Ok(resp.data.unwrap_or_default())
    } else {
        eprintln!(
            "{}",
            serde_json::to_string(&resp.error.unwrap_or_default()).unwrap_or_default()
        );
        std::process::exit(1);
    }
}

async fn ipc_call(ctx: &IpcCtx<'_>, method: &str, params: Value) -> Result<Value> {
    ipc_call_with_cwd(ctx, method, params, true).await
}

async fn ipc_print_with_cwd(
    ctx: &IpcCtx<'_>,
    method: &str,
    params: Value,
    send_cwd: bool,
) -> Result<()> {
    let data = ipc_call_with_cwd(ctx, method, params, send_cwd).await?;
    print_output(&data, ctx.format);
    Ok(())
}

async fn ipc_print(ctx: &IpcCtx<'_>, method: &str, params: Value) -> Result<()> {
    ipc_print_with_cwd(ctx, method, params, true).await
}

async fn fetch_versions_for_ids(
    ctx: &IpcCtx<'_>,
    ids: &[String],
) -> Result<std::collections::HashMap<String, String>> {
    let params = serde_json::to_value(RecallReq {
        ids: Some(ids.to_vec()),
        budget: Some(16_000),
        hop: Some(0),
        hist: Some(false),
        ..Default::default()
    })
    .unwrap_or_default();
    let data = ipc_call(ctx, "mem_recall", params).await?;
    let mut map = std::collections::HashMap::new();
    if let Some(hits) = data.get("h").and_then(|v| v.as_array()) {
        for h in hits {
            if let (Some(i), Some(v)) = (h["i"].as_str(), h["v"].as_str()) {
                map.insert(i.to_string(), v.to_string());
            }
        }
    }
    Ok(map)
}

async fn run(cli: Cli, data_dir: PathBuf, semantic: bool) -> Result<()> {
    let (out_fmt, export_fmt_override) = match (&cli.command, cli.format.as_deref()) {
        (Commands::Export { .. }, Some(f))
            if f.eq_ignore_ascii_case("md")
                || f.eq_ignore_ascii_case("dir")
                || f.eq_ignore_ascii_case("jsonl") =>
        {
            (OutputFormat::Json, Some(f.to_string()))
        }
        (_, raw) => (parse_output_format(raw)?, None),
    };

    let ctx = IpcCtx {
        data_dir: &data_dir,
        agent: &cli.agent,
        semantic,
        model: cli.model.as_deref(),
        http_port: Some(cli.http_port),
        format: out_fmt,
    };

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
        Commands::Daemon {
            action,
            idle_secs,
            no_http,
        } => {
            let port = if no_http { None } else { Some(cli.http_port) };
            match action {
                None => {
                    let engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
                    run_daemon(data_dir, engine, idle_secs, port).await
                }
                Some(DaemonAction::Status) => {
                    let out = match try_ping(&data_dir).await {
                        Ok(resp) => json!({
                            "running": true,
                            "data_dir": normalize_data_dir_key(&data_dir),
                            "daemon": resp.data.unwrap_or_default()
                        }),
                        Err(_) => json!({
                            "running": false,
                            "data_dir": normalize_data_dir_key(&data_dir)
                        }),
                    };
                    print_output(&out, out_fmt);
                    Ok(())
                }
                Some(DaemonAction::Stop) => {
                    let stopped = try_drain(&data_dir).await;
                    print_output(
                        &json!({"stopped": stopped, "data_dir": normalize_data_dir_key(&data_dir)}),
                        out_fmt,
                    );
                    Ok(())
                }
                Some(DaemonAction::Start) => {
                    if let Ok(resp) = try_ping(&data_dir).await {
                        print_output(
                            &json!({"started": false, "already_running": true, "daemon": resp.data.unwrap_or_default()}),
                            out_fmt,
                        );
                        return Ok(());
                    }
                    spawn_daemon_detached(&data_dir, semantic, cli.model.as_deref(), port)?;
                    for _ in 0..40 {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        if let Ok(resp) = try_ping(&data_dir).await {
                            print_output(
                                &json!({"started": true, "daemon": resp.data.unwrap_or_default()}),
                                out_fmt,
                            );
                            return Ok(());
                        }
                    }
                    Err(MemoryError::Internal(
                        "timed out waiting for daemon to start".into(),
                    ))
                }
                Some(DaemonAction::Restart) => {
                    let drained = try_drain(&data_dir).await;
                    if drained {
                        tokio::time::sleep(std::time::Duration::from_millis(120)).await;
                    }
                    spawn_daemon_detached(&data_dir, semantic, cli.model.as_deref(), port)?;
                    for _ in 0..40 {
                        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                        if let Ok(resp) = try_ping(&data_dir).await {
                            print_output(
                                &json!({"restarted": true, "drained_previous": drained, "daemon": resp.data.unwrap_or_default()}),
                                out_fmt,
                            );
                            return Ok(());
                        }
                    }
                    Err(MemoryError::Internal(
                        "timed out waiting for restarted daemon".into(),
                    ))
                }
            }
        }
        Commands::Boot {
            etag,
            scope,
            no_auto_scope,
        } => {
            let params = serde_json::to_value(BootReq { etag, scope }).unwrap_or_default();
            ipc_print_with_cwd(&ctx, "mem_boot", params, !no_auto_scope).await
        }
        Commands::Recall {
            query,
            scope,
            kind,
            tag,
            file_ctx,
            budget,
            hop,
            hist,
            strict_scope,
            no_auto_scope,
            explain,
        } => {
            let kinds = if kind.is_empty() {
                None
            } else {
                let mut parsed = Vec::with_capacity(kind.len());
                for k in kind {
                    parsed.push(parse_kind(&k)?);
                }
                Some(parsed)
            };
            let tags = if tag.is_empty() { None } else { Some(tag) };
            let files = if file_ctx.is_empty() {
                None
            } else {
                Some(file_ctx)
            };
            let params = serde_json::to_value(RecallReq {
                q: query,
                scope,
                kinds,
                tags,
                ids: None,
                budget: Some(budget),
                hop,
                hist: Some(hist),
                files,
                strict_scope: if strict_scope { Some(true) } else { None },
                prefer_scope: None,
                explain: if explain { Some(true) } else { None },
            })
            .unwrap_or_default();
            ipc_print_with_cwd(&ctx, "mem_recall", params, !no_auto_scope).await
        }
        Commands::Get { ids, hist } => {
            let params = serde_json::to_value(RecallReq {
                ids: Some(ids),
                budget: Some(16_000),
                hop: Some(1),
                hist: Some(hist),
                ..Default::default()
            })
            .unwrap_or_default();
            ipc_print(&ctx, "mem_recall", params).await
        }
        Commands::Commit {
            claim,
            stdin,
            file,
            kind,
            scope,
            no_auto_scope,
            tags,
            sup,
            ttl,
            json: raw_json_opt,
        } => {
            let resolved_scope = match scope {
                Some(s) if !s.trim().is_empty() => s,
                _ if !no_auto_scope => std::env::current_dir()
                    .ok()
                    .and_then(|d| resolve_workspace_scope(&d, &data_dir))
                    .unwrap_or_else(|| "global".into()),
                _ => "global".into(),
            };
            let req: CommitReq = if let Some(raw_json) = raw_json_opt {
                serde_json::from_str(&raw_json)
                    .map_err(|e| MemoryError::InvalidArgs(e.to_string()))?
            } else {
                let text = read_text_input(claim, stdin, file)?.ok_or_else(|| {
                    MemoryError::InvalidArgs(
                        "provide claim text, `--stdin`, `--file <path>`, or `--json`".into(),
                    )
                })?;
                if text.trim().is_empty() {
                    return Err(MemoryError::InvalidArgs(
                        "claim text cannot be empty".into(),
                    ));
                }
                CommitReq {
                    ops: vec![CommitOp::Add {
                        k: parse_kind(&kind)?,
                        s: resolved_scope,
                        c: text,
                        tags,
                        sup,
                        dep: Vec::new(),
                        rel: Vec::new(),
                        ttl_s: ttl,
                        conf: None,
                    }],
                }
            };
            let params = serde_json::to_value(req).unwrap_or_default();
            ipc_print_with_cwd(&ctx, "mem_commit", params, !no_auto_scope).await
        }
        Commands::Set {
            id,
            claim,
            stdin,
            file,
            ver,
            force,
            kind,
            scope,
            tags,
        } => {
            let text = read_text_input(claim, stdin, file)?;
            let parsed_kind = match kind {
                Some(k) => Some(parse_kind(&k)?),
                None => None,
            };
            if text.is_none() && parsed_kind.is_none() && scope.is_none() && tags.is_none() {
                return Err(MemoryError::InvalidArgs(
                    "provide at least one field to update (text / --stdin / --file / --kind / --scope / --tags)".into(),
                ));
            }
            let resolved_ver = if let Some(v) = ver {
                v
            } else if force {
                let map = fetch_versions_for_ids(&ctx, std::slice::from_ref(&id)).await?;
                map.get(&id)
                    .cloned()
                    .ok_or_else(|| MemoryError::NotFound(format!("active claim not found: {id}")))?
            } else {
                return Err(MemoryError::InvalidArgs(
                    "pass `--ver <8-hex>` (or explicit `--force`)".into(),
                ));
            };
            let req = CommitReq {
                ops: vec![CommitOp::Set {
                    i: id,
                    v: resolved_ver,
                    c: text,
                    k: parsed_kind,
                    s: scope,
                    tags,
                    conf: None,
                }],
            };
            let params = serde_json::to_value(req).unwrap_or_default();
            ipc_print(&ctx, "mem_commit", params).await
        }
        Commands::Inval {
            targets,
            ver,
            force,
            reason,
        } => {
            let mut pairs: Vec<(String, String)> = Vec::new();
            if force {
                let ids: Vec<String> = targets
                    .iter()
                    .map(|t| t.split(':').next().unwrap_or(t).to_string())
                    .collect();
                let map = fetch_versions_for_ids(&ctx, &ids).await?;
                for id in ids {
                    let v = map.get(&id).cloned().ok_or_else(|| {
                        MemoryError::NotFound(format!("active claim not found: {id}"))
                    })?;
                    pairs.push((id, v));
                }
            } else if targets.len() == 1 && !targets[0].contains(':') {
                let v = ver.ok_or_else(|| {
                    MemoryError::InvalidArgs(
                        "pass `--ver <8-hex>`, `<id>:<ver>`, or explicit `--force`".into(),
                    )
                })?;
                pairs.push((targets[0].clone(), v));
            } else {
                if ver.is_some() && targets.len() > 1 {
                    return Err(MemoryError::InvalidArgs(
                        "each claim has a unique 8-hex version; for multiple IDs pass `<id>:<ver>` pairs or `--force`".into(),
                    ));
                }
                for t in targets {
                    let Some((id, v)) = t.split_once(':') else {
                        return Err(MemoryError::InvalidArgs(format!(
                            "missing version lock on '{t}'; use `<id>:<8-hex>` or `--force`"
                        )));
                    };
                    pairs.push((id.to_string(), v.to_string()));
                }
            }

            let effective_reason = if force {
                Some(match reason {
                    Some(r) => format!("[forced] {r}"),
                    None => "[forced]".into(),
                })
            } else {
                reason
            };
            let ops = pairs
                .into_iter()
                .map(|(i, v)| CommitOp::Inval {
                    i,
                    v,
                    reason: effective_reason.clone(),
                })
                .collect();
            let params = serde_json::to_value(CommitReq { ops }).unwrap_or_default();
            ipc_print(&ctx, "mem_commit", params).await
        }
        Commands::Restore { ids, batch } => {
            let mut ops = Vec::new();
            if let Some(b) = batch {
                ops.push(CommitOp::Restore {
                    i: None,
                    batch: Some(b),
                });
            }
            for id in ids {
                ops.push(CommitOp::Restore {
                    i: Some(id),
                    batch: None,
                });
            }
            if ops.is_empty() {
                return Err(MemoryError::InvalidArgs(
                    "provide one or more claim IDs or `--batch <batch_id>`".into(),
                ));
            }
            let params = serde_json::to_value(CommitReq { ops }).unwrap_or_default();
            ipc_print(&ctx, "mem_commit", params).await
        }
        Commands::L0 { action } => match action {
            L0Action::Get { slot } => {
                let data = ipc_call(
                    &ctx,
                    "mem_boot",
                    serde_json::to_value(BootReq::default()).unwrap_or_default(),
                )
                .await?;
                if let Some(slot_name) = slot {
                    let mut filtered = serde_json::Map::new();
                    if let Some(val) = data
                        .get("l0")
                        .and_then(|m| m.get(&slot_name))
                        .and_then(|v| v.as_str())
                    {
                        filtered.insert(slot_name, Value::String(val.to_string()));
                    }
                    print_output(&json!({"u": 1, "e": data["e"], "l0": filtered}), out_fmt);
                } else {
                    print_output(&json!({"u": 1, "e": data["e"], "l0": data["l0"]}), out_fmt);
                }
                Ok(())
            }
            L0Action::Set {
                slot,
                text,
                stdin,
                file,
                ver,
            } => {
                let content = read_text_input(text, stdin, file)?.ok_or_else(|| {
                    MemoryError::InvalidArgs(
                        "provide L0 slot text, `--stdin`, or `--file <path>`".into(),
                    )
                })?;
                let req = CommitReq {
                    ops: vec![CommitOp::L0Set {
                        slot,
                        c: content,
                        v: ver,
                    }],
                };
                let params = serde_json::to_value(req).unwrap_or_default();
                ipc_print(&ctx, "mem_commit", params).await
            }
        },
        Commands::Episode {
            text,
            stdin,
            file,
            scope,
            source,
            no_auto_scope,
        } => {
            let raw = read_text_input(text, stdin, file)?.ok_or_else(|| {
                MemoryError::InvalidArgs(
                    "provide episode text, `--stdin`, or `--file <path>`".into(),
                )
            })?;
            let resolved_scope = match scope {
                Some(s) if !s.trim().is_empty() => Some(s),
                _ if !no_auto_scope => std::env::current_dir()
                    .ok()
                    .and_then(|d| detect_git_scope(&d)),
                _ => None,
            };
            let req = CommitReq {
                ops: vec![CommitOp::Episode {
                    raw,
                    scope: resolved_scope,
                    source,
                }],
            };
            let params = serde_json::to_value(req).unwrap_or_default();
            ipc_print_with_cwd(&ctx, "mem_commit", params, !no_auto_scope).await
        }
        Commands::Hook { client, event } => {
            let mut raw_bytes = Vec::new();
            let _ = std::io::stdin().read_to_end(&mut raw_bytes);
            let stdin_text = decode_text_bytes(&raw_bytes).unwrap_or_default();
            let out = handle_hook_event(
                &client,
                &event,
                &stdin_text,
                &data_dir,
                semantic,
                cli.model.as_deref(),
                Some(cli.http_port),
            )
            .await;
            println!(
                "{}",
                serde_json::to_string(&out).unwrap_or_else(|_| "{}".into())
            );
            Ok(())
        }
        Commands::Ops { action } => {
            let act = match action.to_lowercase().as_str() {
                "status" => OpsAction::Status,
                "queue" => OpsAction::Queue,
                "batches" => OpsAction::Batches,
                "verify-audit" | "verify_audit" => OpsAction::VerifyAudit,
                "nightly" => OpsAction::Nightly,
                "reindex" => OpsAction::Reindex,
                "reindex-all" | "reindex_all" => OpsAction::ReindexAll,
                "conflicts" => OpsAction::Conflicts,
                other => {
                    return Err(MemoryError::InvalidArgs(format!(
                        "unknown ops action '{other}': expected status | queue | batches | verify-audit | nightly | reindex | reindex-all | conflicts"
                    )));
                }
            };
            let params = serde_json::to_value(OpsReq { act }).unwrap_or_default();
            ipc_print(&ctx, "mem_ops", params).await
        }
        Commands::Doctor => {
            let exe = std::env::current_exe().ok();
            let in_path = is_binary_in_path();
            let ipc_ping = try_ping(&data_dir).await.ok();
            let status_data = ipc_call(
                &ctx,
                "mem_ops",
                serde_json::to_value(OpsReq {
                    act: OpsAction::Status,
                })
                .unwrap_or_default(),
            )
            .await
            .ok();
            let audit_data = ipc_call(
                &ctx,
                "mem_ops",
                serde_json::to_value(OpsReq {
                    act: OpsAction::VerifyAudit,
                })
                .unwrap_or_default(),
            )
            .await
            .ok();
            let conflicts_data = ipc_call(
                &ctx,
                "mem_ops",
                serde_json::to_value(OpsReq {
                    act: OpsAction::Conflicts,
                })
                .unwrap_or_default(),
            )
            .await
            .ok();
            let http_ok = check_http_health(cli.http_port).await;
            let connect_state = load_connect_state(&data_dir);
            let cwd_opt = std::env::current_dir().ok();
            let git_scope = cwd_opt.as_deref().and_then(detect_git_scope);
            let workspace_scope = cwd_opt
                .as_deref()
                .and_then(|d| resolve_workspace_scope(d, &data_dir));
            let hooks_installed = inspect_installed_hooks();
            let client_drift = inspect_client_drift(&data_dir);
            let llm_cfg_opt = LlmConfig::from_env_or_config(&data_dir);
            let auto_distill_llm = llm_cfg_opt.is_some();
            let (llm_reachable, llm_probe_error) = match llm_cfg_opt {
                Some(ref cfg) => cfg.probe_live().await,
                None => (false, None),
            };
            let cfg_path = config_path(&data_dir);

            let active = status_data
                .as_ref()
                .and_then(|v| v["data"]["active"].as_i64())
                .unwrap_or(0);
            let vecs_loaded = status_data
                .as_ref()
                .and_then(|v| v["data"]["vecs_loaded"].as_i64())
                .unwrap_or(0);
            let audit_ok = audit_data
                .as_ref()
                .and_then(|v| v["data"]["ok"].as_bool())
                .unwrap_or(false);
            let active_conflicts = conflicts_data
                .as_ref()
                .and_then(|v| v["data"]["count"].as_u64())
                .unwrap_or(0);
            let vector_coverage_ok = !semantic || vecs_loaded >= active;
            let healthy = audit_ok && status_data.is_some() && vector_coverage_ok;

            let report = json!({
                "healthy": healthy,
                "version": VERSION,
                "build_id": BUILD_ID,
                "simd_backend": simd_backend_name(),
                "config_file": cfg_path.exists().then(|| cfg_path.display().to_string()),
                "binary": exe.map(|p| p.display().to_string()),
                "in_path": in_path,
                "data_dir": normalize_data_dir_key(&data_dir),
                "git_auto_scope": git_scope,
                "workspace_auto_scope": workspace_scope,
                "daemon_was_warm": ipc_ping.is_some(),
                "http_health_ok": http_ok,
                "vector_coverage_ok": vector_coverage_ok,
                "auto_distill_llm_configured": auto_distill_llm,
                "auto_distill_llm_reachable": llm_reachable,
                "auto_distill_llm_error": llm_probe_error,
                "active_conflicts": active_conflicts,
                "hooks_installed": hooks_installed,
                "client_drift": client_drift,
                "status": status_data.map(|v| v["data"].clone()),
                "audit": audit_data.map(|v| v["data"].clone()),
                "connect_state": connect_state,
            });
            print_output(&report, out_fmt);
            Ok(())
        }
        Commands::Connect {
            target,
            mode,
            hooks,
            retire_secondbrain,
            refresh_installed,
            dry_run,
        } => {
            let parsed_mode = ConnectMode::from_str(&mode)?;
            let parsed_hooks = HooksMode::from_str(&hooks)?;
            let exe = std::env::current_exe()?;
            let res = connect_clients_full(
                &target,
                &exe,
                &data_dir,
                cli.http_port,
                parsed_mode,
                parsed_hooks,
                retire_secondbrain,
                refresh_installed,
                dry_run,
            )?;
            let out: Vec<Value> = res
                .into_iter()
                .map(|r| json!({"target": r.target, "path": r.path, "status": r.status, "mode": r.mode}))
                .collect();
            let val = Value::Array(out);
            print_output(
                &val,
                if out_fmt == OutputFormat::Json {
                    OutputFormat::Pretty
                } else {
                    out_fmt
                },
            );
            Ok(())
        }
        Commands::Distill { limit } => {
            let cfg = LlmConfig::resolve(&data_dir)?;
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let mut out = run_distill_batch(&mut engine, &cfg, limit).await?;
            let reloaded = try_reload(&data_dir).await;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
            }
            print_output(&out, out_fmt);
            Ok(())
        }
        Commands::Compact {
            min_tokens,
            limit,
            dry_run,
        } => {
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let mut out = if dry_run {
                let dummy = LlmConfig {
                    provider: "dry-run".into(),
                    base_url: String::new(),
                    api_key: String::new(),
                    model: String::new(),
                };
                run_compact_claims(&mut engine, &dummy, min_tokens, limit, true).await?
            } else {
                let cfg = LlmConfig::resolve(&data_dir)?;
                run_compact_claims(&mut engine, &cfg, min_tokens, limit, false).await?
            };
            if !dry_run {
                let reloaded = try_reload(&data_dir).await;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
                }
            }
            print_output(&out, out_fmt);
            Ok(())
        }
        Commands::Adjudicate { limit, dry_run } => {
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let mut out = if dry_run {
                let dummy = LlmConfig {
                    provider: "dry-run".into(),
                    base_url: String::new(),
                    api_key: String::new(),
                    model: String::new(),
                };
                run_adjudicate_conflicts(&mut engine, &dummy, limit, true).await?
            } else {
                let cfg = LlmConfig::resolve(&data_dir)?;
                run_adjudicate_conflicts(&mut engine, &cfg, limit, false).await?
            };
            if !dry_run {
                let reloaded = try_reload(&data_dir).await;
                if let Some(obj) = out.as_object_mut() {
                    obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
                }
            }
            print_output(&out, out_fmt);
            Ok(())
        }
        Commands::Config { action } => {
            let p = config_path(&data_dir);
            match action {
                ConfigAction::Show => {
                    let cfg = load_config(&data_dir);
                    print_output(&redacted_config_json(&cfg, &p), out_fmt);
                }
                ConfigAction::Set { key, value } => {
                    let mut cfg = load_config(&data_dir);
                    set_config_key(&mut cfg, &key, &value)?;
                    let saved = save_config(&data_dir, &cfg)?;
                    print_output(&redacted_config_json(&cfg, &saved), out_fmt);
                }
                ConfigAction::Init { from_env } => {
                    let mut cfg = load_config(&data_dir);
                    if from_env {
                        if let Ok(v) = std::env::var("MEMORY_LLM_PROVIDER") {
                            cfg.llm.provider = v;
                        }
                        if let Ok(v) = std::env::var("MEMORY_LLM_BASE_URL") {
                            cfg.llm.base_url = v;
                        }
                        if let Ok(v) = std::env::var("MEMORY_LLM_API_KEY") {
                            cfg.llm.api_key = v;
                        }
                        if let Ok(v) = std::env::var("MEMORY_LLM_MODEL") {
                            cfg.llm.model = v;
                        }
                    }
                    let saved = save_config(&data_dir, &cfg)?;
                    print_output(&redacted_config_json(&cfg, &saved), out_fmt);
                }
            }
            Ok(())
        }
        Commands::Eval {
            file,
            builtin,
            min_recall5,
        } => {
            let summary = match (builtin, file.as_deref()) {
                (false, Some(path)) => {
                    let cases = load_eval_cases(path)?;
                    let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
                    run_eval(&mut engine, &cases)?
                }
                _ => {
                    let tmp = std::env::temp_dir().join(format!(
                        "memory-eval-{}-{}",
                        std::process::id(),
                        memory::core::now_unix()
                    ));
                    let res = run_builtin_eval(&tmp);
                    let _ = std::fs::remove_dir_all(&tmp);
                    res?
                }
            };
            let val = serde_json::to_value(&summary).unwrap_or_default();
            print_output(&val, out_fmt);
            if let Some(min_r5) = min_recall5 {
                if summary.recall_at_5 < min_r5 {
                    return Err(MemoryError::Internal(format!(
                        "eval gate FAILED: Recall@5 {:.4} < required {:.4}",
                        summary.recall_at_5, min_r5
                    )));
                }
            }
            Ok(())
        }
        Commands::SyncRules {
            target,
            dir,
            scope,
            budget,
            dry_run,
        } => {
            let repo_dir = dir
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let out = run_sync_rules(
                &mut engine,
                &repo_dir,
                &target,
                scope.as_deref(),
                budget,
                dry_run,
            )?;
            print_output(&out, out_fmt);
            Ok(())
        }
        Commands::Sync { action } => {
            let resolve_sync_dir = |opt: Option<PathBuf>| -> Result<PathBuf> {
                if let Some(d) = opt {
                    return Ok(d);
                }
                let cfg = load_config(&data_dir);
                if !cfg.sync.dir.trim().is_empty() {
                    return Ok(PathBuf::from(cfg.sync.dir));
                }
                Err(MemoryError::InvalidArgs(
                    "sync directory required via `--dir <path>` or `memory config set sync.dir <path>`"
                        .into(),
                ))
            };
            match action {
                SyncAction::Push { dir, key } => {
                    let sdir = resolve_sync_dir(dir)?;
                    let store = Store::open(&data_dir)?;
                    let rep = sync_push(&store, &sdir, &key)?;
                    print_output(&rep, out_fmt);
                }
                SyncAction::Pull { dir, key } => {
                    let sdir = resolve_sync_dir(dir)?;
                    let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
                    let mut rep = sync_pull(&mut engine, &sdir, &key)?;
                    let reloaded = try_reload(&data_dir).await;
                    if let Some(obj) = rep.as_object_mut() {
                        obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
                    }
                    print_output(&rep, out_fmt);
                }
                SyncAction::Status { dir } => {
                    let sdir = resolve_sync_dir(dir)?;
                    let store = Store::open(&data_dir)?;
                    let rep = sync_status(&store, &sdir)?;
                    print_output(&rep, out_fmt);
                }
            }
            Ok(())
        }
        Commands::Ui { no_open } => {
            // Ensure warm daemon with HTTP server is running
            if try_ping(&data_dir).await.is_err() {
                spawn_daemon_detached(
                    &data_dir,
                    semantic,
                    cli.model.as_deref(),
                    Some(cli.http_port),
                )?;
                for _ in 0..40 {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    if check_http_health(cli.http_port).await {
                        break;
                    }
                }
            }
            let token = load_or_create_http_token(&data_dir)?;
            let url = format!("http://127.0.0.1:{}/ui#token={token}", cli.http_port);
            let mut opened = false;
            if !no_open {
                #[cfg(target_os = "windows")]
                {
                    opened = std::process::Command::new("cmd")
                        .args(["/C", "start", "", &url])
                        .spawn()
                        .is_ok();
                }
                #[cfg(target_os = "macos")]
                {
                    opened = std::process::Command::new("open").arg(&url).spawn().is_ok();
                }
                #[cfg(all(unix, not(target_os = "macos")))]
                {
                    opened = std::process::Command::new("xdg-open")
                        .arg(&url)
                        .spawn()
                        .is_ok();
                }
            }
            print_output(
                &json!({
                    "url": format!("http://127.0.0.1:{}/ui", cli.http_port),
                    "authenticated_url": url,
                    "browser_opened": opened
                }),
                out_fmt,
            );
            Ok(())
        }
        Commands::Backup { key, out } => {
            let store = Store::open(&data_dir)?;
            let rep = create_encrypted_backup(&store, &key, out.as_deref())?;
            print_output(&rep, out_fmt);
            Ok(())
        }
        Commands::RestoreSnapshot { snapshot, key } => {
            // Drain any warm daemon BEFORE overwriting brain.db so WAL/SHM handles are cleanly released
            let drained = try_drain(&data_dir).await;
            if drained {
                tokio::time::sleep(std::time::Duration::from_millis(120)).await;
            }
            let mut rep = restore_encrypted_backup(&snapshot, &key, &data_dir)?;
            if let Some(obj) = rep.as_object_mut() {
                obj.insert("daemon_drained".into(), Value::Bool(drained));
            }
            print_output(&rep, out_fmt);
            Ok(())
        }
        Commands::Export { fmt, out } => {
            let store = Store::open(&data_dir)?;
            let export_fmt = fmt.or(export_fmt_override).unwrap_or_else(|| "md".into());
            let rep = export_memory(&store, &export_fmt, &out)?;
            print_output(&rep, out_fmt);
            Ok(())
        }
        Commands::ImportVault { vault } => {
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let mut rep = import_obsidian_vault(&mut engine, &vault)?;
            let reloaded = try_reload(&data_dir).await;
            if let Some(obj) = rep.as_object_mut() {
                obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
            }
            print_output(&rep, out_fmt);
            Ok(())
        }
        Commands::ImportPrivate { dir, scope } => {
            let mut engine = open_engine(&data_dir, semantic, cli.model.as_deref())?;
            let mut rep = import_private_dir(&mut engine, &dir, &scope)?;
            let reloaded = try_reload(&data_dir).await;
            if let Some(obj) = rep.as_object_mut() {
                obj.insert("daemon_reloaded".into(), Value::Bool(reloaded));
            }
            print_output(&rep, out_fmt);
            Ok(())
        }
        Commands::Upgrade { check } => {
            let rep = run_self_upgrade(&data_dir, cli.http_port, check).await?;
            print_output(
                &rep,
                if out_fmt == OutputFormat::Json {
                    OutputFormat::Pretty
                } else {
                    out_fmt
                },
            );
            Ok(())
        }
    }
}

async fn check_http_health(port: u16) -> bool {
    let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
    else {
        return false;
    };
    client
        .get(format!("http://127.0.0.1:{port}/health"))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_clap_invariants_and_export_format_parse() {
        Cli::command().debug_assert();

        let parsed_dir =
            Cli::try_parse_from(["memory", "export", "--format", "dir", "--out", "out_dir"])
                .expect("export --format dir should parse without clap conflict");
        assert_eq!(parsed_dir.format.as_deref(), Some("dir"));
        assert!(matches!(
            parsed_dir.command,
            Commands::Export { fmt: None, .. }
        ));

        let parsed_jsonl = Cli::try_parse_from([
            "memory",
            "export",
            "--fmt",
            "jsonl",
            "--out",
            "out.jsonl",
            "--format",
            "pretty",
        ])
        .expect("export --fmt jsonl --format pretty should parse");
        assert_eq!(parsed_jsonl.format.as_deref(), Some("pretty"));
        assert!(matches!(
            parsed_jsonl.command,
            Commands::Export {
                fmt: Some(ref f),
                ..
            } if f == "jsonl"
        ));

        let parsed_recall = Cli::try_parse_from(["memory", "recall", "hello", "--format", "tsv"])
            .expect("recall --format tsv should parse");
        assert_eq!(
            parse_output_format(parsed_recall.format.as_deref()).unwrap(),
            OutputFormat::Tsv
        );
    }
}
