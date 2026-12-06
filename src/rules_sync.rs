//! Controlled one-way rule projection (`memory sync-rules`):
//! Projects top `global` + repo-scoped `rule` & `pitfall` claims into marker-guarded blocks
//! inside `AGENTS.md`, `CLAUDE.md`, or `.cursor/rules/memory-rules.mdc` for zero-tool-call,
//! 100% prompt-cached enforcement.

use crate::core::{ClaimKind, RecallReq, Result, sha256_hex};
use crate::engine::MemoryEngine;
use crate::scope::{is_private_scope, resolve_workspace_scope};
use serde_json::json;
use std::path::{Path, PathBuf};

pub const RULES_START_MARKER: &str = "<!-- memory:rules:start -->";
pub const RULES_END_MARKER: &str = "<!-- memory:rules:end -->";

#[derive(Debug, Clone)]
pub struct RuleSyncOutcome {
    pub target: String,
    pub path: String,
    pub status: String,
    pub rules_count: usize,
    pub digest: String,
}

/// Render a compact, deterministic Markdown rule block capped to `budget` tokens.
pub fn render_rules_block(
    engine: &mut MemoryEngine,
    scope: Option<&str>,
    budget: u32,
) -> Result<(String, usize, String)> {
    let safe_scope = scope.filter(|s| !is_private_scope(s));
    let resp = engine.recall(RecallReq {
        q: None,
        scope: safe_scope.map(String::from),
        kinds: Some(vec![ClaimKind::Rule, ClaimKind::Pitfall]),
        budget: Some(budget.clamp(120, 4000)),
        hop: Some(0),
        ..Default::default()
    })?;

    let public_hits: Vec<_> = resp
        .h
        .into_iter()
        .filter(|h| !is_private_scope(&h.s))
        .collect();
    let scope_label = safe_scope.unwrap_or("global");
    let mut lines = Vec::new();
    lines.push(RULES_START_MARKER.to_string());
    lines.push(format!(
        "## Projected AI-Memory Rules (`scope={scope_label}`, `n={}`)",
        public_hits.len()
    ));
    lines.push(
        "> Auto-projected from local `memory` kernel (`memory sync-rules`). Edit source claims via `memory add/set`; manual edits inside these markers will be overwritten."
            .to_string(),
    );
    if public_hits.is_empty() {
        lines.push("- (no active rules or pitfalls in this scope)".to_string());
    } else {
        for h in &public_hits {
            let k = h.k.as_str().to_ascii_uppercase();
            let clean = h.c.split_whitespace().collect::<Vec<_>>().join(" ");
            lines.push(format!("- **[{k} `{}`]** ({}) {}", h.i, h.s, clean));
        }
    }
    lines.push(RULES_END_MARKER.to_string());

    let block = lines.join("\n");
    let digest = sha256_hex(block.as_bytes())[..8].to_string();
    Ok((block, public_hits.len(), digest))
}

/// Upsert the marker-guarded rule block into a target file, preserving all outside text.
/// Returns `"unchanged"`, `"dry_run"`, `"created"`, or `"updated"`.
pub fn upsert_rules_file(
    path: &Path,
    block: &str,
    cursor_frontmatter: bool,
    dry_run: bool,
) -> Result<String> {
    let existing = if path.exists() {
        std::fs::read_to_string(path)?
    } else {
        String::new()
    };

    let updated = if let (Some(a), Some(b)) = (
        existing.find(RULES_START_MARKER),
        existing.find(RULES_END_MARKER),
    ) {
        if a <= b {
            let end_idx = b + RULES_END_MARKER.len();
            let mut next = String::with_capacity(existing.len() + block.len());
            next.push_str(&existing[..a]);
            next.push_str(block);
            next.push_str(&existing[end_idx..]);
            next
        } else {
            append_block(&existing, block, cursor_frontmatter)
        }
    } else {
        append_block(&existing, block, cursor_frontmatter)
    };

    if existing == updated {
        return Ok("unchanged".to_string());
    }
    if dry_run {
        return Ok("dry_run".to_string());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("memory-rules.tmp");
    std::fs::write(&tmp, &updated)?;
    std::fs::rename(&tmp, path)?;
    Ok(if existing.is_empty() {
        "created".to_string()
    } else {
        "updated".to_string()
    })
}

fn append_block(existing: &str, block: &str, cursor_frontmatter: bool) -> String {
    if existing.trim().is_empty() {
        if cursor_frontmatter {
            format!(
                "---\ndescription: \"Auto-projected AI-Memory rules and pitfalls\"\nalwaysApply: true\n---\n\n{block}\n"
            )
        } else {
            format!("{block}\n")
        }
    } else {
        let mut out = existing.trim_end().to_string();
        out.push_str("\n\n");
        out.push_str(block);
        out.push('\n');
        out
    }
}

/// Sync rules into one or more target rule files (`agents`, `claude`, `cursor`, `all`).
pub fn run_sync_rules(
    engine: &mut MemoryEngine,
    repo_dir: &Path,
    targets: &[String],
    explicit_scope: Option<&str>,
    budget: u32,
    dry_run: bool,
) -> Result<serde_json::Value> {
    let resolved_scope = explicit_scope
        .map(String::from)
        .or_else(|| resolve_workspace_scope(repo_dir, &engine.store.data_dir));
    let (block, count, digest) = render_rules_block(engine, resolved_scope.as_deref(), budget)?;

    let want_all = targets.is_empty() || targets.iter().any(|t| t.eq_ignore_ascii_case("all"));
    let want = |name: &str| want_all || targets.iter().any(|t| t.eq_ignore_ascii_case(name));

    let candidates: Vec<(&str, PathBuf, bool)> = vec![
        ("agents", repo_dir.join("AGENTS.md"), false),
        ("claude", repo_dir.join("CLAUDE.md"), false),
        (
            "cursor",
            repo_dir
                .join(".cursor")
                .join("rules")
                .join("memory-rules.mdc"),
            true,
        ),
    ];

    let mut results = Vec::new();
    for (name, path, is_cursor) in candidates {
        if !want(name) {
            continue;
        }
        // In `all` mode, only touch files/dirs that already exist (or default to AGENTS.md if none exist)
        if want_all && name != "agents" && !path.exists() {
            let dir_hint = if is_cursor {
                repo_dir.join(".cursor").exists()
            } else {
                false
            };
            if !dir_hint {
                continue;
            }
        }
        let status = upsert_rules_file(&path, &block, is_cursor, dry_run)?;
        results.push(json!({
            "target": name,
            "path": path.display().to_string(),
            "status": status,
            "rules_count": count,
            "digest": digest,
        }));
    }

    Ok(json!({
        "scope": resolved_scope.unwrap_or_else(|| "global".into()),
        "rules_count": count,
        "digest": digest,
        "dry_run": dry_run,
        "files": results
    }))
}
