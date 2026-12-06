//! Zero-subprocess Git repository scope auto-detection, Dual-Tier scope fusion,
//! path-tag glob affinity matching, and cross-environment active data-dir pointer.

use std::path::{Path, PathBuf};

/// Match tier for Dual-Tier scope fusion during recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeTier {
    /// No scope filter applied (`scope = None` or `*`).
    Unfiltered,
    /// Exact or sub-scope match against target scope (e.g., `proj:memory` / `proj:memory:ipc`).
    Primary,
    /// Universal `global` fallback alongside a `proj:*` target scope.
    GlobalFallback,
    /// Excluded by scope filter.
    NoMatch,
}

impl ScopeTier {
    pub fn is_match(self) -> bool {
        !matches!(self, ScopeTier::NoMatch)
    }

    /// Project-affinity retrieval multiplier (`1.25x` for primary project hits vs `1.0x` global).
    pub fn boost(self) -> f32 {
        match self {
            ScopeTier::Primary => 1.25,
            ScopeTier::Unfiltered | ScopeTier::GlobalFallback => 1.0,
            ScopeTier::NoMatch => 0.0,
        }
    }
}

/// Parse optional strict-scope escape hatch (`=proj:memory` forces strict isolation without `global`).
pub fn parse_scope_filter(raw: Option<&str>, explicit_strict: bool) -> (Option<String>, bool) {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (None, explicit_strict);
    };
    if let Some(stripped) = s.strip_prefix('=') {
        let clean = stripped.trim();
        if clean.is_empty() {
            (None, true)
        } else {
            (Some(clean.to_string()), true)
        }
    } else {
        (Some(s.to_string()), explicit_strict)
    }
}

/// Return true if a scope belongs to the sealed local-only `private` namespace (`private` or `private:*`).
pub fn is_private_scope(scope: &str) -> bool {
    let s = scope.trim();
    s.eq_ignore_ascii_case("private") || (s.len() >= 8 && s[..8].eq_ignore_ascii_case("private:"))
}

/// Normalize a workspace path key for `[scopes]` prefix matching across OS path separators.
pub fn normalize_scope_path_key(raw: &str) -> String {
    let mut s = raw.trim().replace('\\', "/");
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

/// Evaluate how a stored claim's `actual` scope matches an active `filter`.
/// Sealed `private:*` scopes NEVER match unless `strict == true` AND `filter` explicitly targets `private*`.
/// When `strict == false` and `filter` targets a project (`proj:*`), `global` claims
/// are automatically included as `ScopeTier::GlobalFallback` so universal rules/pitfalls
/// are never blinded by project-scoped recall.
pub fn evaluate_scope_tier(actual: &str, filter: Option<&str>, strict: bool) -> ScopeTier {
    if is_private_scope(actual) {
        if !strict {
            return ScopeTier::NoMatch;
        }
        let Some(f) = filter.map(str::trim).filter(|s| !s.is_empty() && *s != "*") else {
            return ScopeTier::NoMatch;
        };
        if !is_private_scope(f) {
            return ScopeTier::NoMatch;
        }
        let a_low = actual.trim().to_ascii_lowercase();
        let f_low = f.to_ascii_lowercase();
        let primary = if f_low.ends_with(':') || f_low.ends_with('/') {
            a_low.starts_with(&f_low)
        } else {
            a_low == f_low || a_low.starts_with(&format!("{f_low}:"))
        };
        return if primary {
            ScopeTier::Primary
        } else {
            ScopeTier::NoMatch
        };
    }

    let Some(f) = filter.map(str::trim).filter(|s| !s.is_empty() && *s != "*") else {
        return ScopeTier::Unfiltered;
    };
    let primary = if f.ends_with(':') || f.ends_with('/') {
        actual.starts_with(f)
    } else {
        actual == f || actual.starts_with(&format!("{f}:"))
    };
    if primary {
        return ScopeTier::Primary;
    }
    if !strict && f.starts_with("proj:") && actual == "global" {
        return ScopeTier::GlobalFallback;
    }
    ScopeTier::NoMatch
}

/// Resolve workspace scope with precedence:
/// 1) `.memory-scope` ancestor override / Git repository remote or folder (`detect_git_scope`)
/// 2) Longest path-prefix match in `<data_dir>/config.toml` `[scopes]` table.
pub fn resolve_workspace_scope(dir: &Path, data_dir: &Path) -> Option<String> {
    if let Some(git_sc) = detect_git_scope(dir) {
        return Some(git_sc);
    }
    let cfg = crate::config::load_config(data_dir);
    if cfg.scopes.is_empty() {
        return None;
    }
    let mut dir_candidates = vec![normalize_scope_path_key(&dir.to_string_lossy())];
    if let Ok(resolved) = std::fs::canonicalize(dir) {
        let canon = normalize_scope_path_key(&resolved.to_string_lossy());
        if !canon.is_empty() && !dir_candidates.contains(&canon) {
            dir_candidates.push(canon);
        }
    }
    let mut best: Option<(usize, String)> = None;
    for (prefix, scope_val) in &cfg.scopes {
        let norm_pref = normalize_scope_path_key(prefix);
        if norm_pref.is_empty() || scope_val.trim().is_empty() {
            continue;
        }
        let mut pref_candidates = vec![norm_pref.clone()];
        if let Ok(resolved_pref) = std::fs::canonicalize(Path::new(prefix)) {
            let canon_pref = normalize_scope_path_key(&resolved_pref.to_string_lossy());
            if !canon_pref.is_empty() && !pref_candidates.contains(&canon_pref) {
                pref_candidates.push(canon_pref);
            }
        }
        let matches = dir_candidates.iter().any(|nd| {
            pref_candidates.iter().any(|np| {
                nd == np
                    || nd
                        .strip_prefix(np.as_str())
                        .map(|rest| rest.starts_with('/'))
                        .unwrap_or(false)
            })
        });
        if matches {
            let len = norm_pref.len();
            if best.as_ref().map(|(b, _)| len > *b).unwrap_or(true) {
                best = Some((len, scope_val.trim().to_string()));
            }
        }
    }
    best.map(|(_, s)| s)
}

/// Resolve canonical `proj:<slug>` scope from `dir` without spawning any `git` subprocess (`<0.1ms`).
/// Precedence:
/// 1) `.memory-scope` 1-line override file walking up ancestors
/// 2) Git repository (`.git/` dir OR worktree/submodule `.git` file `gitdir:` -> `commondir`)
///    -> `[remote "origin"] url` repo basename -> fallback to repo root directory name.
pub fn detect_git_scope(dir: &Path) -> Option<String> {
    let start = if dir.is_file() { dir.parent()? } else { dir };
    let mut cur = Some(start);
    while let Some(p) = cur {
        let override_file = p.join(".memory-scope");
        if override_file.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&override_file) {
                if let Some(line) = raw
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                {
                    if line.contains(':') {
                        return Some(line.to_lowercase());
                    }
                    let slug = sanitize_slug(line);
                    if !slug.is_empty() {
                        return Some(format!("proj:{slug}"));
                    }
                }
            }
        }

        let dot_git = p.join(".git");
        if dot_git.exists() {
            if let Some(git_common_dir) = resolve_git_common_dir(&dot_git) {
                if let Some(remote_url) = parse_origin_remote_url(&git_common_dir.join("config")) {
                    if let Some(repo) = extract_repo_name_from_url(&remote_url) {
                        let slug = sanitize_slug(&repo);
                        if !slug.is_empty() {
                            return Some(format!("proj:{slug}"));
                        }
                    }
                }
                // For linked worktrees where common dir is `<main_repo>/.git`, prefer main repo folder name
                if let Some(main_root) = git_common_dir.parent() {
                    if git_common_dir
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.eq_ignore_ascii_case(".git"))
                        .unwrap_or(false)
                    {
                        if let Some(name) = main_root.file_name().and_then(|n| n.to_str()) {
                            let slug = sanitize_slug(name);
                            if !slug.is_empty() {
                                return Some(format!("proj:{slug}"));
                            }
                        }
                    }
                }
            }
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                let slug = sanitize_slug(name);
                if !slug.is_empty() {
                    return Some(format!("proj:{slug}"));
                }
            }
            return None;
        }
        cur = p.parent();
    }
    None
}

fn resolve_git_common_dir(dot_git: &Path) -> Option<PathBuf> {
    if dot_git.is_dir() {
        return Some(dot_git.to_path_buf());
    }
    if dot_git.is_file() {
        let raw = std::fs::read_to_string(dot_git).ok()?;
        let line = raw
            .lines()
            .find_map(|l| l.trim().strip_prefix("gitdir:"))?
            .trim();
        let gitdir = if Path::new(line).is_absolute() {
            PathBuf::from(line)
        } else {
            dot_git.parent()?.join(line)
        };
        let commondir_file = gitdir.join("commondir");
        if commondir_file.is_file() {
            if let Ok(rel) = std::fs::read_to_string(&commondir_file) {
                let rel = rel.trim();
                if !rel.is_empty() {
                    let common = if Path::new(rel).is_absolute() {
                        PathBuf::from(rel)
                    } else {
                        gitdir.join(rel)
                    };
                    return Some(std::fs::canonicalize(&common).unwrap_or(common));
                }
            }
        }
        return Some(std::fs::canonicalize(&gitdir).unwrap_or(gitdir));
    }
    None
}

fn parse_origin_remote_url(config_path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(config_path).ok()?;
    let mut in_origin = false;
    let mut first_remote_url: Option<String> = None;
    let mut in_any_remote = false;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with(';') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let section = &trimmed[1..trimmed.len() - 1].trim();
            in_origin = section.eq_ignore_ascii_case("remote \"origin\"");
            in_any_remote = section.to_ascii_lowercase().starts_with("remote ");
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("url") {
                let val = v.trim().trim_matches('"').to_string();
                if !val.is_empty() {
                    if in_origin {
                        return Some(val);
                    }
                    if in_any_remote && first_remote_url.is_none() {
                        first_remote_url = Some(val);
                    }
                }
            }
        }
    }
    first_remote_url
}

fn extract_repo_name_from_url(url: &str) -> Option<String> {
    let trimmed = url.trim().trim_end_matches('/').trim_end_matches('\\');
    let without_git = trimmed.strip_suffix(".git").unwrap_or(trimmed);
    let last = without_git
        .rsplit(['/', '\\', ':'])
        .find(|seg| !seg.is_empty())?;
    Some(last.to_string())
}

fn sanitize_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch == '-' || ch.is_whitespace()) && !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Compute optional `path:<glob>` affinity boost (`1.30x` when any `path:` tag matches active query/files).
pub fn path_tag_boost(tags: &[String], query_text: &str, active_files: Option<&[String]>) -> f32 {
    let path_globs: Vec<&str> = tags
        .iter()
        .filter_map(|t| {
            let trimmed = t.trim();
            trimmed
                .strip_prefix("path:")
                .or_else(|| trimmed.strip_prefix("PATH:"))
                .map(str::trim)
                .filter(|g| !g.is_empty())
        })
        .collect();
    if path_globs.is_empty() {
        return 1.0;
    }

    let mut candidates: Vec<String> = Vec::new();
    if let Some(files) = active_files {
        for f in files {
            candidates.push(f.replace('\\', "/"));
        }
    }
    for tok in query_text.split_whitespace() {
        let clean =
            tok.trim_matches(|c: char| matches!(c, '`' | '"' | '\'' | '(' | ')' | ',' | ';'));
        if clean.contains('/') || clean.contains('\\') || clean.contains('.') {
            candidates.push(clean.replace('\\', "/"));
        }
    }
    if candidates.is_empty() {
        return 1.0;
    }

    for g in path_globs {
        let norm_glob = g.replace('\\', "/");
        for cand in &candidates {
            if glob_match(&norm_glob, cand) {
                return 1.30;
            }
        }
    }
    1.0
}

/// Lightweight glob matcher supporting `*`, `**`, and `?` over normalized forward-slash paths.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let t: Vec<char> = text.to_ascii_lowercase().chars().collect();
    // Subpath match convenience: `src/ipc/*` matches `e:/repo/src/ipc/mod.rs`
    if !pattern.starts_with('/') && !pattern.starts_with('*') {
        if glob_match_slice(&p, &t) {
            return true;
        }
        for (idx, ch) in t.iter().enumerate() {
            if *ch == '/' && glob_match_slice(&p, &t[idx + 1..]) {
                return true;
            }
        }
        return false;
    }
    glob_match_slice(&p, &t)
}

fn glob_match_slice(p: &[char], t: &[char]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            let is_double = pi + 1 < p.len() && p[pi + 1] == '*';
            if is_double {
                pi += 2;
                if pi < p.len() && p[pi] == '/' {
                    pi += 1;
                }
                // Match zero or more arbitrary characters including '/'
                for split in ti..=t.len() {
                    if glob_match_slice(&p[pi..], &t[split..]) {
                        return true;
                    }
                }
                return false;
            }
            star_p = Some(pi);
            star_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            // Single `*` does not cross `/`
            if t[star_t] == '/' {
                return false;
            }
            star_t += 1;
            ti = star_t;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Pointer file recording the last explicitly connected `--data-dir` so GUI hooks/CLI
/// resolve the active store even when `MEMORY_DATA_DIR` is not inherited in the host shell.
pub fn active_data_dir_pointer_path() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|d| {
        d.data_local_dir()
            .join("ai-memory")
            .join("active-data-dir.txt")
    })
}

pub fn save_active_data_dir_pointer(data_dir: &Path) {
    let Some(ptr) = active_data_dir_pointer_path() else {
        return;
    };
    if let Some(parent) = ptr.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let resolved = std::fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let mut s = resolved.to_string_lossy().to_string();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        s = stripped.to_string();
    }
    let _ = std::fs::write(ptr, format!("{s}\n"));
}

pub fn load_active_data_dir_pointer() -> Option<PathBuf> {
    let ptr = active_data_dir_pointer_path()?;
    let raw = std::fs::read_to_string(ptr).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.exists() { Some(p) } else { None }
}
