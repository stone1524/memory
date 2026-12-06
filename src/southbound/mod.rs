//! Southbound off-hot-path async LLM distillation adapters with Two-Stage Conflict-Aware Adjudication:
//! Compatible with OpenAI (and DeepSeek / Ollama / vLLM / SiliconFlow), Anthropic, and Gemini.

use crate::core::{ClaimKind, CommitOp, CommitReq, MemoryError, Result, estimate_tokens};
use crate::engine::MemoryEngine;
use crate::northbound::hooks::{is_private_path, redact_secrets};
use crate::scope::is_private_scope;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use tokio::sync::Mutex;

const GRAY_ZONE_MIN_COS: f32 = 0.80;
const AUTO_DEDUP_COS: f32 = 0.985;

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub provider: String, // "openai" | "anthropic" | "gemini"
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

impl LlmConfig {
    pub fn from_env() -> Result<Self> {
        let provider = std::env::var("MEMORY_LLM_PROVIDER")
            .unwrap_or_else(|_| "openai".into())
            .to_lowercase();
        let base_url =
            std::env::var("MEMORY_LLM_BASE_URL").unwrap_or_else(|_| match provider.as_str() {
                "anthropic" => "https://api.anthropic.com/v1/messages".into(),
                "gemini" => "https://generativelanguage.googleapis.com/v1beta".into(),
                _ => "https://api.openai.com/v1/chat/completions".into(),
            });
        let api_key = std::env::var("MEMORY_LLM_API_KEY").unwrap_or_default();
        let model = std::env::var("MEMORY_LLM_MODEL").unwrap_or_else(|_| match provider.as_str() {
            "anthropic" => "claude-3-5-haiku-latest".into(),
            "gemini" => "gemini-2.5-flash".into(),
            _ => "deepseek-chat".into(),
        });
        if api_key.trim().is_empty()
            && !base_url.contains("127.0.0.1")
            && !base_url.contains("localhost")
        {
            return Err(MemoryError::InvalidArgs(
                "MEMORY_LLM_API_KEY is required for non-local distillation endpoints".into(),
            ));
        }
        Ok(Self {
            provider,
            base_url,
            api_key,
            model,
        })
    }

    /// Non-erroring probe for daemon background auto-distill and `memory doctor`.
    /// Strictly checks `MEMORY_LLM_API_KEY` or a local `MEMORY_LLM_BASE_URL` (never borrows `OPENAI_API_KEY`).
    pub fn from_env_optional() -> Option<Self> {
        let has_explicit = std::env::var("MEMORY_LLM_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_some()
            || std::env::var("MEMORY_LLM_BASE_URL")
                .ok()
                .map(|u| u.contains("127.0.0.1") || u.contains("localhost"))
                .unwrap_or(false);
        if !has_explicit {
            return None;
        }
        Self::from_env().ok()
    }

    /// Resolve LLM configuration with precedence: `MEMORY_LLM_*` env vars > `<data_dir>/config.toml` (never `OPENAI_API_KEY`).
    pub fn resolve(data_dir: &std::path::Path) -> Result<Self> {
        let file_cfg = crate::config::load_config(data_dir);
        let provider = std::env::var("MEMORY_LLM_PROVIDER")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let p = file_cfg.llm.provider.trim();
                if p.is_empty() {
                    None
                } else {
                    Some(p.to_string())
                }
            })
            .unwrap_or_else(|| "openai".into())
            .to_lowercase();
        let base_url = std::env::var("MEMORY_LLM_BASE_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let u = file_cfg.llm.base_url.trim();
                if u.is_empty() {
                    None
                } else {
                    Some(u.to_string())
                }
            })
            .unwrap_or_else(|| match provider.as_str() {
                "anthropic" => "https://api.anthropic.com/v1/messages".into(),
                "gemini" => "https://generativelanguage.googleapis.com/v1beta".into(),
                _ => "https://api.deepseek.com/chat/completions".into(),
            });
        let api_key = std::env::var("MEMORY_LLM_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let k = file_cfg.llm.api_key.trim();
                if k.is_empty() {
                    None
                } else {
                    Some(k.to_string())
                }
            })
            .unwrap_or_default();
        let model = std::env::var("MEMORY_LLM_MODEL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let m = file_cfg.llm.model.trim();
                if m.is_empty() {
                    None
                } else {
                    Some(m.to_string())
                }
            })
            .unwrap_or_else(|| match provider.as_str() {
                "anthropic" => "claude-3-5-haiku-latest".into(),
                "gemini" => "gemini-2.5-flash".into(),
                _ => "deepseek-chat".into(),
            });
        if api_key.trim().is_empty()
            && !base_url.contains("127.0.0.1")
            && !base_url.contains("localhost")
        {
            return Err(MemoryError::InvalidArgs(
                "MEMORY_LLM_API_KEY (or config.toml [llm].api_key) is required for non-local endpoints"
                    .into(),
            ));
        }
        Ok(Self {
            provider,
            base_url,
            api_key,
            model,
        })
    }

    /// Live 4s endpoint reachability probe used by `memory doctor`.
    pub async fn probe_live(&self) -> (bool, Option<String>) {
        let Ok(client) = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(4))
            .build()
        else {
            return (false, Some("reqwest client init failed".into()));
        };
        let res = match self.provider.as_str() {
            "anthropic" => {
                let body = json!({
                    "model": self.model,
                    "max_tokens": 1,
                    "messages": [{ "role": "user", "content": "ping" }]
                });
                client
                    .post(&self.base_url)
                    .header("x-api-key", &self.api_key)
                    .header("anthropic-version", "2023-06-01")
                    .json(&body)
                    .send()
                    .await
            }
            "gemini" => {
                let url = format!(
                    "{}/models/{}:generateContent?key={}",
                    self.base_url.trim_end_matches('/'),
                    self.model,
                    self.api_key
                );
                let body = json!({
                    "contents": [{ "role": "user", "parts": [{ "text": "ping" }] }],
                    "generationConfig": { "maxOutputTokens": 1 }
                });
                client.post(url).json(&body).send().await
            }
            _ => {
                let body = json!({
                    "model": self.model,
                    "max_tokens": 1,
                    "messages": [{ "role": "user", "content": "ping" }]
                });
                let mut req = client.post(&self.base_url).json(&body);
                if !self.api_key.is_empty() {
                    req = req.bearer_auth(&self.api_key);
                }
                req.send().await
            }
        };
        match res {
            Ok(resp) if resp.status().is_success() => (true, None),
            Ok(resp) => (false, Some(format!("HTTP {}", resp.status()))),
            Err(e) => (false, Some(e.to_string())),
        }
    }

    /// Non-erroring probe checking both environment variables and `<data_dir>/config.toml`.
    pub fn from_env_or_config(data_dir: &std::path::Path) -> Option<Self> {
        if let Some(env_cfg) = Self::from_env_optional() {
            return Some(env_cfg);
        }
        let file_cfg = crate::config::load_config(data_dir);
        let has_file = !file_cfg.llm.api_key.trim().is_empty()
            || file_cfg.llm.base_url.contains("127.0.0.1")
            || file_cfg.llm.base_url.contains("localhost");
        if !has_file {
            return None;
        }
        Self::resolve(data_dir).ok()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DistilledClaim {
    pub k: ClaimKind,
    pub s: String,
    pub c: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional freshness window in days for transient stage `fact`/`decision` (`null` for permanent `rule`/`pitfall`).
    #[serde(default)]
    pub valid_days: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConflictNeighbor {
    pub id: String,
    pub kind: ClaimKind,
    pub claim: String,
    pub cos: f32,
    pub human_rule: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConflictVerdict {
    Noop,
    Supersede(Vec<String>),
    Contradict(Vec<String>),
    Coexist(Vec<String>),
}

#[derive(Debug, Clone)]
pub struct GrayZoneCandidate {
    pub idx: usize,
    pub claim: DistilledClaim,
    pub neighbors: Vec<ConflictNeighbor>,
}

const DISTILL_SYSTEM_PROMPT: &str = r#"You distill raw AI session transcripts into zero-prose atomic memory claims.
Return ONLY a strict JSON array: [{"k":"rule|decision|pitfall|workflow|fact","s":"global|proj:<name>|domain:<topic>","c":"compact 20-160 token atomic claim","tags":["t1"],"valid_days":null}].
Rules:
- Use the provided default_scope for project-specific items, and "global" ONLY for cross-project user-wide rules/preferences.
- NEVER emit `private` or `private:*` scopes, and NEVER include API keys, passwords, tokens, or `95_Private` paths.
- `rule` and `pitfall` are permanent (`"valid_days": null`). For temporary stage progress/status `fact` or short-lived `decision`, set `"valid_days"` between 14 and 90.
- Skip ephemeral chatter, greetings, or temporary debug noise. Return [] if nothing is durable."#;

const ADJUDICATE_SYSTEM_PROMPT: &str = r#"You adjudicate gray-zone memory candidates against existing active claims in the same scope.
For each item `idx`, decide ONE action:
- "noop": existing claim(s) already fully cover the candidate (drop candidate).
- "supersede": candidate updates/replaces outdated decision/fact/workflow -> list replaced IDs in "ids".
- "contradict": unresolved ambiguity or candidate conflicts with an important rule -> list conflicting IDs in "ids".
- "coexist": distinct complementary detail -> list related IDs in "ids".
Return ONLY a strict JSON array: [{"idx":0,"action":"noop|supersede|contradict|coexist","ids":["c_..."]}]."#;

async fn call_llm_raw(cfg: &LlmConfig, system_prompt: &str, user_prompt: &str) -> Result<String> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| MemoryError::Internal(e.to_string()))?;

    let content_str = match cfg.provider.as_str() {
        "anthropic" => {
            let body = json!({
                "model": cfg.model,
                "max_tokens": 1024,
                "system": system_prompt,
                "messages": [{ "role": "user", "content": user_prompt }]
            });
            let resp: serde_json::Value = client
                .post(&cfg.base_url)
                .header("x-api-key", &cfg.api_key)
                .header("anthropic-version", "2023-06-01")
                .json(&body)
                .send()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?
                .json()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?;
            resp["content"][0]["text"]
                .as_str()
                .unwrap_or("[]")
                .to_string()
        }
        "gemini" => {
            let url = format!(
                "{}/models/{}:generateContent?key={}",
                cfg.base_url.trim_end_matches('/'),
                cfg.model,
                cfg.api_key
            );
            let body = json!({
                "systemInstruction": { "parts": [{ "text": system_prompt }] },
                "contents": [{ "role": "user", "parts": [{ "text": user_prompt }] }],
                "generationConfig": { "responseMimeType": "application/json" }
            });
            let resp: serde_json::Value = client
                .post(url)
                .json(&body)
                .send()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?
                .json()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?;
            resp["candidates"][0]["content"]["parts"][0]["text"]
                .as_str()
                .unwrap_or("[]")
                .to_string()
        }
        _ => {
            let body = json!({
                "model": cfg.model,
                "temperature": 0.1,
                "messages": [
                    { "role": "system", "content": system_prompt },
                    { "role": "user", "content": user_prompt }
                ]
            });
            let mut req = client.post(&cfg.base_url).json(&body);
            if !cfg.api_key.is_empty() {
                req = req.bearer_auth(&cfg.api_key);
            }
            let resp: serde_json::Value = req
                .send()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?
                .json()
                .await
                .map_err(|e| MemoryError::Internal(e.to_string()))?;
            resp["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("[]")
                .to_string()
        }
    };
    Ok(content_str)
}

/// Deterministic gate filtering & scrubbing LLM-distilled candidates before storage.
pub fn sanitize_distilled_candidates(
    raw_cands: Vec<DistilledClaim>,
    default_scope: &str,
) -> Vec<DistilledClaim> {
    let mut out = Vec::with_capacity(raw_cands.len());
    for mut item in raw_cands {
        if item.s.trim().is_empty() {
            item.s = default_scope.to_string();
        } else {
            item.s = item.s.trim().to_string();
        }
        if is_private_scope(&item.s) || is_private_path(&item.c) {
            continue;
        }
        let scrubbed = redact_secrets(item.c.trim());
        let ch_count = scrubbed.chars().count();
        if !(12..=600).contains(&ch_count) || estimate_tokens(&scrubbed) > 220 {
            continue;
        }
        item.c = scrubbed;
        if matches!(
            item.k,
            ClaimKind::Rule | ClaimKind::Pitfall | ClaimKind::Doc
        ) {
            item.valid_days = None;
        }
        out.push(item);
    }
    out
}

/// Stage 1: Extract atomic claim candidates anchored to `scope_hint`.
pub async fn extract_distill_candidates(
    cfg: &LlmConfig,
    raw_context: &str,
    scope_hint: &str,
) -> Result<Vec<DistilledClaim>> {
    if is_private_scope(scope_hint) || is_private_path(raw_context) {
        return Ok(Vec::new());
    }
    let default_scope = if scope_hint.trim().is_empty() {
        "global"
    } else {
        scope_hint.trim()
    };
    let clean_raw = redact_secrets(raw_context);
    let user_prompt = format!("default_scope: {default_scope}\n\n{clean_raw}");
    let content_str = call_llm_raw(cfg, DISTILL_SYSTEM_PROMPT, &user_prompt).await?;
    let json_slice = extract_json_array(&content_str);
    let parsed: Vec<DistilledClaim> = serde_json::from_str(json_slice).unwrap_or_default();
    Ok(sanitize_distilled_candidates(parsed, default_scope))
}

/// Backward-compatible wrapper returning direct `CommitOp::Add` ops.
pub async fn call_distill_llm(cfg: &LlmConfig, raw_context: &str) -> Result<Vec<CommitOp>> {
    let cands = extract_distill_candidates(cfg, raw_context, "global").await?;
    Ok(cands.into_iter().map(claim_to_add_op).collect())
}

#[derive(Debug, Deserialize)]
struct AdjudicationItem {
    idx: usize,
    action: String,
    #[serde(default)]
    ids: Vec<String>,
}

/// Stage 2: Single batched LLM call to adjudicate all gray-zone (`0.80 <= cos < 0.985`) candidates.
pub async fn call_conflict_adjudicator_llm(
    cfg: &LlmConfig,
    gray: &[GrayZoneCandidate],
) -> Result<HashMap<usize, ConflictVerdict>> {
    if gray.is_empty() {
        return Ok(HashMap::new());
    }
    let payload: Vec<serde_json::Value> = gray
        .iter()
        .map(|g| {
            json!({
                "idx": g.idx,
                "candidate": {
                    "k": g.claim.k.as_str(),
                    "s": g.claim.s,
                    "c": g.claim.c
                },
                "existing": g.neighbors.iter().map(|n| json!({
                    "id": n.id,
                    "k": n.kind.as_str(),
                    "c": n.claim,
                    "cos": (n.cos * 1000.0).round() / 1000.0,
                    "human_rule": n.human_rule
                })).collect::<Vec<_>>()
            })
        })
        .collect();
    let user_prompt = serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into());
    let content = call_llm_raw(cfg, ADJUDICATE_SYSTEM_PROMPT, &user_prompt).await?;
    let slice = extract_json_array(&content);
    let parsed: Vec<AdjudicationItem> = serde_json::from_str(slice).unwrap_or_default();

    let mut out = HashMap::new();
    for item in parsed {
        let verdict = match item.action.trim().to_ascii_lowercase().as_str() {
            "noop" => ConflictVerdict::Noop,
            "supersede" => ConflictVerdict::Supersede(item.ids),
            "contradict" => ConflictVerdict::Contradict(item.ids),
            "coexist" => ConflictVerdict::Coexist(item.ids),
            _ => ConflictVerdict::Coexist(Vec::new()),
        };
        out.insert(item.idx, verdict);
    }
    Ok(out)
}

fn ttl_from_valid_days(kind: ClaimKind, valid_days: Option<u32>) -> Option<i64> {
    if matches!(kind, ClaimKind::Rule | ClaimKind::Pitfall | ClaimKind::Doc) {
        return None;
    }
    valid_days
        .filter(|&d| d > 0)
        .map(|d| (d.min(3650) as i64) * 86_400)
}

fn claim_to_add_op(d: DistilledClaim) -> CommitOp {
    let ttl_s = ttl_from_valid_days(d.k, d.valid_days);
    CommitOp::Add {
        k: d.k,
        s: d.s,
        c: d.c,
        tags: d.tags,
        sup: Vec::new(),
        dep: Vec::new(),
        rel: Vec::new(),
        ttl_s,
        conf: Some(0.9),
    }
}

/// Probe the engine's vector pool for gray-zone (`0.80 <= cos < 0.985`) neighbors of each candidate.
pub fn probe_gray_zone_candidates(
    engine: &MemoryEngine,
    candidates: &[DistilledClaim],
    precomputed_vecs: &[Option<Vec<f32>>],
) -> Vec<GrayZoneCandidate> {
    let mut gray = Vec::new();
    for (idx, cand) in candidates.iter().enumerate() {
        if is_private_scope(&cand.s) {
            continue;
        }
        let Some(vec) = precomputed_vecs.get(idx).and_then(|v| v.as_ref()) else {
            continue;
        };
        let neighbors = engine.pool.nearest_in_scope(vec, &cand.s, 3);
        let Some((_, top_cos)) = neighbors.first() else {
            continue;
        };
        if *top_cos >= AUTO_DEDUP_COS || *top_cos < GRAY_ZONE_MIN_COS {
            continue;
        }
        let mut details = Vec::new();
        for (nid, cos) in neighbors {
            if cos < GRAY_ZONE_MIN_COS || cos >= AUTO_DEDUP_COS {
                continue;
            }
            if let Ok(Some(stored)) = engine.store.get_claim_by_id(&nid) {
                if is_private_scope(&stored.scope) {
                    continue;
                }
                let human_rule = stored.kind == ClaimKind::Rule
                    && !engine.store.was_authored_by_distiller(&stored.id);
                details.push(ConflictNeighbor {
                    id: stored.id,
                    kind: stored.kind,
                    claim: stored.claim,
                    cos,
                    human_rule,
                });
            }
        }
        if !details.is_empty() {
            gray.push(GrayZoneCandidate {
                idx,
                claim: cand.clone(),
                neighbors: details,
            });
        }
    }
    gray
}

/// Apply conflict verdicts to candidates with the **Human Rule Protection Guardrail**:
/// automated distillation NEVER silently supersedes a human-authored `ClaimKind::Rule`;
/// any such target is automatically downgraded to an explicit `EdgeRel::Contradicts` edge (`con:<id>`).
pub fn apply_conflict_verdicts(
    candidates: Vec<DistilledClaim>,
    gray: &[GrayZoneCandidate],
    verdicts: &HashMap<usize, ConflictVerdict>,
) -> Vec<CommitOp> {
    let gray_map: HashMap<usize, &GrayZoneCandidate> = gray.iter().map(|g| (g.idx, g)).collect();
    let mut ops = Vec::with_capacity(candidates.len());

    for (idx, cand) in candidates.into_iter().enumerate() {
        let Some(g) = gray_map.get(&idx) else {
            ops.push(claim_to_add_op(cand));
            continue;
        };
        let valid_neighbors: HashMap<&str, bool> = g
            .neighbors
            .iter()
            .map(|n| (n.id.as_str(), n.human_rule))
            .collect();

        match verdicts.get(&idx) {
            Some(ConflictVerdict::Noop) => {
                // Existing memory already covers this claim -> drop candidate
                continue;
            }
            Some(ConflictVerdict::Supersede(ids)) => {
                let mut sup = Vec::new();
                let mut rel = Vec::new();
                for target_id in ids {
                    match valid_neighbors.get(target_id.as_str()) {
                        Some(true) => {
                            // Human Rule Protection Guardrail: downgrade to Contradicts edge
                            rel.push(format!("con:{target_id}"));
                        }
                        Some(false) => {
                            sup.push(target_id.clone());
                        }
                        None => {}
                    }
                }
                let ttl_s = ttl_from_valid_days(cand.k, cand.valid_days);
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup,
                    dep: Vec::new(),
                    rel,
                    ttl_s,
                    conf: Some(0.9),
                });
            }
            Some(ConflictVerdict::Contradict(ids)) => {
                let rel: Vec<String> = ids
                    .iter()
                    .filter(|id| valid_neighbors.contains_key(id.as_str()))
                    .map(|id| format!("con:{id}"))
                    .collect();
                let ttl_s = ttl_from_valid_days(cand.k, cand.valid_days);
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup: Vec::new(),
                    dep: Vec::new(),
                    rel,
                    ttl_s,
                    conf: Some(0.85),
                });
            }
            Some(ConflictVerdict::Coexist(ids)) => {
                let rel: Vec<String> = ids
                    .iter()
                    .filter(|id| valid_neighbors.contains_key(id.as_str()))
                    .cloned()
                    .collect();
                let ttl_s = ttl_from_valid_days(cand.k, cand.valid_days);
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup: Vec::new(),
                    dep: Vec::new(),
                    rel,
                    ttl_s,
                    conf: Some(0.9),
                });
            }
            None => {
                ops.push(claim_to_add_op(cand));
            }
        }
    }
    ops
}

/// Deterministic testable Two-Stage Conflict-Aware helper for direct unit/integration tests.
pub fn resolve_candidates_with_adjudicator<F>(
    engine: &MemoryEngine,
    candidates: Vec<DistilledClaim>,
    adjudicate: F,
) -> Vec<CommitOp>
where
    F: FnOnce(&[GrayZoneCandidate]) -> HashMap<usize, ConflictVerdict>,
{
    let precomputed_vecs: Vec<Option<Vec<f32>>> = if engine.embedder.is_semantic() {
        let texts: Vec<String> = candidates.iter().map(|c| c.c.clone()).collect();
        match engine.embedder.encode_passages(&texts) {
            Ok(vs) => vs.into_iter().map(Some).collect(),
            Err(_) => vec![None; candidates.len()],
        }
    } else {
        vec![None; candidates.len()]
    };
    let gray = probe_gray_zone_candidates(engine, &candidates, &precomputed_vecs);
    let verdicts = if gray.is_empty() {
        HashMap::new()
    } else {
        adjudicate(&gray)
    };
    apply_conflict_verdicts(candidates, &gray, &verdicts)
}

fn extract_json_array(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let (Some(start), Some(end)) = (trimmed.find('['), trimmed.rfind(']')) {
        if end >= start {
            return &trimmed[start..=end];
        }
    }
    "[]"
}

/// Drain undistilled L2 episodes through Two-Stage Conflict-Aware LLM distillation into L1 claims.
pub async fn run_distill_batch(
    engine: &mut MemoryEngine,
    cfg: &LlmConfig,
    limit: usize,
) -> Result<serde_json::Value> {
    let episodes: Vec<(String, String, String)> = {
        let mut stmt = engine.store.conn.prepare(
            "SELECT id, raw_context, scope_hint FROM episodes WHERE distilled = 0 ORDER BY created_at ASC LIMIT ?1",
        )?;
        stmt.query_map(params![limit as i64], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?
        .filter_map(|r| r.ok())
        .collect()
    };

    let mut processed = 0usize;
    let mut claims_added = 0usize;
    let mut gray_adjudicated = 0usize;

    for (eid, raw, scope_hint) in episodes {
        let candidates = extract_distill_candidates(cfg, &raw, &scope_hint).await?;
        if !candidates.is_empty() {
            let texts: Vec<String> = candidates.iter().map(|c| c.c.clone()).collect();
            let precomputed_vecs: Vec<Option<Vec<f32>>> = if engine.embedder.is_semantic() {
                engine
                    .embedder
                    .encode_passages(&texts)
                    .map(|vs| vs.into_iter().map(Some).collect())
                    .unwrap_or_else(|_| vec![None; candidates.len()])
            } else {
                vec![None; candidates.len()]
            };
            let gray = probe_gray_zone_candidates(engine, &candidates, &precomputed_vecs);
            gray_adjudicated += gray.len();
            let verdicts = if gray.is_empty() {
                HashMap::new()
            } else {
                call_conflict_adjudicator_llm(cfg, &gray)
                    .await
                    .unwrap_or_default()
            };
            let ops = apply_conflict_verdicts(candidates, &gray, &verdicts);
            if !ops.is_empty() {
                let count = ops.len();
                let cresp = engine.commit(CommitReq { ops }, "distiller")?;
                for r in &cresp.res {
                    if r.dedup != Some(true) {
                        let _ = engine.store.conn.execute(
                            "UPDATE claims SET episode_id = ?1 WHERE id = ?2 AND episode_id IS NULL",
                            params![eid, r.i],
                        );
                    }
                }
                claims_added += count;
            }
        }
        engine.store.conn.execute(
            "UPDATE episodes SET distilled = 1 WHERE id = ?1",
            params![eid],
        )?;
        processed += 1;
    }

    Ok(json!({
        "provider": cfg.provider,
        "model": cfg.model,
        "episodes_processed": processed,
        "claims_added": claims_added,
        "gray_zone_adjudicated": gray_adjudicated
    }))
}

/// Off-lock background distillation for the warm Daemon:
/// runs all HTTP LLM & ONNX embedding calls WITHOUT holding `engine.lock()`.
pub async fn run_distill_batch_off_lock(
    engine: Arc<Mutex<MemoryEngine>>,
    boot_etag_snap: Arc<RwLock<String>>,
    cfg: &LlmConfig,
    limit: usize,
) -> Result<(usize, usize)> {
    let (episodes, embedder) = {
        let guard = engine.lock().await;
        let mut stmt = guard.store.conn.prepare(
            "SELECT id, raw_context, scope_hint FROM episodes WHERE distilled = 0 ORDER BY created_at ASC LIMIT ?1",
        )?;
        let eps: Vec<(String, String, String)> = stmt
            .query_map(params![limit as i64], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .filter_map(|r| r.ok())
            .collect();
        (eps, guard.embedder.clone())
    };

    if episodes.is_empty() {
        return Ok((0, 0));
    }

    let mut processed = 0usize;
    let mut claims_added = 0usize;

    for (eid, raw, scope_hint) in episodes {
        // Stage 1: Off-lock HTTP LLM candidate extraction
        let candidates = extract_distill_candidates(cfg, &raw, &scope_hint).await?;
        let ops = if !candidates.is_empty() {
            // Off-lock batched ONNX embedding
            let texts: Vec<String> = candidates.iter().map(|c| c.c.clone()).collect();
            let emb = embedder.clone();
            let precomputed_vecs: Vec<Option<Vec<f32>>> = if emb.is_semantic() {
                tokio::task::spawn_blocking(move || emb.encode_passages(&texts))
                    .await
                    .ok()
                    .and_then(|r| r.ok())
                    .map(|vs| vs.into_iter().map(Some).collect())
                    .unwrap_or_else(|| vec![None; candidates.len()])
            } else {
                vec![None; candidates.len()]
            };

            // Brief lock to probe local semantic neighborhood
            let gray = {
                let guard = engine.lock().await;
                probe_gray_zone_candidates(&guard, &candidates, &precomputed_vecs)
            };

            // Stage 2: Off-lock batched HTTP LLM conflict adjudication (only for gray-zone items)
            let verdicts = if gray.is_empty() {
                HashMap::new()
            } else {
                call_conflict_adjudicator_llm(cfg, &gray)
                    .await
                    .unwrap_or_default()
            };
            apply_conflict_verdicts(candidates, &gray, &verdicts)
        } else {
            Vec::new()
        };

        let commit_req = if ops.is_empty() {
            None
        } else {
            let req = CommitReq { ops };
            let emb = embedder.clone();
            let req_clone = req.clone();
            let pre = tokio::task::spawn_blocking(move || {
                MemoryEngine::precompute_commit_vecs(emb.as_ref(), &req_clone)
            })
            .await
            .ok();
            Some((req, pre))
        };

        // Brief lock to commit & mark distilled = 1
        {
            let mut guard = engine.lock().await;
            if let Some((req, pre)) = commit_req {
                let count = req.ops.len();
                if let Ok(cresp) = guard.commit_with_precomputed(req, "daemon-distill", pre) {
                    for r in &cresp.res {
                        if r.dedup != Some(true) {
                            let _ = guard.store.conn.execute(
                                "UPDATE claims SET episode_id = ?1 WHERE id = ?2 AND episode_id IS NULL",
                                params![eid, r.i],
                            );
                        }
                    }
                    claims_added += count;
                }
            }
            let _ = guard.store.conn.execute(
                "UPDATE episodes SET distilled = 1 WHERE id = ?1",
                params![eid],
            );
            if let Ok(mut snap) = boot_etag_snap.write() {
                *snap = guard.current_boot_etag();
            }
        }
        processed += 1;
    }

    Ok((processed, claims_added))
}

const COMPACT_SYSTEM_PROMPT: &str = r#"You compress a verbose legacy markdown/prose note into 1 to 4 ultra-compact, zero-prose atomic AI memory claims.
Rules:
- Each claim MUST be <= 40 tokens, self-contained, and preserve exact numbers, paths, CLI flags, decisions, and rules.
- Drop obsolete narrative fluff, filler tables, and redundant background.
- Kinds: rule | decision | pitfall | workflow | fact.
- Return ONLY a strict JSON array: [{"k":"decision","s":"<keep_scope>","c":"<atomic claim>","tags":["t1"]}].
- If the input is purely obsolete noise with zero reusable value, return []."#;

const PAIR_ADJUDICATE_SYSTEM_PROMPT: &str = r#"You adjudicate pairs of existing active AI memory claims to resolve duplicates, evolution, or conflicts.
For each pair (a vs b), choose ONE action:
- "supersede_a": b is newer/better and replaces a (a becomes superseded by b).
- "supersede_b": a is newer/better and replaces b (b becomes superseded by a).
- "contradict": unresolved genuine conflict requiring human review (mark contradicts edge).
- "coexist": distinct complementary facts/sections that both stay active (mark relates_to edge so they stop alerting).
Return ONLY a strict JSON array: [{"idx":0,"action":"supersede_a|supersede_b|contradict|coexist"}]."#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PairVerdict {
    SupersedeA,
    SupersedeB,
    Contradict,
    Coexist,
}

/// Deterministic helper to apply compacted atomic claims replacing a verbose claim via `supersedes`
/// (zero physical deletion: old claim stays recoverable via `memory restore`).
pub fn apply_compaction_plan(
    engine: &mut MemoryEngine,
    old_id: &str,
    default_scope: &str,
    distilled: Vec<DistilledClaim>,
    agent: &str,
) -> Result<usize> {
    if distilled.is_empty() {
        return Ok(0);
    }
    let mut ops = Vec::with_capacity(distilled.len());
    for (idx, mut d) in distilled.into_iter().enumerate() {
        if d.s.trim().is_empty() {
            d.s = default_scope.to_string();
        }
        ops.push(CommitOp::Add {
            k: d.k,
            s: d.s,
            c: d.c,
            tags: d.tags,
            // First compacted atomic claim supersedes the verbose legacy parent
            sup: if idx == 0 {
                vec![old_id.to_string()]
            } else {
                Vec::new()
            },
            dep: Vec::new(),
            rel: Vec::new(),
            ttl_s: None,
            conf: Some(0.95),
        });
    }
    let count = ops.len();
    engine.commit(CommitReq { ops }, agent)?;
    Ok(count)
}

/// Batch-compress verbose legacy claims (`token_est >= min_tokens`) into `<40`-token atomic claims.
pub async fn run_compact_claims(
    engine: &mut MemoryEngine,
    cfg: &LlmConfig,
    min_tokens: u32,
    limit: usize,
    dry_run: bool,
) -> Result<serde_json::Value> {
    let superseded = engine.store.superseded_ids()?;
    let now = crate::core::now_unix();
    let candidates: Vec<(String, String, String, u32, String)> = {
        let mut stmt = engine.store.conn.prepare(
            "SELECT id, scope, claim, token_est, kind FROM claims
             WHERE invalidated_at IS NULL
               AND (expires_at IS NULL OR expires_at > ?1)
               AND kind != 6
               AND lower(scope) != 'private'
               AND lower(scope) NOT LIKE 'private:%'
               AND token_est >= ?2
             ORDER BY token_est DESC
             LIMIT ?3",
        )?;
        stmt.query_map(params![now, min_tokens as i64, (limit * 2) as i64], |r| {
            let kind_i: i64 = r.get(4)?;
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)? as u32,
                ClaimKind::from_i64(kind_i).as_str().to_string(),
            ))
        })?
        .filter_map(|r| r.ok())
        .filter(|(id, ..)| !superseded.contains(id))
        .take(limit)
        .collect()
    };

    if dry_run {
        let preview: Vec<serde_json::Value> = candidates
            .iter()
            .map(|(id, scope, claim, tok, kind)| {
                json!({
                    "id": id,
                    "scope": scope,
                    "kind": kind,
                    "token_est": tok,
                    "preview": claim.chars().take(120).collect::<String>()
                })
            })
            .collect();
        return Ok(json!({
            "dry_run": true,
            "min_tokens": min_tokens,
            "eligible": preview.len(),
            "claims": preview
        }));
    }

    let mut compacted_sources = 0usize;
    let mut atomic_created = 0usize;
    let mut tokens_before = 0u64;
    let mut tokens_after = 0u64;

    for (id, scope, claim, tok, kind) in candidates {
        let prompt = format!("scope: {scope}\noriginal_kind: {kind}\n\n{claim}");
        let raw = call_llm_raw(cfg, COMPACT_SYSTEM_PROMPT, &prompt).await?;
        let slice = extract_json_array(&raw);
        let parsed: Vec<DistilledClaim> = serde_json::from_str(slice).unwrap_or_default();
        if parsed.is_empty() {
            continue;
        }
        let after_tok: u64 = parsed
            .iter()
            .map(|d| crate::core::estimate_tokens(&d.c) as u64)
            .sum();
        let added = apply_compaction_plan(engine, &id, &scope, parsed, "compact")?;
        if added > 0 {
            compacted_sources += 1;
            atomic_created += added;
            tokens_before += tok as u64;
            tokens_after += after_tok;
        }
    }

    Ok(json!({
        "dry_run": false,
        "provider": cfg.provider,
        "model": cfg.model,
        "compacted_sources": compacted_sources,
        "atomic_created": atomic_created,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after
    }))
}

/// Deterministic helper applying conflict pair verdicts with **Human Rule Protection Guardrail**:
/// never auto-supersedes a human-authored `Rule`; downgrades to `Contradicts` instead.
pub fn apply_pair_adjudications(
    engine: &mut MemoryEngine,
    pairs: &[(String, String)],
    verdicts: &HashMap<usize, PairVerdict>,
    agent: &str,
) -> Result<serde_json::Value> {
    let mut superseded_edges = 0usize;
    let mut contradicted_edges = 0usize;
    let mut coexisted_edges = 0usize;
    let mut human_rules_protected = 0usize;

    let tx = engine.store.conn.transaction()?;
    for (idx, (aid, bid)) in pairs.iter().enumerate() {
        let Some(&verdict) = verdicts.get(&idx) else {
            continue;
        };
        let a_opt = tx
            .query_row(
                "SELECT kind FROM claims WHERE id = ?1 AND invalidated_at IS NULL",
                params![aid],
                |r| r.get::<_, i64>(0),
            )
            .ok()
            .map(ClaimKind::from_i64);
        let b_opt = tx
            .query_row(
                "SELECT kind FROM claims WHERE id = ?1 AND invalidated_at IS NULL",
                params![bid],
                |r| r.get::<_, i64>(0),
            )
            .ok()
            .map(ClaimKind::from_i64);
        let (Some(a_kind), Some(b_kind)) = (a_opt, b_opt) else {
            continue;
        };

        let a_human_rule = a_kind == ClaimKind::Rule
            && tx
                .query_row(
                    "SELECT COUNT(*) FROM audit_chain WHERE target = ?1 AND op IN ('add','distill','compact') AND agent NOT LIKE '%distill%'",
                    params![aid],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(1)
                > 0;
        let b_human_rule = b_kind == ClaimKind::Rule
            && tx
                .query_row(
                    "SELECT COUNT(*) FROM audit_chain WHERE target = ?1 AND op IN ('add','distill','compact') AND agent NOT LIKE '%distill%'",
                    params![bid],
                    |r| r.get::<_, i64>(0),
                )
                .unwrap_or(1)
                > 0;

        let now = crate::core::now_unix();
        match verdict {
            PairVerdict::SupersedeA => {
                if a_human_rule {
                    human_rules_protected += 1;
                    tx.execute(
                        "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                        params![bid, crate::core::EdgeRel::Contradicts.to_i64(), aid, now],
                    )?;
                    contradicted_edges += 1;
                } else {
                    tx.execute(
                        "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                        params![bid, crate::core::EdgeRel::Supersedes.to_i64(), aid, now],
                    )?;
                    superseded_edges += 1;
                }
            }
            PairVerdict::SupersedeB => {
                if b_human_rule {
                    human_rules_protected += 1;
                    tx.execute(
                        "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                        params![aid, crate::core::EdgeRel::Contradicts.to_i64(), bid, now],
                    )?;
                    contradicted_edges += 1;
                } else {
                    tx.execute(
                        "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                        params![aid, crate::core::EdgeRel::Supersedes.to_i64(), bid, now],
                    )?;
                    superseded_edges += 1;
                }
            }
            PairVerdict::Contradict => {
                tx.execute(
                    "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                    params![aid, crate::core::EdgeRel::Contradicts.to_i64(), bid, now],
                )?;
                contradicted_edges += 1;
            }
            PairVerdict::Coexist => {
                tx.execute(
                    "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                    params![aid, crate::core::EdgeRel::RelatesTo.to_i64(), bid, now],
                )?;
                coexisted_edges += 1;
            }
        }
    }

    if superseded_edges + contradicted_edges + coexisted_edges > 0 {
        crate::store::Store::bump_generation(&tx)?;
        crate::store::Store::append_audit_in_tx(
            &tx,
            agent,
            "adjudicate",
            &format!(
                "sup={superseded_edges},con={contradicted_edges},coex={coexisted_edges},prot={human_rules_protected}"
            ),
            true,
            None,
        )?;
    }
    tx.commit()?;
    engine.refresh_etag()?;

    Ok(json!({
        "pairs_evaluated": pairs.len(),
        "superseded": superseded_edges,
        "contradicted": contradicted_edges,
        "coexisted": coexisted_edges,
        "human_rules_protected": human_rules_protected
    }))
}

#[derive(Debug, Deserialize)]
struct PairAdjItem {
    idx: usize,
    action: String,
}

/// Batch-adjudicate active conflict pairs via Stage-2 Conflict Adjudicator LLM.
pub async fn run_adjudicate_conflicts(
    engine: &mut MemoryEngine,
    cfg: &LlmConfig,
    limit: usize,
    dry_run: bool,
) -> Result<serde_json::Value> {
    let scan = engine.scan_conflicts(limit)?;
    let list = scan["conflicts"].as_array().cloned().unwrap_or_default();
    if dry_run || list.is_empty() {
        return Ok(json!({
            "dry_run": dry_run,
            "pairs_found": list.len(),
            "conflicts": list
        }));
    }

    let mut pairs = Vec::with_capacity(list.len());
    let mut payload = Vec::with_capacity(list.len());
    for (idx, item) in list.iter().enumerate() {
        let aid = item["a_id"].as_str().unwrap_or("").to_string();
        let bid = item["b_id"].as_str().unwrap_or("").to_string();
        if aid.is_empty() || bid.is_empty() {
            continue;
        }
        pairs.push((aid.clone(), bid.clone()));
        payload.push(json!({
            "idx": idx,
            "scope": item["scope"],
            "cos": item["cos"],
            "a": { "id": aid, "kind": item["a_kind"], "claim": item["a_claim"] },
            "b": { "id": bid, "kind": item["b_kind"], "claim": item["b_claim"] }
        }));
    }

    let user_prompt = serde_json::to_string(&payload).unwrap_or_else(|_| "[]".into());
    let raw = call_llm_raw(cfg, PAIR_ADJUDICATE_SYSTEM_PROMPT, &user_prompt).await?;
    let slice = extract_json_array(&raw);
    let parsed: Vec<PairAdjItem> = serde_json::from_str(slice).unwrap_or_default();
    let mut verdicts = HashMap::new();
    for item in parsed {
        let v = match item.action.trim().to_ascii_lowercase().as_str() {
            "supersede_a" => PairVerdict::SupersedeA,
            "supersede_b" => PairVerdict::SupersedeB,
            "contradict" => PairVerdict::Contradict,
            _ => PairVerdict::Coexist,
        };
        verdicts.insert(item.idx, v);
    }

    let mut summary = apply_pair_adjudications(engine, &pairs, &verdicts, "adjudicate")?;
    if let Some(obj) = summary.as_object_mut() {
        obj.insert("provider".into(), json!(cfg.provider));
        obj.insert("model".into(), json!(cfg.model));
    }
    Ok(summary)
}
