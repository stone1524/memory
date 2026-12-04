//! Southbound off-hot-path async LLM distillation adapters with Two-Stage Conflict-Aware Adjudication:
//! Compatible with OpenAI (and DeepSeek / Ollama / vLLM / SiliconFlow), Anthropic, and Gemini.

use crate::core::{ClaimKind, CommitOp, CommitReq, MemoryError, Result};
use crate::engine::MemoryEngine;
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
        let api_key = std::env::var("MEMORY_LLM_API_KEY")
            .or_else(|_| std::env::var("OPENAI_API_KEY"))
            .unwrap_or_default();
        let model = std::env::var("MEMORY_LLM_MODEL").unwrap_or_else(|_| match provider.as_str() {
            "anthropic" => "claude-3-5-haiku-latest".into(),
            "gemini" => "gemini-2.5-flash".into(),
            _ => "gpt-4o-mini".into(),
        });
        if api_key.is_empty() && !base_url.contains("127.0.0.1") && !base_url.contains("localhost")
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
    /// Only returns `Some` when the user explicitly configured `MEMORY_LLM_API_KEY`, `OPENAI_API_KEY`,
    /// or a local `MEMORY_LLM_BASE_URL` (localhost/127.0.0.1).
    pub fn from_env_optional() -> Option<Self> {
        let has_explicit = std::env::var("MEMORY_LLM_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .is_some()
            || std::env::var("OPENAI_API_KEY")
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
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DistilledClaim {
    pub k: ClaimKind,
    pub s: String,
    pub c: String,
    #[serde(default)]
    pub tags: Vec<String>,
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
Return ONLY a strict JSON array: [{"k":"rule|decision|pitfall|workflow|fact","s":"global|proj:<name>|domain:<topic>","c":"compact 20-160 token atomic claim","tags":["t1"]}].
Use the provided default_scope for project-specific items, and "global" ONLY for cross-project user-wide rules/preferences.
Skip ephemeral chatter, greetings, or temporary debug noise. Return [] if nothing is durable."#;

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

/// Stage 1: Extract atomic claim candidates anchored to `scope_hint`.
pub async fn extract_distill_candidates(
    cfg: &LlmConfig,
    raw_context: &str,
    scope_hint: &str,
) -> Result<Vec<DistilledClaim>> {
    let default_scope = if scope_hint.trim().is_empty() {
        "global"
    } else {
        scope_hint.trim()
    };
    let user_prompt = format!("default_scope: {default_scope}\n\n{raw_context}");
    let content_str = call_llm_raw(cfg, DISTILL_SYSTEM_PROMPT, &user_prompt).await?;
    let json_slice = extract_json_array(&content_str);
    let mut parsed: Vec<DistilledClaim> = serde_json::from_str(json_slice).unwrap_or_default();
    for item in &mut parsed {
        if item.s.trim().is_empty() {
            item.s = default_scope.to_string();
        }
    }
    Ok(parsed)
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

fn claim_to_add_op(d: DistilledClaim) -> CommitOp {
    CommitOp::Add {
        k: d.k,
        s: d.s,
        c: d.c,
        tags: d.tags,
        sup: Vec::new(),
        dep: Vec::new(),
        rel: Vec::new(),
        ttl_s: None,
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
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup,
                    dep: Vec::new(),
                    rel,
                    ttl_s: None,
                    conf: Some(0.9),
                });
            }
            Some(ConflictVerdict::Contradict(ids)) => {
                let rel: Vec<String> = ids
                    .iter()
                    .filter(|id| valid_neighbors.contains_key(id.as_str()))
                    .map(|id| format!("con:{id}"))
                    .collect();
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup: Vec::new(),
                    dep: Vec::new(),
                    rel,
                    ttl_s: None,
                    conf: Some(0.85),
                });
            }
            Some(ConflictVerdict::Coexist(ids)) => {
                let rel: Vec<String> = ids
                    .iter()
                    .filter(|id| valid_neighbors.contains_key(id.as_str()))
                    .cloned()
                    .collect();
                ops.push(CommitOp::Add {
                    k: cand.k,
                    s: cand.s,
                    c: cand.c,
                    tags: cand.tags,
                    sup: Vec::new(),
                    dep: Vec::new(),
                    rel,
                    ttl_s: None,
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
                let _ = engine.commit(CommitReq { ops }, "distiller")?;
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
                if guard
                    .commit_with_precomputed(req, "daemon-distill", pre)
                    .is_ok()
                {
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
