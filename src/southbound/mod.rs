//! Southbound off-hot-path async LLM distillation adapters:
//! Compatible with OpenAI (and DeepSeek / Ollama / vLLM / SiliconFlow), Anthropic, and Gemini.

use crate::core::{ClaimKind, CommitOp, CommitReq, MemoryError, Result};
use crate::engine::MemoryEngine;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::json;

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
}

#[derive(Debug, Deserialize, Serialize)]
struct DistilledClaim {
    k: ClaimKind,
    s: String,
    c: String,
    #[serde(default)]
    tags: Vec<String>,
}

const DISTILL_SYSTEM_PROMPT: &str = r#"You distill raw AI session transcripts into zero-prose atomic memory claims.
Return ONLY a strict JSON array: [{"k":"rule|decision|pitfall|workflow|fact","s":"global|proj:<name>|domain:<topic>","c":"compact 20-160 token atomic claim","tags":["t1"]}].
Skip ephemeral chatter, greetings, or temporary debug noise. Return [] if nothing is durable."#;

pub async fn call_distill_llm(cfg: &LlmConfig, raw_context: &str) -> Result<Vec<CommitOp>> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .map_err(|e| MemoryError::Internal(e.to_string()))?;

    let content_str = match cfg.provider.as_str() {
        "anthropic" => {
            let body = json!({
                "model": cfg.model,
                "max_tokens": 1024,
                "system": DISTILL_SYSTEM_PROMPT,
                "messages": [{ "role": "user", "content": raw_context }]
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
                "systemInstruction": { "parts": [{ "text": DISTILL_SYSTEM_PROMPT }] },
                "contents": [{ "role": "user", "parts": [{ "text": raw_context }] }],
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
            // OpenAI-compatible (OpenAI, DeepSeek, Ollama, vLLM, SiliconFlow, etc.)
            let body = json!({
                "model": cfg.model,
                "temperature": 0.1,
                "messages": [
                    { "role": "system", "content": DISTILL_SYSTEM_PROMPT },
                    { "role": "user", "content": raw_context }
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

    let json_slice = extract_json_array(&content_str);
    let parsed: Vec<DistilledClaim> = serde_json::from_str(json_slice).unwrap_or_default();
    Ok(parsed
        .into_iter()
        .map(|d| CommitOp::Add {
            k: d.k,
            s: d.s,
            c: d.c,
            tags: d.tags,
            sup: Vec::new(),
            dep: Vec::new(),
            rel: Vec::new(),
            ttl_s: None,
            conf: Some(0.9),
        })
        .collect())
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

/// Drain undistilled L2 episodes through the configured async LLM provider into L1 claims.
pub async fn run_distill_batch(
    engine: &mut MemoryEngine,
    cfg: &LlmConfig,
    limit: usize,
) -> Result<serde_json::Value> {
    let episodes: Vec<(String, String)> = {
        let mut stmt = engine.store.conn.prepare(
            "SELECT id, raw_context FROM episodes WHERE distilled = 0 ORDER BY created_at ASC LIMIT ?1",
        )?;
        stmt.query_map(params![limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?
        .filter_map(|r| r.ok())
        .collect()
    };

    let mut processed = 0usize;
    let mut claims_added = 0usize;
    for (eid, raw) in episodes {
        let ops = call_distill_llm(cfg, &raw).await?;
        if !ops.is_empty() {
            let count = ops.len();
            let _ = engine.commit(CommitReq { ops }, "distiller")?;
            claims_added += count;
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
        "claims_added": claims_added
    }))
}
