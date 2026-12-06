//! Golden retrieval evaluation & latency regression harness (`memory eval`).
//!
//! Supports evaluating custom JSON/JSONL query datasets against the live store or running
//! a built-in deterministic synthetic corpus gate measuring Recall@1, Recall@3, Recall@5,
//! MRR, token efficiency, and p50/p95 query latency.

use crate::core::{ClaimKind, CommitOp, CommitReq, MemoryError, RecallReq, Result};
use crate::engine::MemoryEngine;
use crate::search::{Embedder, TestHashEmbedder, simd_backend_name};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCase {
    pub q: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub kinds: Option<Vec<ClaimKind>>,
    #[serde(default)]
    pub files: Option<Vec<String>>,
    #[serde(default)]
    pub expect_ids: Vec<String>,
    #[serde(default)]
    pub expect_contains: Vec<String>,
    #[serde(default)]
    pub expect_scope: Option<String>,
    #[serde(default)]
    pub expect_empty: bool,
    #[serde(default)]
    pub forbid_contains: Vec<String>,
    #[serde(default)]
    pub budget: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalCaseReport {
    pub q: String,
    pub hit_rank: Option<usize>,
    pub latency_ms: f64,
    pub tokens: u32,
    pub top_hit: Option<String>,
    pub passed_top5: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSummary {
    pub cases: usize,
    pub positive_cases: usize,
    pub negative_cases: usize,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_5: f64,
    pub mrr: f64,
    pub irrelevant_top3_rate: f64,
    pub empty_accuracy: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub avg_tokens: f64,
    pub simd_backend: String,
    pub model: String,
    pub misses: Vec<EvalCaseReport>,
}

/// Load eval cases from a JSON array file or newline-delimited JSONL file.
pub fn load_eval_cases(path: &Path) -> Result<Vec<EvalCase>> {
    let raw = std::fs::read_to_string(path)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(MemoryError::InvalidArgs(
            "eval dataset file is empty".into(),
        ));
    }
    if trimmed.starts_with('[') {
        serde_json::from_str(trimmed)
            .map_err(|e| MemoryError::InvalidArgs(format!("invalid JSON eval dataset: {e}")))
    } else {
        let mut out = Vec::new();
        for (idx, line) in trimmed.lines().enumerate() {
            let l = line.trim();
            if l.is_empty() || l.starts_with('#') {
                continue;
            }
            let c: EvalCase = serde_json::from_str(l).map_err(|e| {
                MemoryError::InvalidArgs(format!("invalid JSONL on line {}: {e}", idx + 1))
            })?;
            out.push(c);
        }
        Ok(out)
    }
}

/// Run an evaluation dataset against an open `MemoryEngine`.
pub fn run_eval(engine: &mut MemoryEngine, cases: &[EvalCase]) -> Result<EvalSummary> {
    if cases.is_empty() {
        return Err(MemoryError::InvalidArgs("no eval cases supplied".into()));
    }
    let _ = crate::store::tokenize_for_fts("warmup");
    let _ = engine.embedder.prewarm();

    let mut r1 = 0usize;
    let mut r3 = 0usize;
    let mut r5 = 0usize;
    let mut pos_cases = 0usize;
    let mut neg_cases = 0usize;
    let mut empty_ok = 0usize;
    let mut total_top3 = 0usize;
    let mut irrelevant_top3 = 0usize;
    let mut rr_sum = 0.0f64;
    let mut latencies = Vec::with_capacity(cases.len());
    let mut tok_sum = 0u64;
    let mut misses = Vec::new();

    for case in cases {
        let t0 = Instant::now();
        let resp = engine.recall(RecallReq {
            q: Some(case.q.clone()),
            scope: case.scope.clone(),
            kinds: case.kinds.clone(),
            files: case.files.clone(),
            budget: Some(case.budget.unwrap_or(1200)),
            hop: Some(1),
            ..Default::default()
        })?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        latencies.push(ms);
        tok_sum += resp.tk as u64;

        if case.expect_empty {
            neg_cases += 1;
            let top3_len = resp.h.len().min(3);
            total_top3 += top3_len;
            irrelevant_top3 += top3_len;
            if resp.h.is_empty() {
                empty_ok += 1;
            } else {
                misses.push(EvalCaseReport {
                    q: case.q.clone(),
                    hit_rank: None,
                    latency_ms: (ms * 100.0).round() / 100.0,
                    tokens: resp.tk,
                    top_hit: resp.h.first().map(|h| format!("{}: {}", h.i, h.c)),
                    passed_top5: false,
                });
            }
            continue;
        }

        pos_cases += 1;
        let mut hit_rank: Option<usize> = None;
        for (idx, h) in resp.h.iter().enumerate() {
            let id_match =
                !case.expect_ids.is_empty() && case.expect_ids.iter().any(|eid| eid == &h.i);
            let txt_match = !case.expect_contains.is_empty()
                && case
                    .expect_contains
                    .iter()
                    .any(|needle| h.c.to_lowercase().contains(&needle.to_lowercase()));
            if idx < 3 {
                total_top3 += 1;
                let forbidden = !case.forbid_contains.is_empty()
                    && case
                        .forbid_contains
                        .iter()
                        .any(|bad| h.c.to_lowercase().contains(&bad.to_lowercase()));
                let scope_ok = case
                    .expect_scope
                    .as_deref()
                    .map(|es| {
                        crate::scope::evaluate_scope_tier(&h.s, Some(es), true).is_match()
                            || (es == "global" && h.s == "global")
                    })
                    .unwrap_or(true);
                if forbidden || (!id_match && !txt_match && !scope_ok) {
                    irrelevant_top3 += 1;
                }
            }
            if hit_rank.is_none() && (id_match || txt_match) {
                hit_rank = Some(idx + 1);
            }
        }

        if let Some(rank) = hit_rank {
            if rank <= 1 {
                r1 += 1;
            }
            if rank <= 3 {
                r3 += 1;
            }
            if rank <= 5 {
                r5 += 1;
            }
            rr_sum += 1.0 / (rank as f64);
        }

        let passed_top5 = hit_rank.map(|r| r <= 5).unwrap_or(false);
        if !passed_top5 {
            misses.push(EvalCaseReport {
                q: case.q.clone(),
                hit_rank,
                latency_ms: (ms * 100.0).round() / 100.0,
                tokens: resp.tk,
                top_hit: resp.h.first().map(|h| format!("{}: {}", h.i, h.c)),
                passed_top5,
            });
        }
    }

    latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n_all = cases.len() as f64;
    let n_pos = pos_cases.max(1) as f64;
    let p50 = percentile(&latencies, 0.50);
    let p95 = percentile(&latencies, 0.95);
    let irrelevant_top3_rate = if total_top3 == 0 {
        0.0
    } else {
        round4(irrelevant_top3 as f64 / total_top3 as f64)
    };
    let empty_accuracy = if neg_cases == 0 {
        1.0
    } else {
        round4(empty_ok as f64 / neg_cases as f64)
    };

    Ok(EvalSummary {
        cases: cases.len(),
        positive_cases: pos_cases,
        negative_cases: neg_cases,
        recall_at_1: round4(r1 as f64 / n_pos),
        recall_at_3: round4(r3 as f64 / n_pos),
        recall_at_5: round4(r5 as f64 / n_pos),
        mrr: round4(rr_sum / n_pos),
        irrelevant_top3_rate,
        empty_accuracy,
        p50_ms: round4(p50),
        p95_ms: round4(p95),
        avg_tokens: round4(tok_sum as f64 / n_all),
        simd_backend: simd_backend_name().to_string(),
        model: engine.embedder.model_fingerprint().to_string(),
        misses,
    })
}

/// Self-contained synthetic multilingual & code-identifier eval suite (runs in isolated temp dir).
pub fn run_builtin_eval(data_dir: &Path) -> Result<EvalSummary> {
    let embedder: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let store = crate::store::Store::open(data_dir)?;
    let mut engine = MemoryEngine::open(store, embedder)?;
    let ops = vec![
        CommitOp::Add {
            k: ClaimKind::Rule,
            s: "global".into(),
            c: "Never physically delete claims; always use reversible soft invalidation or supersede.".into(),
            tags: vec!["safety".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(1.0),
        },
        CommitOp::Add {
            k: ClaimKind::Pitfall,
            s: "proj:memory".into(),
            c: "Windows cmd /c strips outer quotes when a hook command has multiple quoted paths; keep <=1 quoted token.".into(),
            tags: vec!["windows".into(), "path:src/northbound/hooks.rs".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(1.0),
        },
        CommitOp::Add {
            k: ClaimKind::Decision,
            s: "proj:memory".into(),
            c: "采用单文件 SQLite WAL 与本地 ONNX f16 向量池实现毫秒级混合召回。".into(),
            tags: vec!["architecture".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(1.0),
        },
        CommitOp::Add {
            k: ClaimKind::Workflow,
            s: "proj:memory".into(),
            c: "在 Windows 本地编译测试请使用 cargo +stable-x86_64-pc-windows-gnu --no-default-features。".into(),
            tags: vec!["build".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(1.0),
        },
        CommitOp::Add {
            k: ClaimKind::Fact,
            s: "proj:other".into(),
            c: "Redis cluster uses slot hash 16384 for shard routing.".into(),
            tags: vec!["redis".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(0.9),
        },
        CommitOp::Add {
            k: ClaimKind::Rule,
            s: "proj:memory".into(),
            c: "MCP tools/list JSON Schema 必须严格控制在 8000 字节以内并仅保留 4 个原语。".into(),
            tags: vec!["mcp".into(), "path:src/northbound/mcp.rs".into()],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(1.0),
        },
    ];
    engine.commit(CommitReq { ops }, "eval-seed")?;

    let cases = vec![
        EvalCase {
            q: "reversible soft invalidation delete".into(),
            scope: Some("proj:memory".into()),
            kinds: None,
            files: None,
            expect_ids: vec![],
            expect_contains: vec!["Never physically delete".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
        EvalCase {
            q: "Windows hook quote stripping".into(),
            scope: Some("proj:memory".into()),
            kinds: None,
            files: Some(vec!["src/northbound/hooks.rs".into()]),
            expect_ids: vec![],
            expect_contains: vec!["cmd /c".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
        EvalCase {
            q: "SQLite 向量池混合召回".into(),
            scope: Some("proj:memory".into()),
            kinds: None,
            files: None,
            expect_ids: vec![],
            expect_contains: vec!["SQLite WAL".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
        EvalCase {
            q: "windows-gnu 编译测试".into(),
            scope: Some("proj:memory".into()),
            kinds: None,
            files: None,
            expect_ids: vec![],
            expect_contains: vec!["stable-x86_64-pc-windows-gnu".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
        EvalCase {
            q: "MCP Schema 8000 字节原语".into(),
            scope: Some("proj:memory".into()),
            kinds: None,
            files: Some(vec!["src/northbound/mcp.rs".into()]),
            expect_ids: vec![],
            expect_contains: vec!["8000 字节".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
        EvalCase {
            q: "Redis slot hash".into(),
            scope: None,
            kinds: None,
            files: None,
            expect_ids: vec![],
            expect_contains: vec!["16384".into()],
            expect_scope: None,
            expect_empty: false,
            forbid_contains: vec![],
            budget: None,
        },
    ];
    run_eval(&mut engine, &cases)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
