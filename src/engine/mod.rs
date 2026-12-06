//! Deep Module Core Engine implementing the 4 compact primitives:
//! `mem_boot`, `mem_recall`, `mem_commit`, and `mem_ops`.

use crate::core::{
    BUILD_ID, BootReq, BootResp, ClaimKind, CommitItemResult, CommitOp, CommitReq, CommitResp,
    EdgeRel, MemoryError, NearDupWarning, OpsAction, OpsReq, OpsResp, RecallHit, RecallReq,
    RecallResp, Result, VERSION, estimate_tokens, gen_batch_id, gen_claim_id, now_unix,
    short_version,
};
use crate::scope::{
    ScopeTier, evaluate_scope_tier, is_private_scope, parse_scope_filter, path_tag_boost,
};
use crate::search::{Embedder, VectorPool, f32_to_f16_bytes};
use crate::store::{Store, StoredClaim, extract_primary_query_terms};
use rusqlite::{OptionalExtension, params};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

const RRF_K: f32 = 60.0;
const DEDUP_COS_THRESHOLD: f32 = 0.985;
const DEFAULT_BUDGET_TOKENS: u32 = 800;
const MAX_BUDGET_TOKENS: u32 = 16_000;
const DOC_SECTION_MAX_TOKENS: u32 = 400;

pub struct MemoryEngine {
    pub store: Store,
    pub embedder: Arc<dyn Embedder>,
    pub pool: VectorPool,
    boot_etag: String,
    generation: i64,
    pending_hits: HashMap<String, (u32, i64)>,
}

impl Drop for MemoryEngine {
    fn drop(&mut self) {
        let _ = self.flush_pending_hits();
    }
}

impl MemoryEngine {
    pub fn open(store: Store, embedder: Arc<dyn Embedder>) -> Result<Self> {
        let generation = store.generation()?;
        let pool =
            VectorPool::load_from_store(&store, embedder.model_fingerprint(), embedder.dim())?;
        let boot_etag = compute_boot_etag(&store, generation)?;
        Ok(Self {
            store,
            embedder,
            pool,
            boot_etag,
            generation,
            pending_hits: HashMap::new(),
        })
    }

    pub fn current_boot_etag(&self) -> String {
        self.boot_etag.clone()
    }

    /// Flush accumulated in-memory ACT-R recall hits to SQLite in a single transaction.
    pub fn flush_pending_hits(&mut self) -> Result<usize> {
        if self.pending_hits.is_empty() {
            return Ok(0);
        }
        let drained = std::mem::take(&mut self.pending_hits);
        match self.store.batch_flush_hits(&drained) {
            Ok(n) => Ok(n),
            Err(e) => {
                // Re-queue on transient error so hits aren't lost
                for (k, (cnt, ts)) in drained {
                    let entry = self.pending_hits.entry(k).or_insert((0, ts));
                    entry.0 = entry.0.saturating_add(cnt);
                    entry.1 = entry.1.max(ts);
                }
                Err(e)
            }
        }
    }

    pub fn refresh_etag(&mut self) -> Result<()> {
        self.generation = self.store.generation()?;
        self.boot_etag = compute_boot_etag(&self.store, self.generation)?;
        Ok(())
    }

    /// Reload in-memory generation, boot ETag, and contiguous f16 VectorPool from disk
    /// (used by IPC `__reload` after out-of-process `distill` or `import-vault`).
    pub fn reload_from_disk(&mut self) -> Result<serde_json::Value> {
        let _ = self.flush_pending_hits();
        self.generation = self.store.generation()?;
        self.pool = VectorPool::load_from_store(
            &self.store,
            self.embedder.model_fingerprint(),
            self.embedder.dim(),
        )?;
        self.boot_etag = compute_boot_etag(&self.store, self.generation)?;
        Ok(serde_json::json!({
            "reloaded": true,
            "etag": self.boot_etag,
            "gen": self.generation,
            "vecs_loaded": self.pool.len(),
            "model": self.embedder.model_fingerprint(),
        }))
    }

    /// Backfill missing active claim vectors (`rebuild_all = false`) or recompute all active
    /// claim vectors (`rebuild_all = true`) using batched ONNX inference.
    pub fn reindex_vectors(&mut self, rebuild_all: bool) -> Result<serde_json::Value> {
        let model_fp = self.embedder.model_fingerprint().to_string();
        let dim = self.embedder.dim();
        if !self.embedder.is_semantic() || dim == 0 {
            return Ok(serde_json::json!({
                "indexed": 0,
                "skipped": 0,
                "vecs_loaded": self.pool.len(),
                "model": model_fp,
                "note": "semantic embeddings disabled"
            }));
        }

        let now = now_unix();
        let rows: Vec<(i64, String, String, ClaimKind, String)> = if rebuild_all {
            let mut stmt = self.store.conn.prepare(
                "SELECT rowid, id, scope, kind, claim FROM claims
                 WHERE invalidated_at IS NULL AND (expires_at IS NULL OR expires_at > ?1)
                 ORDER BY rowid ASC",
            )?;
            let mapped = stmt.query_map(params![now], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    ClaimKind::from_i64(r.get::<_, i64>(3)?),
                    r.get::<_, String>(4)?,
                ))
            })?;
            mapped.filter_map(|r| r.ok()).collect()
        } else {
            let mut stmt = self.store.conn.prepare(
                "SELECT c.rowid, c.id, c.scope, c.kind, c.claim
                 FROM claims c
                 LEFT JOIN vectors v
                   ON v.claim_id = c.id AND v.model_fp = ?2 AND v.dim = ?3
                 WHERE c.invalidated_at IS NULL
                   AND (c.expires_at IS NULL OR c.expires_at > ?1)
                   AND v.claim_id IS NULL
                 ORDER BY c.rowid ASC",
            )?;
            let mapped = stmt.query_map(params![now, &model_fp, dim as i64], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    ClaimKind::from_i64(r.get::<_, i64>(3)?),
                    r.get::<_, String>(4)?,
                ))
            })?;
            mapped.filter_map(|r| r.ok()).collect()
        };

        let mut indexed = 0usize;
        for chunk in rows.chunks(64) {
            let texts: Vec<String> = chunk.iter().map(|r| r.4.clone()).collect();
            let vecs = self.embedder.encode_passages(&texts)?;
            let tx = self.store.conn.unchecked_transaction()?;
            for ((rowid, id, scope, kind, _), vec) in chunk.iter().zip(vecs.iter()) {
                if vec.len() == dim {
                    let bytes = f32_to_f16_bytes(vec);
                    tx.execute(
                        "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                         VALUES (?1, ?2, ?3, ?4)",
                        params![id, &model_fp, dim as i64, bytes],
                    )?;
                    self.pool
                        .upsert(*rowid, id.clone(), scope.clone(), *kind, vec);
                    indexed += 1;
                }
            }
            tx.commit()?;
        }

        if !rebuild_all {
            self.pool.recalibrate();
        }
        if rebuild_all {
            self.pool = VectorPool::load_from_store(&self.store, &model_fp, dim)?;
        }

        Ok(serde_json::json!({
            "indexed": indexed,
            "rebuild_all": rebuild_all,
            "vecs_loaded": self.pool.len(),
            "model": model_fp,
            "calibration": self.pool.calibration(),
        }))
    }

    /// 1) `mem_boot`: True O(1) ETag short-circuit (0 SQL scans when unchanged).
    pub fn boot(&self, req: BootReq) -> Result<BootResp> {
        if let Some(ref client_etag) = req.etag {
            if client_etag == &self.boot_etag {
                return Ok(BootResp {
                    u: 1,
                    e: self.boot_etag.clone(),
                    uc: Some(true),
                    l0: None,
                    scopes: None,
                    q: None,
                });
            }
        }
        let now = now_unix();
        let l0 = self.store.load_l0_blocks()?;
        let mut scopes = self.store.load_scope_counts(now)?;
        if let Some(ref pref) = req.scope {
            let (clean, strict) = parse_scope_filter(Some(pref), false);
            scopes.retain(|s, _| {
                s == "global" || evaluate_scope_tier(s, clean.as_deref(), strict).is_match()
            });
        }
        let q = self.store.queue_count()?;
        Ok(BootResp {
            u: 1,
            e: self.boot_etag.clone(),
            uc: None,
            l0: Some(l0),
            scopes: Some(scopes),
            q: Some(q),
        })
    }

    /// 2) `mem_recall`: Two-phase FTS5 + SIMD f16 RRF + Dual-Tier scope fusion + ACT-R utility + 1-hop graph + greedy token packer.
    pub fn recall(&mut self, req: RecallReq) -> Result<RecallResp> {
        self.recall_with_precomputed(req, None)
    }

    /// Same as `recall`, accepting an off-lock precomputed query vector from the warm daemon.
    pub fn recall_with_precomputed(
        &mut self,
        req: RecallReq,
        precomputed_qvec: Option<Vec<f32>>,
    ) -> Result<RecallResp> {
        let now = now_unix();
        let budget = req
            .budget
            .unwrap_or(DEFAULT_BUDGET_TOKENS)
            .clamp(50, MAX_BUDGET_TOKENS);
        let hist = req.hist.unwrap_or(false);
        let hop = req.hop.unwrap_or(1).min(1);
        let (scope_filter, strict_scope) =
            parse_scope_filter(req.scope.as_deref(), req.strict_scope.unwrap_or(false));

        let want_explain = req.explain.unwrap_or(false);
        let mut cold_ids: HashSet<String> = HashSet::new();

        // Direct ID lookup fast path (federates to cold archives when `hist = true`; enforces sealed `private:*` guard)
        if let Some(ref ids) = req.ids {
            if !ids.is_empty() {
                let mut claims = Vec::new();
                let mut missing = Vec::new();
                for id in ids {
                    if let Some(c) = self.store.get_claim_by_id(id)? {
                        if evaluate_scope_tier(&c.scope, scope_filter.as_deref(), strict_scope)
                            .is_match()
                        {
                            claims.push(c);
                        }
                    } else if hist {
                        missing.push(id.clone());
                    }
                }
                if hist && !missing.is_empty() {
                    for c in self
                        .store
                        .search_cold_archives(None, Some(&missing), missing.len())?
                    {
                        if evaluate_scope_tier(&c.scope, scope_filter.as_deref(), strict_scope)
                            .is_match()
                        {
                            cold_ids.insert(c.id.clone());
                            claims.push(c);
                        }
                    }
                }
                return self.pack_hits(claims, None, None, &cold_ids, budget, hist, now);
            }
        }

        let raw_query_text = req.q.as_deref().unwrap_or("").trim();
        let query_text = strip_query_wrapper(raw_query_text);
        let superseded = if hist {
            HashSet::new()
        } else {
            self.store.superseded_ids()?
        };

        // Filter-only structured query when no text query is supplied
        if query_text.is_empty() {
            let rowids: Vec<i64> = {
                let mut stmt = self.store.conn.prepare(
                    "SELECT rowid FROM claims
                     WHERE (?1 = 1 OR (invalidated_at IS NULL AND (expires_at IS NULL OR expires_at > ?2)))
                     ORDER BY kind ASC, updated_at DESC
                     LIMIT 200",
                )?;
                stmt.query_map(params![if hist { 1i64 } else { 0i64 }, now], |r| r.get(0))?
                    .filter_map(|r| r.ok())
                    .collect()
            };
            let mut raw_claims = self.store.fetch_claims_by_rowids(&rowids)?;
            if hist {
                let existing_ids: HashSet<String> =
                    raw_claims.iter().map(|c| c.id.clone()).collect();
                for c in self.store.search_cold_archives(None, None, 50)? {
                    if !existing_ids.contains(&c.id) {
                        cold_ids.insert(c.id.clone());
                        raw_claims.push(c);
                    }
                }
            }
            let mut filtered = filter_claims(
                raw_claims,
                &req,
                scope_filter.as_deref(),
                strict_scope,
                &superseded,
                hist,
                now,
            );
            // Primary project scope ranks ahead of global fallback on structured filter-only queries
            let rank_scope = scope_filter.as_deref().or(req.prefer_scope.as_deref());
            if rank_scope.is_some() {
                filtered.sort_by(|a, b| {
                    let ta = evaluate_scope_tier(&a.scope, rank_scope, strict_scope);
                    let tb = evaluate_scope_tier(&b.scope, rank_scope, strict_scope);
                    let rank_of = |t: ScopeTier| match t {
                        ScopeTier::Primary => 0,
                        ScopeTier::GlobalFallback => 1,
                        ScopeTier::Unfiltered => 1,
                        ScopeTier::NoMatch => 2,
                    };
                    rank_of(ta)
                        .cmp(&rank_of(tb))
                        .then_with(|| a.kind.to_i64().cmp(&b.kind.to_i64()))
                        .then_with(|| b.updated_at.cmp(&a.updated_at))
                });
            }
            return self.pack_hits(filtered, None, None, &cold_ids, budget, hist, now);
        }

        // Phase 1: Two-channel weighted rank retrieval WITHOUT fetching claim bodies
        let cal = self.pool.calibration();
        let query_has_cjk = has_cjk_chars(query_text);
        let phase1_sem_floor = if query_has_cjk {
            cal.sem_floor
        } else {
            cal.sem_floor_cross
        };

        let lex_hits = self.store.fts_top_rowids_weighted(query_text, 100)?;
        let sem_hits = if self.embedder.is_semantic() && !self.pool.is_empty() {
            let qvec_opt = match precomputed_qvec {
                Some(v) if !v.is_empty() && query_text == raw_query_text => Some(v),
                _ => self
                    .embedder
                    .encode_query(query_text)
                    .ok()
                    .filter(|v| !v.is_empty()),
            };
            if let Some(qvec) = qvec_opt {
                self.pool
                    .search_top_k_scoped(&qvec, 100, scope_filter.as_deref(), strict_scope)
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let mut lex_rank: HashMap<i64, usize> = HashMap::with_capacity(lex_hits.len());
        let mut sem_info: HashMap<i64, (usize, f32)> = HashMap::with_capacity(sem_hits.len());
        let mut rrf_scores: HashMap<i64, f32> = HashMap::with_capacity(128);

        for (rank, (rowid, _bm25, is_primary)) in lex_hits.iter().enumerate() {
            lex_rank.insert(*rowid, rank + 1);
            let weight = if *is_primary { 1.0 } else { 0.40 };
            *rrf_scores.entry(*rowid).or_default() += weight / (RRF_K + (rank + 1) as f32);
        }
        for (rank, (rowid, _id, cos)) in sem_hits.iter().enumerate() {
            // Semantic-only hits must pass calibrated cosine floor to prevent centroid noise.
            if !lex_rank.contains_key(rowid) && *cos < phase1_sem_floor {
                continue;
            }
            sem_info.insert(*rowid, (rank + 1, *cos));
            let denom = (1.0 - phase1_sem_floor).max(0.08);
            let cos_norm = ((*cos - phase1_sem_floor) / denom).clamp(0.0, 1.0);
            let sem_weight = 0.80 + 0.45 * cos_norm;
            *rrf_scores.entry(*rowid).or_default() += sem_weight / (RRF_K + (rank + 1) as f32);
        }

        // Sort candidate rowids by raw RRF and cap to Top-120 before single IN(...) body fetch
        let mut ranked_rowids: Vec<(i64, f32)> = rrf_scores.into_iter().collect();
        ranked_rowids
            .sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked_rowids.truncate(120);

        let fetch_ids: Vec<i64> = ranked_rowids.iter().map(|(r, _)| *r).collect();
        let score_map: HashMap<i64, f32> = ranked_rowids.into_iter().collect();

        let mut raw_claims = self.store.fetch_claims_by_rowids(&fetch_ids)?;
        if hist {
            let existing_ids: HashSet<String> = raw_claims.iter().map(|c| c.id.clone()).collect();
            for c in self
                .store
                .search_cold_archives(Some(query_text), None, 30)?
            {
                if !existing_ids.contains(&c.id) {
                    cold_ids.insert(c.id.clone());
                    raw_claims.push(c);
                }
            }
        }

        let candidates = filter_claims(
            raw_claims,
            &req,
            scope_filter.as_deref(),
            strict_scope,
            &superseded,
            hist,
            now,
        );

        let exact_tokens = extract_exact_code_tokens(query_text);
        let q_prim_terms = extract_primary_query_terms(query_text);
        let q_low = query_text.to_lowercase();
        let is_test_hash = self.embedder.model_fingerprint().starts_with("test-hash:");
        let is_real_semantic = self.embedder.is_semantic() && !is_test_hash;

        // Apply Relevance Gate, kind priority, Dual-Tier scope affinity, term coverage, & capped hit_boost
        let mut filtered: Vec<StoredClaim> = Vec::with_capacity(candidates.len());
        let mut final_scores: HashMap<String, f32> = HashMap::with_capacity(candidates.len());
        let mut explains: HashMap<String, crate::core::RecallExplain> = if want_explain {
            HashMap::with_capacity(candidates.len())
        } else {
            HashMap::new()
        };

        for c in candidates {
            let is_cold = cold_ids.contains(&c.id);
            let claim_low = c.claim.to_lowercase();
            let hay_low = format!(
                "{} {} {}",
                claim_low,
                c.scope.to_lowercase(),
                c.tags.join(" ").to_lowercase()
            );
            let ident_boost =
                if (!q_low.is_empty() && q_low.chars().count() >= 3 && claim_low.contains(&q_low))
                    || exact_tokens.iter().any(|t| hay_low.contains(t.as_str()))
                {
                    1.25
                } else {
                    1.0
                };

            let matched_prim = q_prim_terms
                .iter()
                .filter(|t| hay_low.contains(t.as_str()))
                .count();
            let cov = if q_prim_terms.is_empty() {
                1.0
            } else {
                matched_prim as f32 / (q_prim_terms.len() as f32)
            };

            let cos_opt = sem_info.get(&c.rowid).map(|(_, cs)| *cs);
            if !is_cold {
                if is_real_semantic {
                    let claim_has_cjk = has_cjk_chars(&c.claim);
                    let eff_floor = if query_has_cjk == claim_has_cjk {
                        cal.sem_floor
                    } else {
                        cal.sem_floor_cross
                    };
                    let passes_gate = ident_boost > 1.0
                        || cos_opt.map(|cs| cs >= eff_floor).unwrap_or(false)
                        || (q_prim_terms.len() == 1 && matched_prim == 1)
                        || (matched_prim >= 2
                            && (cov >= 0.40
                                || cos_opt.map(|cs| cs >= eff_floor - 0.10).unwrap_or(true)))
                        || (matched_prim == 1
                            && cos_opt.map(|cs| cs >= eff_floor - 0.06).unwrap_or(false));
                    if !passes_gate {
                        continue;
                    }
                } else if !is_test_hash
                    && q_prim_terms.len() >= 3
                    && matched_prim <= 1
                    && ident_boost <= 1.0
                {
                    continue;
                }
            }

            let base = if is_cold {
                0.012
            } else {
                score_map.get(&c.rowid).copied().unwrap_or(0.0)
            };
            let age_days = ((now - c.updated_at).max(0) as f32) / 86_400.0;
            let pending_extra = self
                .pending_hits
                .get(&c.id)
                .map(|(n, _)| *n as i64)
                .unwrap_or(0);
            // Gentle tie-break boost capped at <= 1.05 to avoid runaway popularity feedback loops.
            let hit_boost =
                (1.0 + 0.015 * (1.0 + (c.hit_count + pending_extra) as f32).ln()).min(1.05);
            let decay = if c.kind.immune_to_decay() {
                1.0
            } else {
                (1.0 - 0.002 * age_days).clamp(0.65, 1.0)
            };
            let tier_boost = if scope_filter.is_some() {
                evaluate_scope_tier(&c.scope, scope_filter.as_deref(), strict_scope).boost()
            } else if let Some(ref pref) = req.prefer_scope {
                match evaluate_scope_tier(&c.scope, Some(pref.as_str()), false) {
                    ScopeTier::Primary => 1.35,
                    ScopeTier::GlobalFallback => 1.10,
                    ScopeTier::Unfiltered => 1.0,
                    ScopeTier::NoMatch => 0.85,
                }
            } else {
                1.0
            };
            let path_boost = path_tag_boost(&c.tags, query_text, req.files.as_deref());
            let cov_boost = 0.80 + 0.40 * cov;
            let kind_boost = c.kind.retrieval_boost();
            let sc = base
                * kind_boost
                * tier_boost
                * path_boost
                * ident_boost
                * cov_boost
                * hit_boost
                * decay
                * c.confidence.clamp(0.2, 1.0);
            final_scores.insert(c.id.clone(), sc);

            if want_explain {
                let (sr, cos) = sem_info
                    .get(&c.rowid)
                    .map(|(r, cs)| (Some(*r), Some((*cs * 1000.0).round() / 1000.0)))
                    .unwrap_or((None, None));
                explains.insert(
                    c.id.clone(),
                    crate::core::RecallExplain {
                        lex_rank: lex_rank.get(&c.rowid).copied(),
                        sem_rank: sr,
                        cos,
                        ident_boost,
                        tier_boost,
                        path_boost,
                        hit_boost: (hit_boost * 1000.0).round() / 1000.0,
                        decay: (decay * 1000.0).round() / 1000.0,
                        kind_boost,
                        cold: if is_cold { Some(true) } else { None },
                    },
                );
            }
            filtered.push(c);
        }

        filtered.sort_unstable_by(|a, b| {
            let sa = final_scores.get(&a.id).copied().unwrap_or(0.0);
            let sb = final_scores.get(&b.id).copied().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Relative tail cutoff: drop low-confidence trailing hits below 38% of Top-1 score.
        if is_real_semantic
            && let Some(first) = filtered.first()
            && let Some(&top_sc) = final_scores.get(&first.id)
            && top_sc > 0.0
        {
            let min_keep = top_sc * 0.38;
            filtered.retain(|c| {
                cold_ids.contains(&c.id)
                    || final_scores.get(&c.id).copied().unwrap_or(0.0) >= min_keep
            });
        }

        // Optional 1-hop graph expansion (`depends_on` / `relates_to`) from Top-5 seeds
        if hop > 0 && !filtered.is_empty() {
            let seeds: Vec<String> = filtered.iter().take(5).map(|c| c.id.clone()).collect();
            let existing: HashSet<String> = filtered.iter().map(|c| c.id.clone()).collect();
            let neighbor_rowids = self.store.load_1hop_neighbor_rowids(&seeds, 10)?;
            if !neighbor_rowids.is_empty() {
                let neighbors = filter_claims(
                    self.store.fetch_claims_by_rowids(&neighbor_rowids)?,
                    &req,
                    scope_filter.as_deref(),
                    strict_scope,
                    &superseded,
                    hist,
                    now,
                );
                for n in neighbors {
                    if !existing.contains(&n.id) {
                        final_scores.insert(n.id.clone(), 0.005);
                        filtered.push(n);
                    }
                }
            }
        }

        let explain_ref = if want_explain { Some(&explains) } else { None };
        self.pack_hits(
            filtered,
            Some(&final_scores),
            explain_ref,
            &cold_ids,
            budget,
            hist,
            now,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_hits(
        &mut self,
        candidates: Vec<StoredClaim>,
        scores: Option<&HashMap<String, f32>>,
        explains: Option<&HashMap<String, crate::core::RecallExplain>>,
        cold_ids: &HashSet<String>,
        budget: u32,
        hist: bool,
        now: i64,
    ) -> Result<RecallResp> {
        let mut packed = Vec::new();
        let mut used_tokens = 0u32;
        let mut more = false;

        for c in candidates {
            let cost = c.token_est.saturating_add(16); // small JSON framing budget per hit
            if !packed.is_empty() && used_tokens + cost > budget {
                more = true;
                break;
            }
            used_tokens += cost;
            packed.push(c);
        }

        let ids: Vec<String> = packed.iter().map(|c| c.id.clone()).collect();
        let mut edges_map = self.store.load_edges_for_ids(&ids)?;
        let mut doc_parents = self.store.load_doc_parents_for_ids(&ids)?;

        // Accumulate ACT-R hit_count in memory (flushed in one transaction periodically & on shutdown)
        // so hot-path recall stays 100% read-only with zero SQLite write amplification.
        for id in &ids {
            if !cold_ids.contains(id) {
                let entry = self.pending_hits.entry(id.clone()).or_insert((0, now));
                entry.0 = entry.0.saturating_add(1);
                entry.1 = entry.1.max(now);
            }
        }

        let hits = packed
            .into_iter()
            .map(|c| {
                let sc = scores
                    .and_then(|m| m.get(&c.id).copied())
                    .map(|v| (v * 10_000.0).round() / 10_000.0);
                let rel = edges_map.remove(&c.id).unwrap_or_default();
                let toc = doc_parents
                    .remove(&c.id)
                    .map(|(pid, pclaim)| format!("{pclaim} ({pid})"));
                let is_cold = cold_ids.contains(&c.id);
                let ex = explains.and_then(|m| m.get(&c.id).cloned());
                RecallHit {
                    i: c.id,
                    v: c.version,
                    k: c.kind,
                    s: c.scope,
                    t: c.updated_at,
                    c: c.claim,
                    g: c.tags,
                    rel,
                    sc,
                    inv: if hist { c.invalidated_at } else { None },
                    cold: if is_cold { Some(true) } else { None },
                    ex,
                    toc,
                }
            })
            .collect();

        Ok(RecallResp {
            u: 1,
            tk: used_tokens,
            h: hits,
            more: if more { Some(true) } else { None },
        })
    }

    /// 3) `mem_commit`: Single-transaction atomic batch writes with real-time near-dup gate.
    pub fn commit(&mut self, req: CommitReq, agent: &str) -> Result<CommitResp> {
        self.commit_with_precomputed(req, agent, None)
    }

    /// Batch-embed all text ops for a `CommitReq` outside the engine lock.
    pub fn precompute_commit_vecs(
        embedder: &dyn Embedder,
        req: &CommitReq,
    ) -> Vec<Option<Vec<f32>>> {
        let mut out = vec![None; req.ops.len()];
        if !embedder.is_semantic() {
            return out;
        }
        let mut indices = Vec::new();
        let mut texts = Vec::new();
        for (idx, op) in req.ops.iter().enumerate() {
            let maybe_text = match op {
                CommitOp::Add { c, .. } => Some(c.as_str()),
                CommitOp::Set { c: Some(text), .. } => Some(text.as_str()),
                _ => None,
            };
            if let Some(t) = maybe_text {
                indices.push(idx);
                texts.push(t.to_string());
            }
        }
        if !texts.is_empty() {
            if let Ok(vecs) = embedder.encode_passages(&texts) {
                for (idx, v) in indices.into_iter().zip(vecs) {
                    out[idx] = Some(v);
                }
            }
        }
        out
    }

    pub fn commit_with_precomputed(
        &mut self,
        req: CommitReq,
        agent: &str,
        precomputed: Option<Vec<Option<Vec<f32>>>>,
    ) -> Result<CommitResp> {
        if req.ops.is_empty() {
            return Err(MemoryError::InvalidArgs("ops must not be empty".into()));
        }
        let now = now_unix();
        let mut results = Vec::with_capacity(req.ops.len());
        let mut warnings = Vec::new();

        // Batch-precompute embeddings before opening SQLite write transaction so ONNX never holds DB lock.
        let precomputed_vecs = match precomputed {
            Some(v) if v.len() == req.ops.len() => v,
            _ => Self::precompute_commit_vecs(self.embedder.as_ref(), &req),
        };
        type PreparedDoc = (
            String,
            Vec<(String, ClaimKind, String)>,
            Option<Vec<f32>>,
            Vec<Option<Vec<f32>>>,
        );
        let mut doc_prepared: HashMap<usize, PreparedDoc> = HashMap::new();
        for (idx, op) in req.ops.iter().enumerate() {
            if let CommitOp::Doc {
                slug, title, body, ..
            } = op
            {
                let (parent_summary, sections) =
                    split_doc_into_sections(slug.trim(), title.trim(), body.trim());
                let (pvec, svecs) = if self.embedder.is_semantic() {
                    let mut all_texts = Vec::with_capacity(1 + sections.len());
                    all_texts.push(parent_summary.clone());
                    for (_, _, stext) in &sections {
                        all_texts.push(stext.clone());
                    }
                    match self.embedder.encode_passages(&all_texts) {
                        Ok(mut vs) if vs.len() == all_texts.len() => {
                            let rest = vs.split_off(1);
                            (vs.into_iter().next(), rest.into_iter().map(Some).collect())
                        }
                        _ => (None, vec![None; sections.len()]),
                    }
                } else {
                    (None, vec![None; sections.len()])
                };
                doc_prepared.insert(idx, (parent_summary, sections, pvec, svecs));
            }
        }
        let warn_cos_floor = self.pool.calibration().warn_floor;
        let has_non_episode = req
            .ops
            .iter()
            .any(|op| !matches!(op, CommitOp::Episode { .. }));

        // Track pool mutations to apply ONLY after SQLite transaction commits cleanly.
        enum PoolDelta {
            Upsert(i64, String, String, ClaimKind, Vec<f32>),
            Remove(String),
        }
        let mut pool_deltas: Vec<PoolDelta> = Vec::new();
        let mut cold_restores: Vec<String> = Vec::new();

        {
            let tx = self.store.conn.transaction()?;
            let mut archive_entries: Vec<serde_json::Value> = Vec::new();
            let batch_id = gen_batch_id();

            for (idx, op) in req.ops.iter().enumerate() {
                match op {
                    CommitOp::Add {
                        k,
                        s,
                        c,
                        tags,
                        sup,
                        dep,
                        rel,
                        ttl_s,
                        conf,
                    } => {
                        let scope = s.trim();
                        let text = c.trim();
                        if scope.is_empty() || text.is_empty() {
                            return Err(MemoryError::InvalidArgs(
                                "add requires non-empty scope `s` and claim `c`".into(),
                            ));
                        }
                        let ver = short_version(text);
                        let vec_opt = precomputed_vecs[idx].as_ref();

                        // Gate 1A: Exact content version match in same active scope -> idempotent merge
                        let exact_existing: Option<(String, String)> = tx
                            .query_row(
                                "SELECT id, version FROM claims
                                 WHERE scope = ?1 AND version = ?2 AND invalidated_at IS NULL
                                 LIMIT 1",
                                params![scope, ver],
                                |r| Ok((r.get(0)?, r.get(1)?)),
                            )
                            .optional()?;

                        if let Some((eid, ever)) = exact_existing {
                            tx.execute(
                                "UPDATE claims SET updated_at = ?1, confidence = MAX(confidence, ?2) WHERE id = ?3",
                                params![now, conf.unwrap_or(1.0), eid],
                            )?;
                            Store::append_audit_in_tx(&tx, agent, "add_dedup", &eid, true, None)?;
                            results.push(CommitItemResult {
                                op: "add".into(),
                                i: eid,
                                v: ever,
                                dedup: Some(true),
                                batch: None,
                            });
                            continue;
                        }

                        // Gate 1B: Real-time vector cosine dedup (>=0.94) & conflict warning (0.86..0.94)
                        if let Some(vec) = vec_opt {
                            let neighbors = self.pool.nearest_in_scope(vec, scope, 3);
                            if let Some((near_id, cos)) = neighbors.first() {
                                if *cos >= DEDUP_COS_THRESHOLD && !sup.contains(near_id) {
                                    tx.execute(
                                        "UPDATE claims SET updated_at = ?1, confidence = MAX(confidence, ?2) WHERE id = ?3",
                                        params![now, conf.unwrap_or(1.0), near_id],
                                    )?;
                                    let ever: String = tx
                                        .query_row(
                                            "SELECT version FROM claims WHERE id = ?1",
                                            params![near_id],
                                            |r| r.get(0),
                                        )
                                        .unwrap_or_else(|_| ver.clone());
                                    Store::append_audit_in_tx(
                                        &tx,
                                        agent,
                                        "add_sem_dedup",
                                        near_id,
                                        true,
                                        None,
                                    )?;
                                    results.push(CommitItemResult {
                                        op: "add".into(),
                                        i: near_id.clone(),
                                        v: ever,
                                        dedup: Some(true),
                                        batch: None,
                                    });
                                    continue;
                                }
                            }
                            let new_id_preview_idx = results.len();
                            for (near_id, cos) in neighbors {
                                if cos >= warn_cos_floor && !sup.contains(&near_id) {
                                    let near_c: String = tx
                                        .query_row(
                                            "SELECT claim FROM claims WHERE id = ?1",
                                            params![near_id],
                                            |r| r.get(0),
                                        )
                                        .unwrap_or_default();
                                    warnings.push((new_id_preview_idx, near_id, cos, near_c));
                                }
                            }
                        }

                        let id = gen_claim_id();
                        let tags_csv = tags
                            .iter()
                            .map(|t| t.trim())
                            .filter(|t| !t.is_empty())
                            .collect::<Vec<_>>()
                            .join(",");
                        let tok = estimate_tokens(text) as i64;
                        let expires_at = ttl_s.map(|sec| now + sec.max(1));
                        let confidence = conf.unwrap_or(1.0).clamp(0.1, 1.0);

                        tx.execute(
                            "INSERT INTO claims(
                                id, kind, scope, claim, tags_csv, token_est, confidence,
                                valid_from, expires_at, invalidated_at, version, hit_count,
                                last_hit_at, created_at, updated_at
                            ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,NULL,?10,0,NULL,?8,?8)",
                            params![
                                id,
                                k.to_i64(),
                                scope,
                                text,
                                tags_csv,
                                tok,
                                confidence,
                                now,
                                expires_at,
                                ver
                            ],
                        )?;
                        let rowid = tx.last_insert_rowid();
                        Store::insert_fts_row(&tx, rowid, text, scope, &tags_csv)?;

                        if let Some(vec) = vec_opt {
                            let bytes = f32_to_f16_bytes(vec);
                            tx.execute(
                                "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                                 VALUES(?1, ?2, ?3, ?4)",
                                params![
                                    id,
                                    self.embedder.model_fingerprint(),
                                    vec.len() as i64,
                                    bytes
                                ],
                            )?;
                            pool_deltas.push(PoolDelta::Upsert(
                                rowid,
                                id.clone(),
                                scope.to_string(),
                                *k,
                                vec.clone(),
                            ));
                        }

                        // Graph edges & atomic bi-temporal supersession
                        for target in sup {
                            tx.execute(
                                "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                params![id, EdgeRel::Supersedes.to_i64(), target, now],
                            )?;
                            tx.execute(
                                "UPDATE claims SET invalidated_at = ?1, updated_at = ?1
                                 WHERE id = ?2 AND invalidated_at IS NULL",
                                params![now, target],
                            )?;
                            pool_deltas.push(PoolDelta::Remove(target.clone()));
                        }
                        for target in dep {
                            tx.execute(
                                "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                params![id, EdgeRel::DependsOn.to_i64(), target, now],
                            )?;
                        }
                        for target in rel {
                            if let Some(con_id) = target.strip_prefix("con:") {
                                tx.execute(
                                    "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                    params![id, EdgeRel::Contradicts.to_i64(), con_id, now],
                                )?;
                            } else {
                                tx.execute(
                                    "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                    params![id, EdgeRel::RelatesTo.to_i64(), target, now],
                                )?;
                            }
                        }

                        Store::append_audit_in_tx(&tx, agent, "add", &id, true, None)?;
                        results.push(CommitItemResult {
                            op: "add".into(),
                            i: id,
                            v: ver,
                            dedup: None,
                            batch: None,
                        });
                    }
                    CommitOp::Set {
                        i,
                        v,
                        c,
                        k,
                        s,
                        tags,
                        conf,
                    } => {
                        let existing: StoredClaim = tx
                            .query_row(
                                "SELECT rowid, id, kind, scope, claim, tags_csv, token_est, confidence,
                                        valid_from, expires_at, invalidated_at, version, hit_count,
                                        last_hit_at, created_at, updated_at
                                 FROM claims WHERE id = ?1",
                                params![i],
                                |r| {
                                    let tags_csv: String = r.get(5)?;
                                    Ok(StoredClaim {
                                        rowid: r.get(0)?,
                                        id: r.get(1)?,
                                        kind: crate::core::ClaimKind::from_i64(r.get(2)?),
                                        scope: r.get(3)?,
                                        claim: r.get(4)?,
                                        tags: tags_csv
                                            .split(',')
                                            .filter(|x| !x.is_empty())
                                            .map(ToString::to_string)
                                            .collect(),
                                        token_est: r.get::<_, i64>(6)? as u32,
                                        confidence: r.get::<_, f64>(7)? as f32,
                                        valid_from: r.get(8)?,
                                        expires_at: r.get(9)?,
                                        invalidated_at: r.get(10)?,
                                        version: r.get(11)?,
                                        hit_count: r.get(12)?,
                                        last_hit_at: r.get(13)?,
                                        created_at: r.get(14)?,
                                        updated_at: r.get(15)?,
                                    })
                                },
                            )
                            .optional()?
                            .ok_or_else(|| MemoryError::NotFound(i.clone()))?;

                        if existing.version != v.trim() {
                            return Err(MemoryError::VersionConflict {
                                id: i.clone(),
                                expected: v.clone(),
                                actual: existing.version,
                            });
                        }

                        let old_tags_csv = existing.tags.join(",");
                        let new_claim = c
                            .as_deref()
                            .map(str::trim)
                            .unwrap_or(&existing.claim)
                            .to_string();
                        let new_kind = k.unwrap_or(existing.kind);
                        let new_scope = s
                            .as_deref()
                            .map(str::trim)
                            .unwrap_or(&existing.scope)
                            .to_string();
                        let new_tags_csv = tags
                            .as_ref()
                            .map(|ts| {
                                ts.iter()
                                    .map(|t| t.trim())
                                    .filter(|t| !t.is_empty())
                                    .collect::<Vec<_>>()
                                    .join(",")
                            })
                            .unwrap_or_else(|| old_tags_csv.clone());
                        let new_conf = conf.unwrap_or(existing.confidence).clamp(0.1, 1.0);
                        let new_ver = short_version(&new_claim);
                        let new_tok = estimate_tokens(&new_claim) as i64;

                        Store::delete_fts_row(
                            &tx,
                            existing.rowid,
                            &existing.claim,
                            &existing.scope,
                            &old_tags_csv,
                        )?;
                        tx.execute(
                            "UPDATE claims
                             SET kind = ?1, scope = ?2, claim = ?3, tags_csv = ?4,
                                 token_est = ?5, confidence = ?6, version = ?7, updated_at = ?8
                             WHERE id = ?9",
                            params![
                                new_kind.to_i64(),
                                new_scope,
                                new_claim,
                                new_tags_csv,
                                new_tok,
                                new_conf,
                                new_ver,
                                now,
                                i
                            ],
                        )?;
                        Store::insert_fts_row(
                            &tx,
                            existing.rowid,
                            &new_claim,
                            &new_scope,
                            &new_tags_csv,
                        )?;

                        if let Some(vec) = precomputed_vecs[idx].as_ref() {
                            let bytes = f32_to_f16_bytes(vec);
                            tx.execute(
                                "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                                 VALUES(?1, ?2, ?3, ?4)",
                                params![
                                    i,
                                    self.embedder.model_fingerprint(),
                                    vec.len() as i64,
                                    bytes
                                ],
                            )?;
                            pool_deltas.push(PoolDelta::Upsert(
                                existing.rowid,
                                i.clone(),
                                new_scope,
                                new_kind,
                                vec.clone(),
                            ));
                        }

                        Store::append_audit_in_tx(&tx, agent, "set", i, true, None)?;
                        results.push(CommitItemResult {
                            op: "set".into(),
                            i: i.clone(),
                            v: new_ver,
                            dedup: None,
                            batch: None,
                        });
                    }
                    CommitOp::Inval { i, v, reason } => {
                        let actual_v: String = tx
                            .query_row(
                                "SELECT version FROM claims WHERE id = ?1",
                                params![i],
                                |r| r.get(0),
                            )
                            .optional()?
                            .ok_or_else(|| MemoryError::NotFound(i.clone()))?;
                        if actual_v != v.trim() {
                            return Err(MemoryError::VersionConflict {
                                id: i.clone(),
                                expected: v.clone(),
                                actual: actual_v,
                            });
                        }
                        tx.execute(
                            "UPDATE claims SET invalidated_at = ?1, updated_at = ?1 WHERE id = ?2",
                            params![now, i],
                        )?;
                        pool_deltas.push(PoolDelta::Remove(i.clone()));
                        archive_entries.push(serde_json::json!({
                            "id": i,
                            "v": actual_v,
                            "reason": reason.as_deref().unwrap_or("inval")
                        }));
                        Store::append_audit_in_tx(&tx, agent, "inval", i, true, None)?;
                        results.push(CommitItemResult {
                            op: "inval".into(),
                            i: i.clone(),
                            v: actual_v,
                            dedup: None,
                            batch: Some(batch_id.clone()),
                        });
                    }
                    CommitOp::Restore { i, batch } => {
                        if let Some(cid) = i {
                            let updated = tx.execute(
                                "UPDATE claims SET invalidated_at = NULL, updated_at = ?1 WHERE id = ?2",
                                params![now, cid],
                            )?;
                            if updated == 0 {
                                cold_restores.push(cid.clone());
                            } else {
                                Store::append_audit_in_tx(&tx, agent, "restore", cid, true, None)?;
                                let ver: String = tx.query_row(
                                    "SELECT version FROM claims WHERE id = ?1",
                                    params![cid],
                                    |r| r.get(0),
                                )?;
                                results.push(CommitItemResult {
                                    op: "restore".into(),
                                    i: cid.clone(),
                                    v: ver,
                                    dedup: None,
                                    batch: None,
                                });
                            }
                        } else if let Some(bid) = batch {
                            let manifest: String = tx
                                .query_row(
                                    "SELECT manifest_json FROM archive_batches WHERE batch_id = ?1",
                                    params![bid],
                                    |r| r.get(0),
                                )
                                .optional()?
                                .ok_or_else(|| MemoryError::NotFound(bid.clone()))?;
                            let items: Vec<serde_json::Value> =
                                serde_json::from_str(&manifest).unwrap_or_default();
                            for item in items {
                                if let Some(cid) = item.get("id").and_then(|x| x.as_str()) {
                                    let updated = tx.execute(
                                        "UPDATE claims SET invalidated_at = NULL, updated_at = ?1 WHERE id = ?2",
                                        params![now, cid],
                                    )?;
                                    if updated == 0 {
                                        cold_restores.push(cid.to_string());
                                    } else {
                                        results.push(CommitItemResult {
                                            op: "restore".into(),
                                            i: cid.to_string(),
                                            v: item
                                                .get("v")
                                                .and_then(|x| x.as_str())
                                                .unwrap_or("")
                                                .to_string(),
                                            dedup: None,
                                            batch: Some(bid.clone()),
                                        });
                                    }
                                }
                            }
                            tx.execute(
                                "UPDATE archive_batches SET state = 'restored' WHERE batch_id = ?1",
                                params![bid],
                            )?;
                            Store::append_audit_in_tx(
                                &tx,
                                agent,
                                "restore_batch",
                                bid,
                                true,
                                None,
                            )?;
                        } else {
                            return Err(MemoryError::InvalidArgs(
                                "restore requires `i` or `batch`".into(),
                            ));
                        }
                    }
                    CommitOp::L0Set { slot, c, v } => {
                        let s = slot.trim();
                        if s.is_empty() {
                            return Err(MemoryError::InvalidArgs("l0 slot required".into()));
                        }
                        let new_v = Store::upsert_l0_in_tx(&tx, s, c.trim(), v.as_deref())?;
                        Store::append_audit_in_tx(&tx, agent, "l0_set", s, true, None)?;
                        results.push(CommitItemResult {
                            op: "l0_set".into(),
                            i: format!("l0:{s}"),
                            v: new_v,
                            dedup: None,
                            batch: None,
                        });
                    }
                    CommitOp::Episode { raw, scope, source } => {
                        let scope_hint = scope
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .unwrap_or("global");
                        let source_ref = source.as_deref().map(str::trim).filter(|s| !s.is_empty());
                        let ver = short_version(raw);

                        if let Some(sref) = source_ref {
                            let existing: Option<String> = tx
                                .query_row(
                                    "SELECT id FROM episodes WHERE source_ref = ?1 LIMIT 1",
                                    params![sref],
                                    |r| r.get(0),
                                )
                                .optional()?;
                            if let Some(eid) = existing {
                                results.push(CommitItemResult {
                                    op: "episode".into(),
                                    i: eid,
                                    v: ver,
                                    dedup: Some(true),
                                    batch: None,
                                });
                                continue;
                            }
                        }

                        let eid = format!("ep_{}", &gen_claim_id()[2..]);
                        tx.execute(
                            "INSERT INTO episodes(id, agent, raw_context, distilled, created_at, scope_hint, source_ref)
                             VALUES(?1, ?2, ?3, 0, ?4, ?5, ?6)",
                            params![eid, agent, raw, now, scope_hint, source_ref],
                        )?;
                        Store::append_audit_in_tx(&tx, agent, "episode", &eid, true, None)?;
                        results.push(CommitItemResult {
                            op: "episode".into(),
                            i: eid,
                            v: ver,
                            dedup: None,
                            batch: None,
                        });
                    }
                    CommitOp::Doc {
                        slug,
                        s,
                        title: _,
                        body,
                        tags,
                        expected_v,
                        sup,
                    } => {
                        let clean_slug = slug.trim();
                        let scope = s.trim();
                        let clean_body = body.trim();
                        if clean_slug.is_empty() || scope.is_empty() || clean_body.is_empty() {
                            return Err(MemoryError::InvalidArgs(
                                "doc requires non-empty `slug`, scope `s`, and `body`".into(),
                            ));
                        }
                        let doc_ver = short_version(clean_body);
                        let doc_tag = format!("doc:{clean_slug}");
                        let like_pat = format!("%,{doc_tag},%");

                        let existing_doc: Option<(String, String)> = tx
                            .query_row(
                                "SELECT id, version FROM claims
                                 WHERE scope = ?1 AND kind = 6 AND invalidated_at IS NULL
                                   AND (',' || tags_csv || ',') LIKE ?2
                                 LIMIT 1",
                                params![scope, like_pat],
                                |r| Ok((r.get(0)?, r.get(1)?)),
                            )
                            .optional()?;

                        let mut sup_targets: Vec<String> = sup.clone();
                        if let Some((old_doc_id, old_ver)) = existing_doc {
                            if let Some(ev) = expected_v
                                .as_deref()
                                .map(str::trim)
                                .filter(|x| !x.is_empty())
                                && old_ver != ev
                            {
                                return Err(MemoryError::VersionConflict {
                                    id: old_doc_id,
                                    expected: ev.to_string(),
                                    actual: old_ver,
                                });
                            }
                            if old_ver == doc_ver && sup.is_empty() {
                                tx.execute(
                                    "UPDATE claims SET updated_at = ?1 WHERE id = ?2",
                                    params![now, old_doc_id],
                                )?;
                                Store::append_audit_in_tx(
                                    &tx,
                                    agent,
                                    "doc_dedup",
                                    &old_doc_id,
                                    true,
                                    None,
                                )?;
                                results.push(CommitItemResult {
                                    op: "doc".into(),
                                    i: old_doc_id,
                                    v: old_ver,
                                    dedup: Some(true),
                                    batch: None,
                                });
                                continue;
                            }
                            sup_targets.push(old_doc_id.clone());
                            let mut child_stmt = tx.prepare(
                                "SELECT dst_id FROM edges WHERE src_id = ?1 AND rel = 6",
                            )?;
                            for crow in child_stmt
                                .query_map(params![old_doc_id], |r| r.get::<_, String>(0))?
                            {
                                sup_targets.push(crow?);
                            }
                        }

                        let (parent_summary, sections, pvec_opt, svecs) =
                            doc_prepared.remove(&idx).unwrap_or_else(|| {
                                let (ps, secs) =
                                    split_doc_into_sections(clean_slug, clean_slug, clean_body);
                                let n = secs.len();
                                (ps, secs, None, vec![None; n])
                            });

                        let mut all_tags: Vec<String> = vec![doc_tag];
                        for t in tags {
                            let clean_t = t.trim();
                            if !clean_t.is_empty()
                                && !all_tags.iter().any(|et| et.eq_ignore_ascii_case(clean_t))
                            {
                                all_tags.push(clean_t.to_string());
                            }
                        }
                        let tags_csv = all_tags.join(",");
                        let doc_id = gen_claim_id();
                        let ptok = estimate_tokens(&parent_summary) as i64;

                        tx.execute(
                            "INSERT INTO claims(
                                id, kind, scope, claim, tags_csv, token_est, confidence,
                                valid_from, expires_at, invalidated_at, version, hit_count,
                                last_hit_at, created_at, updated_at
                            ) VALUES(?1,?2,?3,?4,?5,?6,1.0,?7,NULL,NULL,?8,0,NULL,?7,?7)",
                            params![
                                doc_id,
                                ClaimKind::Doc.to_i64(),
                                scope,
                                parent_summary,
                                tags_csv,
                                ptok,
                                now,
                                doc_ver
                            ],
                        )?;
                        let doc_rowid = tx.last_insert_rowid();
                        Store::insert_fts_row(&tx, doc_rowid, &parent_summary, scope, &tags_csv)?;
                        if let Some(pvec) = pvec_opt {
                            let bytes = f32_to_f16_bytes(&pvec);
                            tx.execute(
                                "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                                 VALUES(?1, ?2, ?3, ?4)",
                                params![
                                    doc_id,
                                    self.embedder.model_fingerprint(),
                                    pvec.len() as i64,
                                    bytes
                                ],
                            )?;
                            pool_deltas.push(PoolDelta::Upsert(
                                doc_rowid,
                                doc_id.clone(),
                                scope.to_string(),
                                ClaimKind::Doc,
                                pvec,
                            ));
                        }

                        // Supersede prior doc, prior sections, and explicit legacy claim IDs
                        let mut seen_sup = HashSet::new();
                        for target in sup_targets {
                            if !seen_sup.insert(target.clone()) {
                                continue;
                            }
                            tx.execute(
                                "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                params![doc_id, EdgeRel::Supersedes.to_i64(), target, now],
                            )?;
                            tx.execute(
                                "UPDATE claims SET invalidated_at = ?1, updated_at = ?1
                                 WHERE id = ?2 AND invalidated_at IS NULL",
                                params![now, target],
                            )?;
                            pool_deltas.push(PoolDelta::Remove(target));
                        }

                        // Insert child section claims linked via `HasSection`
                        for ((_sec_heading, sec_kind, sec_text), svec_opt) in
                            sections.into_iter().zip(svecs)
                        {
                            let sec_id = gen_claim_id();
                            let sec_ver = short_version(&sec_text);
                            let sec_tok = estimate_tokens(&sec_text) as i64;
                            tx.execute(
                                "INSERT INTO claims(
                                    id, kind, scope, claim, tags_csv, token_est, confidence,
                                    valid_from, expires_at, invalidated_at, version, hit_count,
                                    last_hit_at, created_at, updated_at
                                ) VALUES(?1,?2,?3,?4,?5,?6,0.98,?7,NULL,NULL,?8,0,NULL,?7,?7)",
                                params![
                                    sec_id,
                                    sec_kind.to_i64(),
                                    scope,
                                    sec_text,
                                    tags_csv,
                                    sec_tok,
                                    now,
                                    sec_ver
                                ],
                            )?;
                            let sec_rowid = tx.last_insert_rowid();
                            Store::insert_fts_row(&tx, sec_rowid, &sec_text, scope, &tags_csv)?;
                            tx.execute(
                                "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                params![doc_id, EdgeRel::HasSection.to_i64(), sec_id, now],
                            )?;
                            if let Some(svec) = svec_opt {
                                let bytes = f32_to_f16_bytes(&svec);
                                tx.execute(
                                    "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                                     VALUES(?1, ?2, ?3, ?4)",
                                    params![
                                        sec_id,
                                        self.embedder.model_fingerprint(),
                                        svec.len() as i64,
                                        bytes
                                    ],
                                )?;
                                pool_deltas.push(PoolDelta::Upsert(
                                    sec_rowid,
                                    sec_id,
                                    scope.to_string(),
                                    sec_kind,
                                    svec,
                                ));
                            }
                        }

                        Store::append_audit_in_tx(&tx, agent, "doc_upsert", &doc_id, true, None)?;
                        results.push(CommitItemResult {
                            op: "doc".into(),
                            i: doc_id,
                            v: doc_ver,
                            dedup: None,
                            batch: None,
                        });
                    }
                }
            }

            if !archive_entries.is_empty() {
                tx.execute(
                    "INSERT INTO archive_batches(batch_id, state, manifest_json, created_at)
                     VALUES(?1, 'complete', ?2, ?3)",
                    params![
                        batch_id,
                        serde_json::to_string(&archive_entries).unwrap_or_else(|_| "[]".into()),
                        now
                    ],
                )?;
            }

            Store::bump_generation(&tx)?;
            tx.commit()?;
        }

        // Apply post-commit in-memory vector pool deltas
        let had_pool_changes = !pool_deltas.is_empty();
        for delta in pool_deltas {
            match delta {
                PoolDelta::Upsert(rowid, id, scope, kind, vec) => {
                    self.pool.upsert(rowid, id, scope, kind, &vec);
                }
                PoolDelta::Remove(id) => self.pool.remove(&id),
            }
        }
        if had_pool_changes && self.pool.calibration().pairs_sampled == 0 && self.pool.len() >= 8 {
            self.pool.recalibrate();
        }

        // Handle any cold-archive restores after primary transaction committed
        for cid in cold_restores {
            if let Some(restored) = self.store.restore_from_cold(&cid, agent)? {
                if self.embedder.is_semantic() {
                    if let Ok(vec) = self.embedder.encode_passage(&restored.claim) {
                        let bytes = f32_to_f16_bytes(&vec);
                        let _ = self.store.conn.execute(
                            "INSERT OR REPLACE INTO vectors(claim_id, model_fp, dim, vec_f16)
                             VALUES(?1, ?2, ?3, ?4)",
                            params![
                                restored.id,
                                self.embedder.model_fingerprint(),
                                vec.len() as i64,
                                bytes
                            ],
                        );
                        self.pool.upsert(
                            restored.rowid,
                            restored.id.clone(),
                            restored.scope,
                            restored.kind,
                            &vec,
                        );
                    }
                }
                results.push(CommitItemResult {
                    op: "restore".into(),
                    i: restored.id,
                    v: restored.version,
                    dedup: None,
                    batch: None,
                });
            }
        }

        self.refresh_etag()?;

        if has_non_episode {
            let cfg = crate::config::load_config(&self.store.data_dir);
            let export_dir = cfg.backup.export_dir.trim();
            if !export_dir.is_empty() {
                let _ = crate::backup::sync_markdown_export(&self.store, Path::new(export_dir));
            }
        }

        let warn_out = warnings
            .into_iter()
            .filter_map(|(ridx, near_id, cos, near_c)| {
                results.get(ridx).map(|r| NearDupWarning {
                    new_id: r.i.clone(),
                    near_id,
                    cos: (cos * 1000.0).round() / 1000.0,
                    near_c,
                })
            })
            .collect();

        Ok(CommitResp {
            ok: true,
            e: self.boot_etag.clone(),
            res: results,
            warn: warn_out,
        })
    }

    /// 4) `mem_ops`: Diagnostics, queue listing, archive batches, audit verify, and nightly GC.
    pub fn ops(&mut self, req: OpsReq, agent: &str) -> Result<OpsResp> {
        let data = match req.act {
            OpsAction::Status => {
                let now = now_unix();
                let active: i64 = self.store.conn.query_row(
                    "SELECT COUNT(*) FROM claims WHERE invalidated_at IS NULL AND (expires_at IS NULL OR expires_at > ?1)",
                    params![now],
                    |r| r.get(0),
                )?;
                let inval: i64 = self.store.conn.query_row(
                    "SELECT COUNT(*) FROM claims WHERE invalidated_at IS NOT NULL",
                    [],
                    |r| r.get(0),
                )?;
                let edges: i64 =
                    self.store
                        .conn
                        .query_row("SELECT COUNT(*) FROM edges", [], |r| r.get(0))?;
                let db_bytes = std::fs::metadata(&self.store.db_path)
                    .map(|m| m.len())
                    .unwrap_or(0);
                serde_json::json!({
                    "version": VERSION,
                    "build_id": BUILD_ID,
                    "etag": self.boot_etag,
                    "gen": self.generation,
                    "active": active,
                    "inval_hot": inval,
                    "edges": edges,
                    "vecs_loaded": self.pool.len(),
                    "model": self.embedder.model_fingerprint(),
                    "simd": crate::search::simd_backend_name(),
                    "db_bytes": db_bytes,
                    "queue": self.store.queue_count()?,
                    "calibration": self.pool.calibration(),
                })
            }
            OpsAction::Queue => {
                let mut stmt = self.store.conn.prepare(
                    "SELECT id, agent, scope_hint, source_ref, substr(raw_context, 1, 160), created_at
                     FROM episodes WHERE distilled = 0 ORDER BY created_at ASC LIMIT 50",
                )?;
                let eps: Vec<serde_json::Value> = stmt
                    .query_map([], |r| {
                        Ok(serde_json::json!({
                            "id": r.get::<_, String>(0)?,
                            "agent": r.get::<_, String>(1)?,
                            "scope": r.get::<_, String>(2)?,
                            "source": r.get::<_, Option<String>>(3)?,
                            "preview": r.get::<_, String>(4)?,
                            "at": r.get::<_, i64>(5)?
                        }))
                    })?
                    .filter_map(|r| r.ok())
                    .collect();
                serde_json::json!({ "undistilled_episodes": eps })
            }
            OpsAction::Batches => {
                let mut stmt = self.store.conn.prepare(
                    "SELECT batch_id, state, created_at, manifest_json
                     FROM archive_batches ORDER BY created_at DESC LIMIT 30",
                )?;
                let batches: Vec<serde_json::Value> = stmt
                    .query_map([], |r| {
                        let m: String = r.get(3)?;
                        let items: Vec<serde_json::Value> =
                            serde_json::from_str(&m).unwrap_or_default();
                        Ok(serde_json::json!({
                            "batch": r.get::<_, String>(0)?,
                            "state": r.get::<_, String>(1)?,
                            "at": r.get::<_, i64>(2)?,
                            "count": items.len()
                        }))
                    })?
                    .filter_map(|r| r.ok())
                    .collect();
                serde_json::json!({ "batches": batches })
            }
            OpsAction::VerifyAudit => {
                let (ok, count, bad_seq) = self.store.verify_audit_chain()?;
                serde_json::json!({ "ok": ok, "records": count, "first_bad_seq": bad_seq })
            }
            OpsAction::Nightly => {
                let _ = self.flush_pending_hits();
                let rep = self.store.run_nightly_maintenance(agent)?;
                let _ = self
                    .store
                    .set_kv("last_nightly_at", &now_unix().to_string());
                if rep.evicted_to_cold > 0 || rep.expired_marked > 0 || rep.decayed_archived > 0 {
                    self.pool = VectorPool::load_from_store(
                        &self.store,
                        self.embedder.model_fingerprint(),
                        self.embedder.dim(),
                    )?;
                    self.refresh_etag()?;
                }
                let cfg = crate::config::load_config(&self.store.data_dir);
                let export_dir = cfg.backup.export_dir.trim();
                let mut export_git_snap = false;
                if !export_dir.is_empty() {
                    let ep = Path::new(export_dir);
                    let _ = crate::backup::sync_markdown_export(&self.store, ep);
                    export_git_snap = crate::backup::snapshot_export_git(ep);
                }
                serde_json::json!({
                    "expired": rep.expired_marked,
                    "decayed": rep.decayed_archived,
                    "evicted_cold": rep.evicted_to_cold,
                    "cold_db": rep.cold_db,
                    "wal_truncated": rep.wal_truncated,
                    "export_git_snapshot": export_git_snap,
                })
            }
            OpsAction::Reindex => self.reindex_vectors(false)?,
            OpsAction::ReindexAll => self.reindex_vectors(true)?,
            OpsAction::Conflicts => self.scan_conflicts(40)?,
        };
        Ok(OpsResp { act: req.act, data })
    }

    /// Scan both explicit active `EdgeRel::Contradicts` pairs and unlinked high-cosine (`0.86..0.985`)
    /// active same-scope claim pairs for user/agent conflict resolution.
    pub fn scan_conflicts(&self, limit: usize) -> Result<serde_json::Value> {
        let mut seen: HashSet<(String, String)> = HashSet::new();
        let mut items: Vec<serde_json::Value> = Vec::new();

        let canon = |a: &str, b: &str| {
            if a <= b {
                (a.to_string(), b.to_string())
            } else {
                (b.to_string(), a.to_string())
            }
        };

        let mut explicit_count = 0usize;
        // 1. Explicit active Contradicts edges
        for (src, dst) in self.store.load_active_contradiction_pairs(limit)? {
            let key = canon(&src, &dst);
            if !seen.insert(key) {
                continue;
            }
            if let (Some(a), Some(b)) = (
                self.store.get_claim_by_id(&src)?,
                self.store.get_claim_by_id(&dst)?,
            ) {
                explicit_count += 1;
                items.push(serde_json::json!({
                    "explicit": true,
                    "scope": a.scope,
                    "cos": serde_json::Value::Null,
                    "a_id": a.id,
                    "a_ver": a.version,
                    "a_kind": a.kind.as_str(),
                    "a_claim": a.claim,
                    "b_id": b.id,
                    "b_ver": b.version,
                    "b_kind": b.kind.as_str(),
                    "b_claim": b.claim,
                }));
            }
        }

        // 2. Unlinked same-scope active vector near-conflict pairs
        // Calibrate floor from corpus z-score distribution and require lexical overlap (or >=0.94 cos),
        // exempting `private:*` scopes, `Doc` headers, and sibling sections of the same document.
        let near_floor = self.pool.calibration().warn_floor;
        let remaining = limit.saturating_sub(items.len());
        let mut near_count = 0usize;
        if remaining > 0 {
            let near_pairs =
                self.pool
                    .find_near_conflict_pairs(near_floor, DEDUP_COS_THRESHOLD, remaining * 6);
            for (aid, bid, scope, cos) in near_pairs {
                if items.len() >= limit {
                    break;
                }
                if is_private_scope(&scope) {
                    continue;
                }
                let key = canon(&aid, &bid);
                if !seen.insert(key) {
                    continue;
                }
                if self.store.has_any_edge_between(&aid, &bid)?
                    || self.store.has_shared_doc_parent(&aid, &bid)?
                {
                    continue;
                }
                if let (Some(a), Some(b)) = (
                    self.store.get_claim_by_id(&aid)?,
                    self.store.get_claim_by_id(&bid)?,
                ) {
                    if a.invalidated_at.is_some()
                        || b.invalidated_at.is_some()
                        || is_private_scope(&a.scope)
                        || is_private_scope(&b.scope)
                        || a.kind == ClaimKind::Doc
                        || b.kind == ClaimKind::Doc
                    {
                        continue;
                    }
                    if are_sibling_doc_sections(&a.claim, &b.claim) {
                        continue;
                    }
                    if cos < 0.94 && !has_meaningful_term_overlap(&a.claim, &b.claim) {
                        continue;
                    }
                    near_count += 1;
                    items.push(serde_json::json!({
                        "explicit": false,
                        "scope": scope,
                        "cos": (cos * 1000.0).round() / 1000.0,
                        "a_id": a.id,
                        "a_ver": a.version,
                        "a_kind": a.kind.as_str(),
                        "a_claim": a.claim,
                        "b_id": b.id,
                        "b_ver": b.version,
                        "b_kind": b.kind.as_str(),
                        "b_claim": b.claim,
                    }));
                }
            }
        }

        Ok(serde_json::json!({
            "count": items.len(),
            "explicit_count": explicit_count,
            "near_count": near_count,
            "conflicts": items
        }))
    }
}

/// Strip common Chinese/English conversational wrappers around a topic/title (`关于X的内容`, `那篇讲X的笔记`, etc.).
pub fn strip_query_wrapper(q: &str) -> &str {
    let trimmed = q.trim().trim_end_matches(['?', '？', '。', '！', '!']);
    for prefix in ["关于", "那篇讲", "那篇"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            for suffix in ["的内容", "的记录", "的笔记", "的说明", "的介绍"] {
                if let Some(core) = rest.strip_suffix(suffix) {
                    let clean = core.trim();
                    if !clean.is_empty() {
                        return clean;
                    }
                }
            }
        }
    }
    let low = trimmed.to_ascii_lowercase();
    if low.starts_with("what does my note say about ") {
        let core = trimmed["what does my note say about ".len()..].trim();
        if !core.is_empty() {
            return core;
        }
    }
    trimmed
}

fn has_cjk_chars(s: &str) -> bool {
    s.chars().any(|ch| {
        ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch)
    })
}

fn has_meaningful_term_overlap(a: &str, b: &str) -> bool {
    let ta: HashSet<String> = extract_primary_query_terms(a).into_iter().collect();
    let tb: HashSet<String> = extract_primary_query_terms(b).into_iter().collect();
    if ta.is_empty() || tb.is_empty() {
        return false;
    }
    let shared = ta.intersection(&tb).count();
    let denom = ta.len().min(tb.len()).max(1);
    shared >= 2 && (shared as f32 / denom as f32) >= 0.15
}

/// Split a Markdown document into a compact parent `Doc` summary + `<= 400`-token H2/H3/paragraph sections.
pub fn split_doc_into_sections(
    slug: &str,
    title: &str,
    body: &str,
) -> (String, Vec<(String, ClaimKind, String)>) {
    let mut raw_h2: Vec<(String, String)> = Vec::new();
    let mut cur_h2 = String::new();
    let mut cur_buf = String::new();
    let mut detected_h1 = String::new();

    for line in body.lines() {
        if let Some(h1) = line.strip_prefix("# ") {
            if detected_h1.is_empty() {
                detected_h1 = h1.trim().to_string();
            }
            continue;
        }
        if let Some(h2) = line.strip_prefix("## ") {
            if !cur_buf.trim().is_empty() {
                raw_h2.push((cur_h2.clone(), cur_buf.clone()));
            }
            cur_h2 = h2.trim().to_string();
            cur_buf.clear();
        } else {
            cur_buf.push_str(line);
            cur_buf.push('\n');
        }
    }
    if !cur_buf.trim().is_empty() {
        raw_h2.push((cur_h2, cur_buf));
    }
    if raw_h2.is_empty() && !body.trim().is_empty() {
        raw_h2.push((String::new(), body.trim().to_string()));
    }

    let doc_title = if !title.trim().is_empty() {
        title.trim()
    } else if !detected_h1.is_empty() {
        detected_h1.as_str()
    } else {
        slug
    };

    let mut toc_headings: Vec<String> = Vec::new();
    let mut out_sections: Vec<(String, ClaimKind, String)> = Vec::new();

    for (heading, sec_raw) in raw_h2 {
        let clean = sec_raw
            .lines()
            .map(str::trim_end)
            .filter(|l| {
                let t = l.trim();
                !t.is_empty() && t != "---"
            })
            .collect::<Vec<_>>()
            .join("\n");
        if clean.chars().count() < 8 {
            continue;
        }
        let disp_h = if heading.is_empty() {
            "概述".to_string()
        } else {
            heading.clone()
        };
        if !toc_headings.contains(&disp_h) {
            toc_headings.push(disp_h.clone());
        }
        let kind = infer_section_kind(&heading);
        if estimate_tokens(&clean) <= DOC_SECTION_MAX_TOKENS {
            let formatted = if heading.is_empty() {
                format!("[{slug}] {clean}")
            } else {
                format!("[{slug} :: {heading}] {clean}")
            };
            out_sections.push((disp_h, kind, formatted));
        } else {
            let chunks = split_oversized_section(&clean, DOC_SECTION_MAX_TOKENS);
            let total = chunks.len();
            for (i, ch_text) in chunks.into_iter().enumerate() {
                let label = if total > 1 {
                    format!("{disp_h} §{}", i + 1)
                } else {
                    disp_h.clone()
                };
                let formatted = format!("[{slug} :: {label}] {ch_text}");
                out_sections.push((label, kind, formatted));
            }
        }
    }

    let toc_joined = if toc_headings.is_empty() {
        "全文".to_string()
    } else {
        toc_headings.join(" | ")
    };
    let mut summary = format!("[doc:{slug}] {doc_title} — 章节: {toc_joined}");
    if summary.chars().count() > 480 {
        summary = summary.chars().take(480).collect::<String>() + "...";
    }
    (summary, out_sections)
}

fn split_oversized_section(text: &str, max_tokens: u32) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_tok = 0u32;
    for line in text.lines() {
        let line_tok = estimate_tokens(line).saturating_add(1);
        let is_h3 = line.starts_with("### ");
        if !cur.is_empty() && (is_h3 || cur_tok + line_tok > max_tokens) {
            out.push(cur.trim().to_string());
            cur.clear();
            cur_tok = 0;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
        cur_tok += line_tok;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

pub fn infer_section_kind(heading: &str) -> ClaimKind {
    let h = heading.to_uppercase();
    if h.starts_with("RULE:") || h.contains("红线") || h.contains("纪律") {
        ClaimKind::Rule
    } else if h.starts_with("ANTI-PATTERN:")
        || h.contains("PITFALL")
        || h.contains("踩坑")
        || h.contains("反模式")
        || h.contains("防坑")
    {
        ClaimKind::Pitfall
    } else if h.starts_with("WORKFLOW:") || h.contains("流程") || h.contains("闭环") {
        ClaimKind::Workflow
    } else if h.starts_with("DECISION:") || h.contains("架构") || h.contains("判据与决定") {
        ClaimKind::Decision
    } else {
        ClaimKind::Fact
    }
}

fn extract_exact_code_tokens(query: &str) -> Vec<String> {
    query
        .split_whitespace()
        .filter_map(|raw| {
            let clean = raw
                .trim_matches(|c: char| {
                    !c.is_alphanumeric() && !matches!(c, '_' | '-' | '.' | '/' | ':')
                })
                .to_lowercase();
            let is_tech = clean.len() >= 4
                && clean.is_ascii()
                && (clean.contains(['_', '-', '.', '/', ':'])
                    || clean.chars().any(|c| c.is_ascii_digit()));
            if is_tech { Some(clean) } else { None }
        })
        .take(8)
        .collect()
}

fn extract_doc_prefix(claim: &str) -> Option<&str> {
    let trimmed = claim.trim_start();
    let rest = trimmed.strip_prefix('[')?;
    let (doc, _after) = rest.split_once("::")?;
    let doc_clean = doc.trim();
    if doc_clean.is_empty() {
        None
    } else {
        Some(doc_clean)
    }
}

fn are_sibling_doc_sections(a: &str, b: &str) -> bool {
    match (extract_doc_prefix(a), extract_doc_prefix(b)) {
        (Some(da), Some(db)) => da == db,
        _ => false,
    }
}

fn compute_boot_etag(store: &Store, generation: i64) -> Result<String> {
    let l0 = store.load_l0_blocks()?;
    let mut seed = format!("g:{generation}");
    for (k, v) in l0 {
        seed.push('|');
        seed.push_str(&k);
        seed.push(':');
        seed.push_str(&short_version(&v));
    }
    Ok(short_version(&seed))
}

fn filter_claims(
    claims: Vec<StoredClaim>,
    req: &RecallReq,
    scope_filter: Option<&str>,
    strict_scope: bool,
    superseded: &HashSet<String>,
    hist: bool,
    now: i64,
) -> Vec<StoredClaim> {
    claims
        .into_iter()
        .filter(|c| {
            if !hist {
                if c.invalidated_at.is_some() {
                    return false;
                }
                if let Some(exp) = c.expires_at {
                    if exp <= now {
                        return false;
                    }
                }
                if superseded.contains(&c.id) {
                    return false;
                }
            }
            if !evaluate_scope_tier(&c.scope, scope_filter, strict_scope).is_match() {
                return false;
            }
            if let Some(ref kinds) = req.kinds {
                if !kinds.is_empty() && !kinds.contains(&c.kind) {
                    return false;
                }
            }
            if let Some(ref req_tags) = req.tags {
                if !req_tags
                    .iter()
                    .all(|rt| c.tags.iter().any(|t| t.eq_ignore_ascii_case(rt)))
                {
                    return false;
                }
            }
            true
        })
        .collect()
}
