//! Deep Module Core Engine implementing the 4 compact primitives:
//! `mem_boot`, `mem_recall`, `mem_commit`, and `mem_ops`.

use crate::core::{
    BUILD_ID, BootReq, BootResp, ClaimKind, CommitItemResult, CommitOp, CommitReq, CommitResp,
    EdgeRel, MemoryError, NearDupWarning, OpsAction, OpsReq, OpsResp, RecallHit, RecallReq,
    RecallResp, Result, VERSION, estimate_tokens, gen_batch_id, gen_claim_id, now_unix,
    short_version,
};
use crate::search::{Embedder, VectorPool, f32_to_f16_bytes, scope_matches};
use crate::store::{Store, StoredClaim};
use rusqlite::{OptionalExtension, params};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const RRF_K: f32 = 60.0;
const SEMANTIC_ONLY_FLOOR: f32 = 0.45;
const DEDUP_COS_THRESHOLD: f32 = 0.985;
const WARN_COS_THRESHOLD: f32 = 0.86;
const DEFAULT_BUDGET_TOKENS: u32 = 800;
const MAX_BUDGET_TOKENS: u32 = 16_000;

pub struct MemoryEngine {
    pub store: Store,
    pub embedder: Arc<dyn Embedder>,
    pub pool: VectorPool,
    boot_etag: String,
    generation: i64,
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
        })
    }

    fn refresh_etag(&mut self) -> Result<()> {
        self.generation = self.store.generation()?;
        self.boot_etag = compute_boot_etag(&self.store, self.generation)?;
        Ok(())
    }

    /// Reload in-memory generation, boot ETag, and contiguous f16 VectorPool from disk
    /// (used by IPC `__reload` after out-of-process `distill` or `import-vault`).
    pub fn reload_from_disk(&mut self) -> Result<serde_json::Value> {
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
    fn reindex_vectors(&mut self, rebuild_all: bool) -> Result<serde_json::Value> {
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

        if rebuild_all {
            self.pool = VectorPool::load_from_store(&self.store, &model_fp, dim)?;
        }

        Ok(serde_json::json!({
            "indexed": indexed,
            "rebuild_all": rebuild_all,
            "vecs_loaded": self.pool.len(),
            "model": model_fp,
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
            scopes.retain(|s, _| s == "global" || scope_matches(s, pref));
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

    /// 2) `mem_recall`: Two-phase FTS5 + SIMD f16 RRF + ACT-R utility + 1-hop graph + greedy token packer.
    pub fn recall(&mut self, req: RecallReq) -> Result<RecallResp> {
        let now = now_unix();
        let budget = req
            .budget
            .unwrap_or(DEFAULT_BUDGET_TOKENS)
            .clamp(50, MAX_BUDGET_TOKENS);
        let hist = req.hist.unwrap_or(false);
        let hop = req.hop.unwrap_or(1).min(1);

        // Direct ID lookup fast path
        if let Some(ref ids) = req.ids {
            if !ids.is_empty() {
                let mut claims = Vec::new();
                for id in ids {
                    if let Some(c) = self.store.get_claim_by_id(id)? {
                        claims.push(c);
                    }
                }
                return self.pack_hits(claims, None, budget, hist, now);
            }
        }

        let query_text = req.q.as_deref().unwrap_or("").trim();
        let superseded = if hist {
            HashSet::new()
        } else {
            self.store.superseded_ids()?
        };

        // Filter-only structured query when no text query is supplied
        if query_text.is_empty() {
            let mut stmt = self.store.conn.prepare(
                "SELECT rowid FROM claims
                 WHERE (?1 = 1 OR (invalidated_at IS NULL AND (expires_at IS NULL OR expires_at > ?2)))
                 ORDER BY kind ASC, updated_at DESC
                 LIMIT 200",
            )?;
            let rowids: Vec<i64> = stmt
                .query_map(params![if hist { 1i64 } else { 0i64 }, now], |r| r.get(0))?
                .filter_map(|r| r.ok())
                .collect();
            let raw_claims = self.store.fetch_claims_by_rowids(&rowids)?;
            let filtered = filter_claims(raw_claims, &req, &superseded, hist, now);
            return self.pack_hits(filtered, None, budget, hist, now);
        }

        // Phase 1: Two-channel rank retrieval WITHOUT fetching claim bodies
        let lex_hits = self.store.fts_top_rowids(query_text, 100)?;
        let sem_hits = if self.embedder.is_semantic() && !self.pool.is_empty() {
            match self.embedder.encode_query(query_text) {
                Ok(qvec) if !qvec.is_empty() => {
                    self.pool.search_top_k(&qvec, 100, req.scope.as_deref())
                }
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };

        let mut lex_rank: HashMap<i64, usize> = HashMap::with_capacity(lex_hits.len());
        for (rank, (rowid, _)) in lex_hits.iter().enumerate() {
            lex_rank.insert(*rowid, rank + 1);
        }

        let mut rrf_scores: HashMap<i64, f32> = HashMap::with_capacity(128);
        for (rank, (rowid, _)) in lex_hits.iter().enumerate() {
            *rrf_scores.entry(*rowid).or_default() += 1.0 / (RRF_K + (rank + 1) as f32);
        }
        for (rank, (rowid, _id, cos)) in sem_hits.iter().enumerate() {
            // Semantic-only hits must pass cosine floor to prevent centroid noise.
            if !lex_rank.contains_key(rowid) && *cos < SEMANTIC_ONLY_FLOOR {
                continue;
            }
            *rrf_scores.entry(*rowid).or_default() += 1.0 / (RRF_K + (rank + 1) as f32);
        }

        // Sort candidate rowids by raw RRF and cap to Top-120 before single IN(...) body fetch
        let mut ranked_rowids: Vec<(i64, f32)> = rrf_scores.into_iter().collect();
        ranked_rowids
            .sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked_rowids.truncate(120);

        let fetch_ids: Vec<i64> = ranked_rowids.iter().map(|(r, _)| *r).collect();
        let score_map: HashMap<i64, f32> = ranked_rowids.into_iter().collect();

        let raw_claims = self.store.fetch_claims_by_rowids(&fetch_ids)?;
        let mut filtered = filter_claims(raw_claims, &req, &superseded, hist, now);

        // Apply kind priority & ACT-R hit/decay utility multiplier
        let mut final_scores: HashMap<String, f32> = HashMap::with_capacity(filtered.len());
        for c in &filtered {
            let base = score_map.get(&c.rowid).copied().unwrap_or(0.0);
            let age_days = ((now - c.updated_at).max(0) as f32) / 86_400.0;
            let hit_boost = 1.0 + 0.08 * (1.0 + c.hit_count as f32).ln();
            let decay = if c.kind.immune_to_decay() {
                1.0
            } else {
                (1.0 - 0.002 * age_days).clamp(0.65, 1.0)
            };
            let sc =
                base * c.kind.retrieval_boost() * hit_boost * decay * c.confidence.clamp(0.2, 1.0);
            final_scores.insert(c.id.clone(), sc);
        }

        filtered.sort_unstable_by(|a, b| {
            let sa = final_scores.get(&a.id).copied().unwrap_or(0.0);
            let sb = final_scores.get(&b.id).copied().unwrap_or(0.0);
            sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
        });

        // Optional 1-hop graph expansion (`depends_on` / `relates_to`) from Top-5 seeds
        if hop > 0 && !filtered.is_empty() {
            let seeds: Vec<String> = filtered.iter().take(5).map(|c| c.id.clone()).collect();
            let existing: HashSet<String> = filtered.iter().map(|c| c.id.clone()).collect();
            let neighbor_rowids = self.store.load_1hop_neighbor_rowids(&seeds, 10)?;
            if !neighbor_rowids.is_empty() {
                let neighbors = filter_claims(
                    self.store.fetch_claims_by_rowids(&neighbor_rowids)?,
                    &req,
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

        self.pack_hits(filtered, Some(&final_scores), budget, hist, now)
    }

    fn pack_hits(
        &self,
        candidates: Vec<StoredClaim>,
        scores: Option<&HashMap<String, f32>>,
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

        // Update ACT-R hit_count / last_hit_at in one lightweight write without bumping ETag
        if !ids.is_empty() {
            if let Ok(mut stmt) = self.store.conn.prepare(
                "UPDATE claims SET hit_count = hit_count + 1, last_hit_at = ?1 WHERE id = ?2",
            ) {
                for id in &ids {
                    let _ = stmt.execute(params![now, id]);
                }
            }
        }

        let hits = packed
            .into_iter()
            .map(|c| {
                let sc = scores
                    .and_then(|m| m.get(&c.id).copied())
                    .map(|v| (v * 10_000.0).round() / 10_000.0);
                let rel = edges_map.remove(&c.id).unwrap_or_default();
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
        if req.ops.is_empty() {
            return Err(MemoryError::InvalidArgs("ops must not be empty".into()));
        }
        let now = now_unix();
        let mut results = Vec::with_capacity(req.ops.len());
        let mut warnings = Vec::new();

        // Precompute embeddings before opening SQLite write transaction so ONNX never holds DB lock.
        let mut precomputed_vecs: Vec<Option<Vec<f32>>> = Vec::with_capacity(req.ops.len());
        for op in &req.ops {
            let maybe_text = match op {
                CommitOp::Add { c, .. } => Some(c.as_str()),
                CommitOp::Set { c: Some(text), .. } => Some(text.as_str()),
                _ => None,
            };
            if let (Some(text), true) = (maybe_text, self.embedder.is_semantic()) {
                let v = self.embedder.encode_passage(text).ok();
                precomputed_vecs.push(v);
            } else {
                precomputed_vecs.push(None);
            }
        }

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
                                if cos >= WARN_COS_THRESHOLD && !sup.contains(&near_id) {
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
                            tx.execute(
                                "INSERT OR IGNORE INTO edges(src_id, rel, dst_id, created_at) VALUES(?1, ?2, ?3, ?4)",
                                params![id, EdgeRel::RelatesTo.to_i64(), target, now],
                            )?;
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
                    CommitOp::Episode { raw } => {
                        let eid = format!("ep_{}", &gen_claim_id()[2..]);
                        let ver = short_version(raw);
                        tx.execute(
                            "INSERT INTO episodes(id, agent, raw_context, distilled, created_at)
                             VALUES(?1, ?2, ?3, 0, ?4)",
                            params![eid, agent, raw, now],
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
        for delta in pool_deltas {
            match delta {
                PoolDelta::Upsert(rowid, id, scope, kind, vec) => {
                    self.pool.upsert(rowid, id, scope, kind, &vec);
                }
                PoolDelta::Remove(id) => self.pool.remove(&id),
            }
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
                    "db_bytes": db_bytes,
                    "queue": self.store.queue_count()?,
                })
            }
            OpsAction::Queue => {
                let mut stmt = self.store.conn.prepare(
                    "SELECT id, agent, substr(raw_context, 1, 160), created_at
                     FROM episodes WHERE distilled = 0 ORDER BY created_at ASC LIMIT 50",
                )?;
                let eps: Vec<serde_json::Value> = stmt
                    .query_map([], |r| {
                        Ok(serde_json::json!({
                            "id": r.get::<_, String>(0)?,
                            "agent": r.get::<_, String>(1)?,
                            "preview": r.get::<_, String>(2)?,
                            "at": r.get::<_, i64>(3)?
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
                let rep = self.store.run_nightly_maintenance(agent)?;
                if rep.evicted_to_cold > 0 || rep.expired_marked > 0 || rep.decayed_archived > 0 {
                    self.pool = VectorPool::load_from_store(
                        &self.store,
                        self.embedder.model_fingerprint(),
                        self.embedder.dim(),
                    )?;
                    self.refresh_etag()?;
                }
                serde_json::json!({
                    "expired": rep.expired_marked,
                    "decayed": rep.decayed_archived,
                    "evicted_cold": rep.evicted_to_cold,
                    "cold_db": rep.cold_db,
                    "wal_truncated": rep.wal_truncated
                })
            }
            OpsAction::Reindex => self.reindex_vectors(false)?,
            OpsAction::ReindexAll => self.reindex_vectors(true)?,
        };
        Ok(OpsResp { act: req.act, data })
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
            if let Some(ref scope_filter) = req.scope {
                if !scope_matches(&c.scope, scope_filter) {
                    return false;
                }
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
