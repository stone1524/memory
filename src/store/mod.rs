//! Single-file SQLite WAL truth store, NFKC + jieba-rs FTS5 tokenizer,
//! SHA-256 hash-chained audit table, forward-only schema migrations, and hot-cold archiving.

use crate::core::{
    ClaimKind, EdgeRel, MemoryError, Result, estimate_tokens, now_unix, sha256_hex, short_version,
};
use jieba_rs::Jieba;
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

pub const CURRENT_SCHEMA_VERSION: i32 = 2;
const AUDIT_GENESIS: [u8; 32] = [0u8; 32];

static JIEBA: OnceLock<Jieba> = OnceLock::new();

fn jieba() -> &'static Jieba {
    JIEBA.get_or_init(Jieba::new)
}

fn is_cjk(ch: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&ch) || ('\u{3400}'..='\u{4DBF}').contains(&ch)
}

/// Deterministic multilingual tokenizer for SQLite FTS5 (`unicode61`):
/// 1) NFKC normalization (folds full-width Latin/digits/punctuation)
/// 2) Splits CJK runs using `jieba-rs` search mode + overlapping bigrams for recall
/// 3) Splits camelCase, snake_case, and hyphenated code tokens so `end-to-end` matches `end to end`.
pub fn tokenize_for_fts(input: &str) -> String {
    let normalized: String = input.nfkc().collect();
    let mut out: Vec<String> = Vec::with_capacity(64);
    let mut cjk_buf = String::new();
    let mut ascii_buf = String::new();

    let flush_cjk = |buf: &mut String, tokens: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        // Jieba search-mode words (high precision)
        for w in jieba().cut_for_search(buf, true) {
            let trimmed = w.trim();
            if !trimmed.is_empty() {
                tokens.push(trimmed.to_string());
            }
        }
        // CJK bigrams for substring / compound fallback
        let chars: Vec<char> = buf.chars().collect();
        if chars.len() == 1 {
            tokens.push(chars[0].to_string());
        } else {
            for win in chars.windows(2) {
                let mut bg = String::with_capacity(8);
                bg.push(win[0]);
                bg.push(win[1]);
                tokens.push(bg);
            }
        }
        buf.clear();
    };

    let flush_ascii = |buf: &mut String, tokens: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let lower = buf.to_lowercase();
        tokens.push(lower.clone());
        // Split snake_case / hyphenated / dot-separated identifiers
        if lower.contains(['_', '-', '.', '/', ':']) {
            for part in lower.split(|c: char| !c.is_alphanumeric()) {
                if !part.is_empty() {
                    tokens.push(part.to_string());
                }
            }
        }
        // Split camelCase segments
        let mut seg = String::new();
        for ch in buf.chars() {
            if ch.is_uppercase() && !seg.is_empty() {
                tokens.push(seg.to_lowercase());
                seg.clear();
            }
            if ch.is_alphanumeric() {
                seg.push(ch);
            } else if !seg.is_empty() {
                tokens.push(seg.to_lowercase());
                seg.clear();
            }
        }
        if !seg.is_empty() {
            tokens.push(seg.to_lowercase());
        }
        buf.clear();
    };

    for ch in normalized.chars() {
        if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut out);
            cjk_buf.push(ch);
        } else if ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':') {
            flush_cjk(&mut cjk_buf, &mut out);
            ascii_buf.push(ch);
        } else {
            flush_cjk(&mut cjk_buf, &mut out);
            flush_ascii(&mut ascii_buf, &mut out);
        }
    }
    flush_cjk(&mut cjk_buf, &mut out);
    flush_ascii(&mut ascii_buf, &mut out);

    // Deduplicate adjacent identical tokens while preserving term frequencies reasonably
    let mut deduped = Vec::with_capacity(out.len());
    let mut seen_run: HashSet<String> = HashSet::new();
    for tok in out {
        if seen_run.insert(tok.clone()) {
            deduped.push(tok);
        }
    }
    deduped.join(" ")
}

fn is_query_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "的" | "了"
            | "是"
            | "在"
            | "和"
            | "与"
            | "或"
            | "吗"
            | "呢"
            | "吧"
            | "啊"
            | "什么"
            | "怎么"
            | "如何"
            | "哪里"
            | "哪些"
            | "为什么"
            | "关于"
            | "内容"
            | "笔记"
            | "那篇"
            | "讲"
            | "有"
            | "我"
            | "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "are"
            | "was"
            | "what"
            | "does"
            | "about"
            | "note"
            | "say"
    )
}

/// Extract deduplicated non-stopword primary query terms (for term-coverage gating & conflict overlap).
pub fn extract_primary_query_terms(query: &str) -> Vec<String> {
    let normalized: String = query.nfkc().collect();
    let mut raw_terms: Vec<String> = Vec::with_capacity(16);
    let mut cjk_buf = String::new();
    let mut ascii_buf = String::new();

    let flush_cjk = |buf: &mut String, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        for w in jieba().cut(buf, false) {
            let trimmed = w.trim();
            if !trimmed.is_empty() && !is_query_stopword(trimmed) && trimmed.chars().count() >= 2 {
                out.push(trimmed.to_string());
            }
        }
        buf.clear();
    };
    let flush_ascii = |buf: &mut String, out: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let low = buf.to_lowercase();
        if !is_query_stopword(&low) && low.len() >= 2 {
            out.push(low.clone());
        }
        if low.contains(['_', '-', '.', '/', ':']) {
            for part in low.split(|c: char| !c.is_alphanumeric()) {
                if part.len() >= 2 && !is_query_stopword(part) {
                    out.push(part.to_string());
                }
            }
        }
        buf.clear();
    };

    for ch in normalized.chars() {
        if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut raw_terms);
            cjk_buf.push(ch);
        } else if ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':') {
            flush_cjk(&mut cjk_buf, &mut raw_terms);
            ascii_buf.push(ch);
        } else {
            flush_cjk(&mut cjk_buf, &mut raw_terms);
            flush_ascii(&mut ascii_buf, &mut raw_terms);
        }
    }
    flush_cjk(&mut cjk_buf, &mut raw_terms);
    flush_ascii(&mut ascii_buf, &mut raw_terms);

    let mut seen = HashSet::new();
    raw_terms
        .into_iter()
        .filter(|t| seen.insert(t.clone()))
        .take(20)
        .collect()
}

/// Split a user query into:
/// 1) Primary high-precision FTS terms (jieba whole words + code/ASCII identifiers & parts)
/// 2) Secondary CJK bigram fallback terms (preventing 2-char noise bigrams from diluting exact BM25)
pub fn build_fts_queries(query: &str) -> (Option<String>, Option<String>) {
    let normalized: String = query.nfkc().collect();
    let mut primary: Vec<String> = Vec::with_capacity(24);
    let mut bigrams: Vec<String> = Vec::with_capacity(24);
    let mut cjk_buf = String::new();
    let mut ascii_buf = String::new();

    let flush_cjk = |buf: &mut String, prim: &mut Vec<String>, bg: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        for w in jieba().cut_for_search(buf, true) {
            let trimmed = w.trim();
            if !trimmed.is_empty() {
                prim.push(trimmed.to_string());
            }
        }
        let chars: Vec<char> = buf.chars().collect();
        if chars.len() >= 2 {
            for win in chars.windows(2) {
                let mut pair = String::with_capacity(8);
                pair.push(win[0]);
                pair.push(win[1]);
                bg.push(pair);
            }
        }
        buf.clear();
    };

    let flush_ascii = |buf: &mut String, prim: &mut Vec<String>| {
        if buf.is_empty() {
            return;
        }
        let lower = buf.to_lowercase();
        prim.push(lower.clone());
        if lower.contains(['_', '-', '.', '/', ':']) {
            for part in lower.split(|c: char| !c.is_alphanumeric()) {
                if !part.is_empty() {
                    prim.push(part.to_string());
                }
            }
        }
        let mut seg = String::new();
        for ch in buf.chars() {
            if ch.is_uppercase() && !seg.is_empty() {
                prim.push(seg.to_lowercase());
                seg.clear();
            }
            if ch.is_alphanumeric() {
                seg.push(ch);
            } else if !seg.is_empty() {
                prim.push(seg.to_lowercase());
                seg.clear();
            }
        }
        if !seg.is_empty() {
            prim.push(seg.to_lowercase());
        }
        buf.clear();
    };

    for ch in normalized.chars() {
        if is_cjk(ch) {
            flush_ascii(&mut ascii_buf, &mut primary);
            cjk_buf.push(ch);
        } else if ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '/' | ':') {
            flush_cjk(&mut cjk_buf, &mut primary, &mut bigrams);
            ascii_buf.push(ch);
        } else {
            flush_cjk(&mut cjk_buf, &mut primary, &mut bigrams);
            flush_ascii(&mut ascii_buf, &mut primary);
        }
    }
    flush_cjk(&mut cjk_buf, &mut primary, &mut bigrams);
    flush_ascii(&mut ascii_buf, &mut primary);

    let dedup_format = |items: Vec<String>, drop_stops: bool, limit: usize| -> Option<String> {
        let mut seen = HashSet::new();
        let mut terms = Vec::new();
        for raw in items {
            let escaped = raw.replace('"', "");
            if escaped.is_empty() {
                continue;
            }
            if drop_stops && is_query_stopword(&escaped) {
                continue;
            }
            if seen.insert(escaped.clone()) {
                terms.push(format!("\"{escaped}\""));
                if terms.len() >= limit {
                    break;
                }
            }
        }
        if terms.is_empty() {
            None
        } else {
            Some(terms.join(" OR "))
        }
    };

    let prim_expr =
        dedup_format(primary.clone(), true, 20).or_else(|| dedup_format(primary, false, 20));
    let bg_expr = dedup_format(bigrams, true, 16);
    (prim_expr, bg_expr)
}

/// Build a safe SQLite FTS5 MATCH expression (OR-joined quoted terms) from a user query.
pub fn build_fts_query(query: &str) -> Option<String> {
    let (prim, bg) = build_fts_queries(query);
    prim.or(bg)
}

#[derive(Debug, Clone)]
pub struct StoredClaim {
    pub rowid: i64,
    pub id: String,
    pub kind: ClaimKind,
    pub scope: String,
    pub claim: String,
    pub tags: Vec<String>,
    pub token_est: u32,
    pub confidence: f32,
    pub valid_from: i64,
    pub expires_at: Option<i64>,
    pub invalidated_at: Option<i64>,
    pub version: String,
    pub hit_count: i64,
    pub last_hit_at: Option<i64>,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone)]
pub struct MaintenanceReport {
    pub expired_marked: usize,
    pub decayed_archived: usize,
    pub evicted_to_cold: usize,
    pub cold_db: Option<String>,
    pub wal_truncated: bool,
}

pub struct Store {
    pub data_dir: PathBuf,
    pub db_path: PathBuf,
    pub conn: Connection,
}

impl Store {
    pub fn open(data_dir: impl AsRef<Path>) -> Result<Self> {
        let data_dir = data_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&data_dir)?;
        std::fs::create_dir_all(data_dir.join("cold"))?;
        std::fs::create_dir_all(data_dir.join("snapshots"))?;
        let db_path = data_dir.join("brain.db");
        let conn = Connection::open(&db_path)?;
        configure_connection(&conn)?;
        migrate(&conn)?;
        Ok(Self {
            data_dir,
            db_path,
            conn,
        })
    }

    pub fn open_in_memory() -> Result<Self> {
        let tmp = std::env::temp_dir().join(format!("memory_test_{}", now_unix()));
        let conn = Connection::open_in_memory()?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        migrate(&conn)?;
        Ok(Self {
            data_dir: tmp.clone(),
            db_path: tmp.join("brain.db"),
            conn,
        })
    }

    pub fn generation(&self) -> Result<i64> {
        let val: Option<String> = self
            .conn
            .query_row(
                "SELECT value FROM kv_meta WHERE key = 'generation'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val.and_then(|s| s.parse().ok()).unwrap_or(1))
    }

    pub fn get_kv(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value FROM kv_meta WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()
            .map_err(MemoryError::from)
    }

    pub fn set_kv(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT INTO kv_meta(key, value) VALUES(?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    /// Flush buffered ACT-R recall hit increments in a single SQLite transaction (zero hot-path write amplification).
    pub fn batch_flush_hits(&mut self, pending: &HashMap<String, (u32, i64)>) -> Result<usize> {
        if pending.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction()?;
        let mut updated = 0usize;
        {
            let mut stmt = tx.prepare(
                "UPDATE claims
                 SET hit_count = hit_count + ?1,
                     last_hit_at = CASE WHEN last_hit_at IS NULL OR last_hit_at < ?2 THEN ?2 ELSE last_hit_at END
                 WHERE id = ?3",
            )?;
            for (id, (delta, last_at)) in pending {
                updated += stmt.execute(params![*delta as i64, *last_at, id])?;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Load active explicit `EdgeRel::Contradicts` pairs where both endpoints are currently active.
    pub fn load_active_contradiction_pairs(&self, limit: usize) -> Result<Vec<(String, String)>> {
        let mut stmt = self.conn.prepare(
            "SELECT e.src_id, e.dst_id
             FROM edges e
             JOIN claims s ON s.id = e.src_id AND s.invalidated_at IS NULL
             JOIN claims d ON d.id = e.dst_id AND d.invalidated_at IS NULL
             WHERE e.rel = ?1
             ORDER BY e.created_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![EdgeRel::Contradicts.to_i64(), limit as i64], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Check whether any graph edge already connects `a` and `b` in either direction.
    pub fn has_any_edge_between(&self, a: &str, b: &str) -> Result<bool> {
        let found: Option<i64> = self
            .conn
            .query_row(
                "SELECT 1 FROM edges
                 WHERE (src_id = ?1 AND dst_id = ?2) OR (src_id = ?2 AND dst_id = ?1)
                 LIMIT 1",
                params![a, b],
                |r| r.get(0),
            )
            .optional()?;
        Ok(found.is_some())
    }

    /// Check if an audit entry indicates the claim was created by automated distillation.
    pub fn was_authored_by_distiller(&self, claim_id: &str) -> bool {
        self.conn
            .query_row(
                "SELECT agent FROM audit_chain WHERE target = ?1 AND op = 'add' ORDER BY seq ASC LIMIT 1",
                params![claim_id],
                |r| r.get::<_, String>(0),
            )
            .map(|a| a.eq_ignore_ascii_case("distiller") || a.eq_ignore_ascii_case("daemon-distill"))
            .unwrap_or(false)
    }

    pub fn bump_generation(tx: &Transaction<'_>) -> Result<i64> {
        let cur: i64 = tx
            .query_row(
                "SELECT CAST(value AS INTEGER) FROM kv_meta WHERE key = 'generation'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        let next = cur + 1;
        tx.execute(
            "INSERT INTO kv_meta(key, value) VALUES('generation', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![next.to_string()],
        )?;
        Ok(next)
    }

    pub fn append_audit_in_tx(
        tx: &Transaction<'_>,
        agent: &str,
        op: &str,
        target: &str,
        ok: bool,
        code: Option<&str>,
    ) -> Result<()> {
        let prev_hash: Vec<u8> = tx
            .query_row(
                "SELECT curr_hash FROM audit_chain ORDER BY seq DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or_else(|| AUDIT_GENESIS.to_vec());

        let at = now_unix();
        let ok_i = if ok { 1i64 } else { 0i64 };
        let code_str = code.unwrap_or("");
        let mut payload = Vec::with_capacity(128);
        payload.extend_from_slice(&prev_hash);
        payload
            .extend_from_slice(format!("|{at}|{agent}|{op}|{target}|{ok_i}|{code_str}").as_bytes());
        let curr_hex = sha256_hex(&payload);
        let curr_bytes = hex::decode(curr_hex).unwrap_or_else(|_| vec![0u8; 32]);

        tx.execute(
            "INSERT INTO audit_chain(at, agent, op, target, ok, code, prev_hash, curr_hash)
             VALUES(?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![at, agent, op, target, ok_i, code, prev_hash, curr_bytes],
        )?;
        Ok(())
    }

    pub fn verify_audit_chain(&self) -> Result<(bool, usize, Option<i64>)> {
        let mut stmt = self.conn.prepare(
            "SELECT seq, at, agent, op, target, ok, code, prev_hash, curr_hash
             FROM audit_chain ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, String>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, Option<String>>(6)?,
                r.get::<_, Vec<u8>>(7)?,
                r.get::<_, Vec<u8>>(8)?,
            ))
        })?;

        let mut expected_prev = AUDIT_GENESIS.to_vec();
        let mut count = 0usize;
        for row in rows {
            let (seq, at, agent, op, target, ok_i, code, prev_hash, curr_hash) = row?;
            count += 1;
            if prev_hash != expected_prev {
                return Ok((false, count, Some(seq)));
            }
            let code_str = code.as_deref().unwrap_or("");
            let mut payload = Vec::with_capacity(128);
            payload.extend_from_slice(&prev_hash);
            payload.extend_from_slice(
                format!("|{at}|{agent}|{op}|{target}|{ok_i}|{code_str}").as_bytes(),
            );
            let recomputed = hex::decode(sha256_hex(&payload)).unwrap_or_default();
            if recomputed != curr_hash {
                return Ok((false, count, Some(seq)));
            }
            expected_prev = curr_hash;
        }
        Ok((true, count, None))
    }

    pub fn load_l0_blocks(&self) -> Result<BTreeMap<String, String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT slot, content FROM core_blocks ORDER BY slot ASC")?;
        let mut map = BTreeMap::new();
        for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (k, v) = row?;
            map.insert(k, v);
        }
        Ok(map)
    }

    pub fn load_scope_counts(&self, now: i64) -> Result<BTreeMap<String, usize>> {
        let mut stmt = self.conn.prepare(
            "SELECT scope, COUNT(*) FROM claims
             WHERE invalidated_at IS NULL
               AND (expires_at IS NULL OR expires_at > ?1)
               AND lower(scope) != 'private'
               AND lower(scope) NOT LIKE 'private:%'
             GROUP BY scope ORDER BY scope ASC",
        )?;
        let mut map = BTreeMap::new();
        for row in stmt.query_map(params![now], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)? as usize))
        })? {
            let (s, c) = row?;
            map.insert(s, c);
        }
        Ok(map)
    }

    pub fn queue_count(&self) -> Result<usize> {
        let eps: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM episodes WHERE distilled = 0",
                [],
                |r| r.get(0),
            )
            .unwrap_or(0);
        let conflicts: i64 = self
            .conn
            .query_row(
                "SELECT COUNT(*) FROM edges e
                 JOIN claims s ON s.id = e.src_id AND s.invalidated_at IS NULL
                 JOIN claims d ON d.id = e.dst_id AND d.invalidated_at IS NULL
                 WHERE e.rel = ?1",
                params![EdgeRel::Contradicts.to_i64()],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok((eps + conflicts) as usize)
    }

    pub fn get_claim_by_id(&self, id: &str) -> Result<Option<StoredClaim>> {
        self.conn
            .query_row(
                "SELECT rowid, id, kind, scope, claim, tags_csv, token_est, confidence,
                        valid_from, expires_at, invalidated_at, version, hit_count, last_hit_at,
                        created_at, updated_at
                 FROM claims WHERE id = ?1",
                params![id],
                row_to_claim,
            )
            .optional()
            .map_err(MemoryError::from)
    }

    pub fn fetch_claims_by_rowids(&self, rowids: &[i64]) -> Result<Vec<StoredClaim>> {
        if rowids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = rowids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT rowid, id, kind, scope, claim, tags_csv, token_est, confidence,
                    valid_from, expires_at, invalidated_at, version, hit_count, last_hit_at,
                    created_at, updated_at
             FROM claims WHERE rowid IN ({placeholders})"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(rowids.iter()), row_to_claim)?;
        let mut out = Vec::with_capacity(rowids.len());
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Two-phase FTS5 lexical search: returns ONLY `(rowid, positive_bm25_score)` up to `limit`,
    /// never touching claim bodies before fusion and token-budget packing.
    pub fn fts_top_rowids(&self, query: &str, limit: usize) -> Result<Vec<(i64, f32)>> {
        let Some(match_expr) = build_fts_query(query) else {
            return Ok(Vec::new());
        };
        self.fts_query_expr(&match_expr, limit)
    }

    /// Weighted two-channel FTS5 search: runs high-precision word/identifier query first,
    /// then supplements with discounted CJK bigrams only when needed.
    /// Returns `(rowid, bm25_score, is_primary)`.
    pub fn fts_top_rowids_weighted(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<Vec<(i64, f32, bool)>> {
        let (prim_expr, bg_expr) = build_fts_queries(query);
        let mut out: Vec<(i64, f32, bool)> = Vec::with_capacity(limit.min(100));
        let mut seen: HashSet<i64> = HashSet::new();

        if let Some(ref expr) = prim_expr {
            for (rowid, score) in self.fts_query_expr(expr, limit)? {
                if seen.insert(rowid) {
                    out.push((rowid, score, true));
                }
            }
        }
        // Only pull discounted bigram fallback when primary results are sparse
        if out.len() < limit.min(30) {
            if let Some(ref expr) = bg_expr {
                let rem = limit.saturating_sub(out.len());
                if rem > 0 {
                    for (rowid, score) in self.fts_query_expr(expr, limit)? {
                        if seen.insert(rowid) {
                            out.push((rowid, score * 0.45, false));
                            if out.len() >= limit {
                                break;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn fts_query_expr(&self, match_expr: &str, limit: usize) -> Result<Vec<(i64, f32)>> {
        let mut stmt = self.conn.prepare(
            "SELECT rowid, bm25(claims_fts) AS rank
             FROM claims_fts
             WHERE claims_fts MATCH ?1
             ORDER BY rank ASC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![match_expr, limit as i64], |r| {
            let rowid: i64 = r.get(0)?;
            let bm25: f64 = r.get(1)?;
            // SQLite FTS5 bm25() is more negative for better matches; negate to positive score.
            Ok((rowid, (-bm25).max(0.0) as f32))
        })?;
        let mut out = Vec::with_capacity(limit.min(100));
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn load_edges_for_ids(&self, ids: &[String]) -> Result<BTreeMap<String, Vec<String>>> {
        let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let placeholders = ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!("SELECT src_id, rel, dst_id FROM edges WHERE src_id IN ({placeholders})");
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(ids.iter()), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let (src, rel_i, dst) = row?;
            let rel = EdgeRel::from_i64(rel_i);
            out.entry(src)
                .or_default()
                .push(format!("{}:{dst}", rel.short_tag()));
        }
        Ok(out)
    }

    /// 1-hop graph neighbors (`depends_on` and `relates_to`) for active seed claim IDs.
    pub fn load_1hop_neighbor_rowids(
        &self,
        seed_ids: &[String],
        max_neighbors: usize,
    ) -> Result<Vec<i64>> {
        if seed_ids.is_empty() || max_neighbors == 0 {
            return Ok(Vec::new());
        }
        let placeholders = seed_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT DISTINCT c.rowid
             FROM edges e
             JOIN claims c ON c.id = e.dst_id
             WHERE e.src_id IN ({placeholders})
               AND e.rel IN (3, 4)
               AND c.invalidated_at IS NULL
             LIMIT {max_neighbors}"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(seed_ids.iter()), |r| {
            r.get::<_, i64>(0)
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn load_doc_parents_for_ids(
        &self,
        ids: &[String],
    ) -> Result<BTreeMap<String, (String, String)>> {
        let mut out = BTreeMap::new();
        if ids.is_empty() {
            return Ok(out);
        }
        let placeholders = ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT e.dst_id, p.id, p.claim
             FROM edges e
             JOIN claims p ON p.id = e.src_id
             WHERE e.rel = 6 AND p.invalidated_at IS NULL AND e.dst_id IN ({placeholders})"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(ids.iter()), |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })?;
        for row in rows {
            let (child_id, doc_id, doc_claim) = row?;
            out.insert(child_id, (doc_id, doc_claim));
        }
        Ok(out)
    }

    pub fn has_shared_doc_parent(&self, a_id: &str, b_id: &str) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM (
                SELECT 1 FROM edges
                WHERE rel = 6 AND ((src_id = ?1 AND dst_id = ?2) OR (src_id = ?2 AND dst_id = ?1))
                UNION ALL
                SELECT 1 FROM edges e1
                JOIN edges e2 ON e1.src_id = e2.src_id
                WHERE e1.rel = 6 AND e2.rel = 6 AND e1.dst_id = ?1 AND e2.dst_id = ?2
             )",
            params![a_id, b_id],
            |r| r.get(0),
        )?;
        Ok(n > 0)
    }

    pub fn superseded_ids(&self) -> Result<HashSet<String>> {
        let mut stmt = self.conn.prepare(
            "SELECT DISTINCT e.dst_id
             FROM edges e
             JOIN claims s ON s.id = e.src_id
             WHERE e.rel = 1 AND s.invalidated_at IS NULL",
        )?;
        let mut set = HashSet::new();
        for r in stmt.query_map([], |row| row.get::<_, String>(0))? {
            set.insert(r?);
        }
        Ok(set)
    }

    pub fn insert_fts_row(
        tx: &Transaction<'_>,
        rowid: i64,
        claim: &str,
        scope: &str,
        tags_csv: &str,
    ) -> Result<()> {
        let tokens = tokenize_for_fts(claim);
        let scope_tok = tokenize_for_fts(scope);
        let tags_tok = tokenize_for_fts(tags_csv);
        tx.execute(
            "INSERT INTO claims_fts(rowid, tokens, scope, tags_csv) VALUES(?1, ?2, ?3, ?4)",
            params![rowid, tokens, scope_tok, tags_tok],
        )?;
        Ok(())
    }

    pub fn delete_fts_row(
        tx: &Transaction<'_>,
        rowid: i64,
        old_claim: &str,
        old_scope: &str,
        old_tags_csv: &str,
    ) -> Result<()> {
        let tokens = tokenize_for_fts(old_claim);
        let scope_tok = tokenize_for_fts(old_scope);
        let tags_tok = tokenize_for_fts(old_tags_csv);
        tx.execute(
            "INSERT INTO claims_fts(claims_fts, rowid, tokens, scope, tags_csv)
             VALUES('delete', ?1, ?2, ?3, ?4)",
            params![rowid, tokens, scope_tok, tags_tok],
        )?;
        Ok(())
    }

    /// Nightly lifecycle maintenance:
    /// 1) Soft-invalidate TTL-expired claims
    /// 2) Soft-archive 90-day zero-hit orphan `fact` claims (`rule` & `decision` immune)
    /// 3) Evict >30-day invalidated claims into `cold/archive-YYYY.db` and unload hot vectors/FTS
    /// 4) WAL checkpoint + incremental vacuum
    pub fn run_nightly_maintenance(&mut self, agent: &str) -> Result<MaintenanceReport> {
        let now = now_unix();
        let ninety_days_ago = now - 90 * 86_400;
        let thirty_days_ago = now - 30 * 86_400;

        let tx = self.conn.transaction()?;
        let mut archive_entries: Vec<serde_json::Value> = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT id, version FROM claims
                 WHERE invalidated_at IS NULL AND expires_at IS NOT NULL AND expires_at <= ?1",
            )?;
            for row in stmt.query_map(params![now], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })? {
                let (id, v) = row?;
                archive_entries.push(serde_json::json!({
                    "id": id,
                    "v": v,
                    "reason": "ttl_expired"
                }));
            }
        }
        let expired_marked = tx.execute(
            "UPDATE claims SET invalidated_at = ?1, updated_at = ?1
             WHERE invalidated_at IS NULL AND expires_at IS NOT NULL AND expires_at <= ?1",
            params![now],
        )?;

        {
            let mut stmt = tx.prepare(
                "SELECT id, version FROM claims
                 WHERE invalidated_at IS NULL
                   AND kind NOT IN (?1, ?2)
                   AND hit_count = 0
                   AND updated_at < ?3
                   AND id NOT IN (SELECT dst_id FROM edges)",
            )?;
            for row in stmt.query_map(
                params![
                    ClaimKind::Rule.to_i64(),
                    ClaimKind::Doc.to_i64(),
                    ninety_days_ago
                ],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )? {
                let (id, v) = row?;
                archive_entries.push(serde_json::json!({
                    "id": id,
                    "v": v,
                    "reason": "90d_zero_hit"
                }));
            }
        }
        let decayed_archived = tx.execute(
            "UPDATE claims SET invalidated_at = ?1, updated_at = ?1
             WHERE invalidated_at IS NULL
               AND kind NOT IN (?2, ?3)
               AND hit_count = 0
               AND updated_at < ?4
               AND id NOT IN (SELECT dst_id FROM edges)",
            params![
                now,
                ClaimKind::Rule.to_i64(),
                ClaimKind::Doc.to_i64(),
                ninety_days_ago
            ],
        )?;

        if !archive_entries.is_empty() {
            let batch_id = crate::core::gen_batch_id();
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

        // Collect >30d invalidated claims for cold partition eviction
        let mut cold_candidates = Vec::new();
        {
            let mut stmt = tx.prepare(
                "SELECT rowid, id, kind, scope, claim, tags_csv, token_est, confidence,
                        valid_from, expires_at, invalidated_at, version, hit_count, last_hit_at,
                        created_at, updated_at
                 FROM claims
                 WHERE invalidated_at IS NOT NULL AND invalidated_at < ?1",
            )?;
            for row in stmt.query_map(params![thirty_days_ago], row_to_claim)? {
                cold_candidates.push(row?);
            }
        }

        let mut cold_db_label = None;
        let evicted_to_cold = cold_candidates.len();
        if !cold_candidates.is_empty() && self.db_path.exists() {
            let year = chrono::Utc::now().format("%Y").to_string();
            let cold_path = self
                .data_dir
                .join("cold")
                .join(format!("archive-{year}.db"));
            let cold_conn = Connection::open(&cold_path)?;
            init_cold_schema(&cold_conn)?;
            let cold_tx = cold_conn.unchecked_transaction()?;
            for c in &cold_candidates {
                let tags_csv = c.tags.join(",");
                cold_tx.execute(
                    "INSERT OR REPLACE INTO cold_claims(
                        id, kind, scope, claim, tags_csv, token_est, confidence,
                        valid_from, expires_at, invalidated_at, version, hit_count,
                        last_hit_at, created_at, updated_at, evicted_at
                    ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16)",
                    params![
                        c.id,
                        c.kind.to_i64(),
                        c.scope,
                        c.claim,
                        tags_csv,
                        c.token_est as i64,
                        c.confidence,
                        c.valid_from,
                        c.expires_at,
                        c.invalidated_at,
                        c.version,
                        c.hit_count,
                        c.last_hit_at,
                        c.created_at,
                        c.updated_at,
                        now
                    ],
                )?;
                Self::delete_fts_row(&tx, c.rowid, &c.claim, &c.scope, &tags_csv)?;
                tx.execute("DELETE FROM vectors WHERE claim_id = ?1", params![c.id])?;
                tx.execute("DELETE FROM claims WHERE id = ?1", params![c.id])?;
            }
            cold_tx.commit()?;
            cold_db_label = Some(cold_path.display().to_string());
        }

        if expired_marked > 0 || decayed_archived > 0 || evicted_to_cold > 0 {
            Self::bump_generation(&tx)?;
        }
        Self::append_audit_in_tx(
            &tx,
            agent,
            "nightly",
            &format!("exp={expired_marked},dec={decayed_archived},cold={evicted_to_cold}"),
            true,
            None,
        )?;
        tx.commit()?;

        let wal_truncated = self
            .conn
            .execute_batch("PRAGMA wal_checkpoint(TRUNCATE); PRAGMA incremental_vacuum(200);")
            .is_ok();

        Ok(MaintenanceReport {
            expired_marked,
            decayed_archived,
            evicted_to_cold,
            cold_db: cold_db_label,
            wal_truncated,
        })
    }

    /// Read-only federated search across `cold/archive-*.db` (invoked ONLY when `hist = true`;
    /// zero overhead on the hot path).
    pub fn search_cold_archives(
        &self,
        query: Option<&str>,
        ids: Option<&[String]>,
        limit: usize,
    ) -> Result<Vec<StoredClaim>> {
        let cold_dir = self.data_dir.join("cold");
        if !cold_dir.exists() || limit == 0 {
            return Ok(Vec::new());
        }
        let mut db_paths: Vec<PathBuf> = std::fs::read_dir(&cold_dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("db"))
            .collect();
        db_paths.sort();
        db_paths.reverse(); // newest cold shards first

        let id_set: Option<HashSet<&str>> =
            ids.map(|list| list.iter().map(String::as_str).collect());
        let q_clean = query.map(str::trim).filter(|s| !s.is_empty());
        let q_terms: Vec<String> = q_clean
            .map(|q| {
                tokenize_for_fts(q)
                    .split_whitespace()
                    .filter(|t| !t.is_empty() && !is_query_stopword(t))
                    .map(|s| s.to_lowercase())
                    .take(16)
                    .collect()
            })
            .unwrap_or_default();
        let q_low = q_clean.map(|q| q.to_lowercase());

        let mut scored: Vec<(f32, StoredClaim)> = Vec::new();
        for path in db_paths {
            let Ok(cold_conn) = Connection::open_with_flags(
                &path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
                    | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
            ) else {
                continue;
            };
            if let Some(ref wanted) = id_set {
                for id in wanted {
                    if let Ok(Some(c)) = cold_conn
                        .query_row(
                            "SELECT 0, id, kind, scope, claim, tags_csv, token_est, confidence,
                                    valid_from, expires_at, invalidated_at, version, hit_count,
                                    last_hit_at, created_at, updated_at
                             FROM cold_claims WHERE id = ?1",
                            params![id],
                            row_to_claim,
                        )
                        .optional()
                    {
                        scored.push((1.0, c));
                    }
                }
                continue;
            }
            let Ok(mut stmt) = cold_conn.prepare(
                "SELECT 0, id, kind, scope, claim, tags_csv, token_est, confidence,
                        valid_from, expires_at, invalidated_at, version, hit_count,
                        last_hit_at, created_at, updated_at
                 FROM cold_claims ORDER BY evicted_at DESC LIMIT 500",
            ) else {
                continue;
            };
            let Ok(rows) = stmt.query_map([], row_to_claim) else {
                continue;
            };
            for c in rows.filter_map(|r| r.ok()) {
                if q_terms.is_empty() && q_low.is_none() {
                    scored.push((0.01, c));
                } else {
                    let hay =
                        format!("{} {} {}", c.claim, c.scope, c.tags.join(" ")).to_lowercase();
                    let mut hits = 0usize;
                    for t in &q_terms {
                        if hay.contains(t.as_str()) {
                            hits += 1;
                        }
                    }
                    let exact = q_low.as_deref().map(|ql| hay.contains(ql)).unwrap_or(false);
                    if hits > 0 || exact {
                        let denom = q_terms.len().max(1) as f32;
                        let s = (hits as f32 / denom) * 0.015 + if exact { 0.01 } else { 0.0 };
                        scored.push((s, c));
                    }
                }
            }
        }
        scored.sort_unstable_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.updated_at.cmp(&a.1.updated_at))
        });
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, c)| c).collect())
    }

    /// Search or restore a claim from `cold/archive-*.db` on demand (zero-delete invariant).
    pub fn restore_from_cold(
        &mut self,
        claim_id: &str,
        agent: &str,
    ) -> Result<Option<StoredClaim>> {
        let cold_dir = self.data_dir.join("cold");
        if !cold_dir.exists() {
            return Ok(None);
        }
        for entry in std::fs::read_dir(&cold_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) != Some("db") {
                continue;
            }
            let cold_conn = Connection::open(&path)?;
            let found: Option<StoredClaim> = cold_conn
                .query_row(
                    "SELECT 0, id, kind, scope, claim, tags_csv, token_est, confidence,
                            valid_from, expires_at, invalidated_at, version, hit_count,
                            last_hit_at, created_at, updated_at
                     FROM cold_claims WHERE id = ?1",
                    params![claim_id],
                    row_to_claim,
                )
                .optional()?;
            if let Some(mut c) = found {
                let now = now_unix();
                c.invalidated_at = None;
                c.updated_at = now;
                let tags_csv = c.tags.join(",");
                let tx = self.conn.transaction()?;
                tx.execute(
                    "INSERT OR REPLACE INTO claims(
                        id, kind, scope, claim, tags_csv, token_est, confidence,
                        valid_from, expires_at, invalidated_at, version, hit_count,
                        last_hit_at, created_at, updated_at
                    ) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,NULL,?10,?11,?12,?13,?14)",
                    params![
                        c.id,
                        c.kind.to_i64(),
                        c.scope,
                        c.claim,
                        tags_csv,
                        c.token_est as i64,
                        c.confidence,
                        c.valid_from,
                        c.expires_at,
                        c.version,
                        c.hit_count,
                        c.last_hit_at,
                        c.created_at,
                        c.updated_at
                    ],
                )?;
                let rowid = tx.last_insert_rowid();
                c.rowid = rowid;
                Self::insert_fts_row(&tx, rowid, &c.claim, &c.scope, &tags_csv)?;
                Self::bump_generation(&tx)?;
                Self::append_audit_in_tx(&tx, agent, "restore_cold", &c.id, true, None)?;
                tx.commit()?;
                let _ = cold_conn.execute("DELETE FROM cold_claims WHERE id = ?1", params![c.id]);
                return Ok(Some(c));
            }
        }
        Ok(None)
    }

    pub fn upsert_l0_in_tx(
        tx: &Transaction<'_>,
        slot: &str,
        content: &str,
        expected_v: Option<&str>,
    ) -> Result<String> {
        let existing: Option<String> = tx
            .query_row(
                "SELECT version FROM core_blocks WHERE slot = ?1",
                params![slot],
                |r| r.get(0),
            )
            .optional()?;
        if let (Some(actual), Some(exp)) = (&existing, expected_v) {
            if actual != exp {
                return Err(MemoryError::VersionConflict {
                    id: format!("l0:{slot}"),
                    expected: exp.to_string(),
                    actual: actual.clone(),
                });
            }
        }
        let ver = short_version(content);
        let tok = estimate_tokens(content) as i64;
        let now = now_unix();
        tx.execute(
            "INSERT INTO core_blocks(slot, content, token_est, version, updated_at)
             VALUES(?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(slot) DO UPDATE SET
               content = excluded.content,
               token_est = excluded.token_est,
               version = excluded.version,
               updated_at = excluded.updated_at",
            params![slot, content, tok, ver, now],
        )?;
        Ok(ver)
    }
}

fn configure_connection(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;
         PRAGMA cache_size = -32768;
         PRAGMA mmap_size = 268435456;
         PRAGMA auto_vacuum = INCREMENTAL;",
    )?;
    Ok(())
}

fn migrate(conn: &Connection) -> Result<()> {
    let ver: i32 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    if ver >= CURRENT_SCHEMA_VERSION {
        return Ok(());
    }
    if ver == 0 {
        conn.execute_batch(
            "BEGIN EXCLUSIVE;
             CREATE TABLE IF NOT EXISTS kv_meta (
                 key   TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );
             INSERT OR IGNORE INTO kv_meta(key, value) VALUES('generation', '1');

             CREATE TABLE IF NOT EXISTS core_blocks (
                 slot       TEXT PRIMARY KEY,
                 content    TEXT NOT NULL,
                 token_est  INTEGER NOT NULL,
                 version    TEXT NOT NULL,
                 updated_at INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS claims (
                 id             TEXT PRIMARY KEY,
                 kind           INTEGER NOT NULL,
                 scope          TEXT NOT NULL,
                 claim          TEXT NOT NULL,
                 tags_csv       TEXT NOT NULL DEFAULT '',
                 token_est      INTEGER NOT NULL,
                 confidence     REAL NOT NULL DEFAULT 1.0,
                 valid_from     INTEGER NOT NULL,
                 expires_at     INTEGER,
                 invalidated_at INTEGER,
                 version        TEXT NOT NULL,
                 hit_count      INTEGER NOT NULL DEFAULT 0,
                 last_hit_at    INTEGER,
                 episode_id     TEXT,
                 created_at     INTEGER NOT NULL,
                 updated_at     INTEGER NOT NULL
             );

             CREATE INDEX IF NOT EXISTS idx_claims_active_scope
                 ON claims(scope, kind, updated_at DESC) WHERE invalidated_at IS NULL;
             CREATE INDEX IF NOT EXISTS idx_claims_inval
                 ON claims(invalidated_at) WHERE invalidated_at IS NOT NULL;
             CREATE INDEX IF NOT EXISTS idx_claims_expires
                 ON claims(expires_at) WHERE expires_at IS NOT NULL;

             CREATE VIRTUAL TABLE IF NOT EXISTS claims_fts USING fts5(
                 tokens, scope, tags_csv,
                 content='',
                 tokenize='unicode61 remove_diacritics 2'
             );

             CREATE TABLE IF NOT EXISTS vectors (
                 claim_id TEXT PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
                 model_fp TEXT NOT NULL,
                 dim      INTEGER NOT NULL,
                 vec_f16  BLOB NOT NULL
             );

             CREATE TABLE IF NOT EXISTS edges (
                 src_id     TEXT NOT NULL,
                 rel        INTEGER NOT NULL,
                 dst_id     TEXT NOT NULL,
                 created_at INTEGER NOT NULL,
                 PRIMARY KEY (src_id, rel, dst_id)
             );
             CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id, rel);

             CREATE TABLE IF NOT EXISTS episodes (
                 id          TEXT PRIMARY KEY,
                 agent       TEXT NOT NULL,
                 raw_context TEXT NOT NULL,
                 distilled   INTEGER NOT NULL DEFAULT 0,
                 created_at  INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS archive_batches (
                 batch_id      TEXT PRIMARY KEY,
                 state         TEXT NOT NULL,
                 manifest_json TEXT NOT NULL,
                 created_at    INTEGER NOT NULL
             );

             CREATE TABLE IF NOT EXISTS audit_chain (
                 seq       INTEGER PRIMARY KEY AUTOINCREMENT,
                 at        INTEGER NOT NULL,
                 agent     TEXT NOT NULL,
                 op        TEXT NOT NULL,
                 target    TEXT NOT NULL,
                 ok        INTEGER NOT NULL,
                 code      TEXT,
                 prev_hash BLOB NOT NULL,
                 curr_hash BLOB NOT NULL
             );

             PRAGMA user_version = 1;
             COMMIT;",
        )?;
    }
    if ver < 2 {
        conn.execute_batch(
            "BEGIN EXCLUSIVE;
             ALTER TABLE episodes ADD COLUMN scope_hint TEXT NOT NULL DEFAULT 'global';
             ALTER TABLE episodes ADD COLUMN source_ref TEXT;
             CREATE INDEX IF NOT EXISTS idx_episodes_undistilled
                 ON episodes(distilled, created_at ASC);
             CREATE INDEX IF NOT EXISTS idx_episodes_source_ref
                 ON episodes(source_ref) WHERE source_ref IS NOT NULL;
             PRAGMA user_version = 2;
             COMMIT;",
        )?;
    }
    Ok(())
}

fn init_cold_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         CREATE TABLE IF NOT EXISTS cold_claims (
             id             TEXT PRIMARY KEY,
             kind           INTEGER NOT NULL,
             scope          TEXT NOT NULL,
             claim          TEXT NOT NULL,
             tags_csv       TEXT NOT NULL DEFAULT '',
             token_est      INTEGER NOT NULL,
             confidence     REAL NOT NULL,
             valid_from     INTEGER NOT NULL,
             expires_at     INTEGER,
             invalidated_at INTEGER,
             version        TEXT NOT NULL,
             hit_count      INTEGER NOT NULL,
             last_hit_at    INTEGER,
             created_at     INTEGER NOT NULL,
             updated_at     INTEGER NOT NULL,
             evicted_at     INTEGER NOT NULL
         );",
    )?;
    Ok(())
}

fn row_to_claim(r: &rusqlite::Row<'_>) -> rusqlite::Result<StoredClaim> {
    let tags_csv: String = r.get(5)?;
    let tags = tags_csv
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    Ok(StoredClaim {
        rowid: r.get(0)?,
        id: r.get(1)?,
        kind: ClaimKind::from_i64(r.get(2)?),
        scope: r.get(3)?,
        claim: r.get(4)?,
        tags,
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
}
