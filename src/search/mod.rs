//! Local ONNX semantic embeddings (lazy-loaded INT8 multilingual) and contiguous f16 vector pool.

#[cfg(feature = "semantic")]
use crate::core::MemoryError;
use crate::core::{ClaimKind, Result};
use crate::store::Store;
use half::f16;
use rusqlite::params;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "semantic")]
use std::sync::OnceLock;

pub trait Embedder: Send + Sync {
    fn model_fingerprint(&self) -> &str;
    fn dim(&self) -> usize;
    fn is_semantic(&self) -> bool;
    fn encode_query(&self, text: &str) -> Result<Vec<f32>>;
    fn encode_passage(&self, text: &str) -> Result<Vec<f32>>;
    fn encode_passages(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.encode_passage(t)?);
        }
        Ok(out)
    }
    fn prewarm(&self) -> Result<()> {
        Ok(())
    }
}

/// Zero-dependency lexical-only embedder (used when `--no-semantic` or in offline unit tests).
pub struct LexicalOnlyEmbedder;

impl Embedder for LexicalOnlyEmbedder {
    fn model_fingerprint(&self) -> &str {
        "lexical-only"
    }
    fn dim(&self) -> usize {
        0
    }
    fn is_semantic(&self) -> bool {
        false
    }
    fn encode_query(&self, _text: &str) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }
    fn encode_passage(&self, _text: &str) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }
}

/// Deterministic lightweight hash-projection embedder strictly for fast deterministic unit/benchmark tests.
pub struct TestHashEmbedder {
    dim: usize,
}

impl TestHashEmbedder {
    pub fn new(dim: usize) -> Self {
        Self { dim }
    }

    fn project(&self, text: &str) -> Vec<f32> {
        let mut v = vec![0.0f32; self.dim];
        let tokens = crate::store::tokenize_for_fts(text);
        for tok in tokens.split_whitespace() {
            let mut h: u64 = 14695981039346656037;
            for b in tok.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            let idx = (h as usize) % self.dim;
            let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
            v[idx] += sign;
        }
        l2_normalize(&mut v);
        v
    }
}

impl Embedder for TestHashEmbedder {
    fn model_fingerprint(&self) -> &str {
        "test-hash-64"
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn is_semantic(&self) -> bool {
        true
    }
    fn encode_query(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.project(text))
    }
    fn encode_passage(&self, text: &str) -> Result<Vec<f32>> {
        Ok(self.project(text))
    }
}

#[cfg(feature = "semantic")]
const QUERY_CACHE_CAP: usize = 128;

#[cfg(feature = "semantic")]
pub struct LocalOnnxEmbedder {
    model_name: String,
    fingerprint: String,
    dim: usize,
    use_e5_prefix: bool,
    cache_dir: PathBuf,
    inner: OnceLock<std::result::Result<std::sync::Mutex<fastembed::TextEmbedding>, String>>,
    query_cache: std::sync::Mutex<std::collections::VecDeque<(String, Vec<f32>)>>,
}

#[cfg(feature = "semantic")]
impl LocalOnnxEmbedder {
    pub fn new(model_name: Option<&str>, cache_dir: PathBuf) -> Self {
        let chosen = model_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("bge-small-zh-v1.5");
        let (dim, use_e5_prefix) = match chosen.to_lowercase().as_str() {
            "bge-small-zh-v1.5" | "baai/bge-small-zh-v1.5" => (512, false),
            "bge-large-zh-v1.5" | "baai/bge-large-zh-v1.5" => (1024, false),
            "multilingual-e5-base" | "intfloat/multilingual-e5-base" => (768, true),
            "multilingual-e5-large" | "intfloat/multilingual-e5-large" => (1024, true),
            "all-minilm-l6-v2" | "all-minilm-l6-v2-q" => (384, false),
            "jina-embeddings-v2-base-code" | "jinaai/jina-embeddings-v2-base-code" => (768, false),
            _ => (384, true), // multilingual-e5-small
        };
        Self {
            model_name: chosen.to_string(),
            fingerprint: format!("fastembed:{chosen}:{dim}"),
            dim,
            use_e5_prefix,
            cache_dir,
            inner: OnceLock::new(),
            query_cache: std::sync::Mutex::new(std::collections::VecDeque::with_capacity(
                QUERY_CACHE_CAP,
            )),
        }
    }

    fn resolve_enum(&self) -> fastembed::EmbeddingModel {
        match self.model_name.to_lowercase().as_str() {
            "bge-small-zh-v1.5" | "baai/bge-small-zh-v1.5" => {
                fastembed::EmbeddingModel::BGESmallZHV15
            }
            "bge-large-zh-v1.5" | "baai/bge-large-zh-v1.5" => {
                fastembed::EmbeddingModel::BGELargeZHV15
            }
            "multilingual-e5-base" | "intfloat/multilingual-e5-base" => {
                fastembed::EmbeddingModel::MultilingualE5Base
            }
            "multilingual-e5-large" | "intfloat/multilingual-e5-large" => {
                fastembed::EmbeddingModel::MultilingualE5Large
            }
            "all-minilm-l6-v2" => fastembed::EmbeddingModel::AllMiniLML6V2,
            "all-minilm-l6-v2-q" => fastembed::EmbeddingModel::AllMiniLML6V2Q,
            "jina-embeddings-v2-base-code" | "jinaai/jina-embeddings-v2-base-code" => {
                fastembed::EmbeddingModel::JinaEmbeddingsV2BaseCode
            }
            _ => fastembed::EmbeddingModel::MultilingualE5Small,
        }
    }

    fn get_or_init(&self) -> Result<&std::sync::Mutex<fastembed::TextEmbedding>> {
        let res = self.inner.get_or_init(|| {
            let _ = std::fs::create_dir_all(&self.cache_dir);
            // Auto-discover colocated ONNX Runtime shared library for `semantic-dynamic` builds.
            if std::env::var_os("ORT_DYLIB_PATH").is_none()
                && let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                let lib_name = if cfg!(windows) {
                    "onnxruntime.dll"
                } else if cfg!(target_os = "macos") {
                    "libonnxruntime.dylib"
                } else {
                    "libonnxruntime.so"
                };
                let candidate = dir.join(lib_name);
                if candidate.is_file() {
                    // SAFETY: Called once inside OnceLock before ONNX Runtime initializes.
                    unsafe {
                        std::env::set_var("ORT_DYLIB_PATH", &candidate);
                    }
                }
            }
            // Prefer offline cache when model files are already staged under cache_dir.
            if std::env::var_os("HF_HUB_OFFLINE").is_none() {
                let model_cached = std::fs::read_dir(&self.cache_dir)
                    .ok()
                    .map(|rd| {
                        let key = self.model_name.to_ascii_lowercase();
                        rd.filter_map(|e| e.ok()).any(|e| {
                            e.file_name()
                                .to_string_lossy()
                                .to_ascii_lowercase()
                                .contains(&key)
                        })
                    })
                    .unwrap_or(false);
                if model_cached {
                    unsafe {
                        std::env::set_var("HF_HUB_OFFLINE", "1");
                    }
                }
            }
            let opts = fastembed::InitOptions::new(self.resolve_enum())
                .with_cache_dir(self.cache_dir.clone())
                .with_show_download_progress(false);
            fastembed::TextEmbedding::try_new(opts)
                .map(std::sync::Mutex::new)
                .map_err(|e| e.to_string())
        });
        match res {
            Ok(m) => Ok(m),
            Err(e) => Err(MemoryError::Internal(format!(
                "onnx embedder init failed: {e}"
            ))),
        }
    }

    fn encode_raw(&self, text: &str) -> Result<Vec<f32>> {
        let mutex = self.get_or_init()?;
        let guard = mutex
            .lock()
            .map_err(|_| MemoryError::Internal("embedder mutex poisoned".into()))?;
        let mut vecs = guard
            .embed(vec![text.to_string()], None)
            .map_err(|e| MemoryError::Internal(format!("onnx encode failed: {e}")))?;
        let mut v = vecs.pop().unwrap_or_default();
        l2_normalize(&mut v);
        Ok(v)
    }
}

#[cfg(feature = "semantic")]
impl Embedder for LocalOnnxEmbedder {
    fn model_fingerprint(&self) -> &str {
        &self.fingerprint
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn is_semantic(&self) -> bool {
        true
    }
    fn encode_query(&self, text: &str) -> Result<Vec<f32>> {
        if let Ok(mut cache) = self.query_cache.lock()
            && let Some(pos) = cache.iter().position(|(k, _)| k == text)
            && let Some(entry) = cache.remove(pos)
        {
            let vec = entry.1.clone();
            cache.push_back(entry);
            return Ok(vec);
        }
        let vec = if self.use_e5_prefix {
            self.encode_raw(&format!("query: {text}"))?
        } else {
            self.encode_raw(text)?
        };
        if let Ok(mut cache) = self.query_cache.lock() {
            if cache.len() >= QUERY_CACHE_CAP {
                cache.pop_front();
            }
            cache.push_back((text.to_string(), vec.clone()));
        }
        Ok(vec)
    }
    fn encode_passage(&self, text: &str) -> Result<Vec<f32>> {
        if self.use_e5_prefix {
            self.encode_raw(&format!("passage: {text}"))
        } else {
            self.encode_raw(text)
        }
    }
    fn encode_passages(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let inputs: Vec<String> = if self.use_e5_prefix {
            texts.iter().map(|t| format!("passage: {t}")).collect()
        } else {
            texts.to_vec()
        };
        let mutex = self.get_or_init()?;
        let guard = mutex
            .lock()
            .map_err(|_| MemoryError::Internal("embedder mutex poisoned".into()))?;
        let mut vecs = guard
            .embed(inputs, None)
            .map_err(|e| MemoryError::Internal(format!("onnx batch encode failed: {e}")))?;
        for v in &mut vecs {
            l2_normalize(v);
        }
        Ok(vecs)
    }
    fn prewarm(&self) -> Result<()> {
        let _ = self.get_or_init()?;
        let _ = self.encode_raw("warmup");
        Ok(())
    }
}

pub fn build_embedder(
    semantic: bool,
    model: Option<&str>,
    cache_dir: PathBuf,
) -> Arc<dyn Embedder> {
    if !semantic {
        return Arc::new(LexicalOnlyEmbedder);
    }
    #[cfg(feature = "semantic")]
    {
        Arc::new(LocalOnnxEmbedder::new(model, cache_dir))
    }
    #[cfg(not(feature = "semantic"))]
    {
        let _ = (model, cache_dir);
        Arc::new(LexicalOnlyEmbedder)
    }
}

pub fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = norm_sq.sqrt().recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&f16::from_f32(x).to_le_bytes());
    }
    out
}

pub fn f16_bytes_to_f16_vec(bytes: &[u8]) -> Vec<f16> {
    bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[derive(Debug, Clone)]
struct VecSlot {
    rowid: i64,
    claim_id: String,
    scope: String,
    #[allow(dead_code)]
    kind: ClaimKind,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PoolCalibration {
    pub pairs_sampled: usize,
    pub mean: f32,
    pub std: f32,
    pub sem_floor: f32,
    pub sem_floor_cross: f32,
    pub warn_floor: f32,
    pub dedup_floor: f32,
}

impl PoolCalibration {
    pub fn default_for_model(model_fp: &str) -> Self {
        if model_fp.starts_with("test-hash:") {
            Self {
                pairs_sampled: 0,
                mean: 0.0,
                std: 0.0,
                sem_floor: 0.45,
                sem_floor_cross: 0.40,
                warn_floor: 0.86,
                dedup_floor: 0.985,
            }
        } else if model_fp.to_ascii_lowercase().contains("e5") {
            Self {
                pairs_sampled: 0,
                mean: 0.84,
                std: 0.03,
                sem_floor: 0.88,
                sem_floor_cross: 0.82,
                warn_floor: 0.93,
                dedup_floor: 0.985,
            }
        } else {
            Self {
                pairs_sampled: 0,
                mean: 0.34,
                std: 0.08,
                sem_floor: 0.52,
                sem_floor_cross: 0.42,
                warn_floor: 0.82,
                dedup_floor: 0.985,
            }
        }
    }
}

/// Contiguous in-memory f16 vector pool for sub-millisecond SIMD-friendly cosine similarity.
pub struct VectorPool {
    dim: usize,
    model_fp: String,
    slots: Vec<VecSlot>,
    /// Flat row-major buffer of length `slots.len() * dim`.
    data: Vec<f16>,
    id_to_idx: HashMap<String, usize>,
    calibration: PoolCalibration,
}

impl VectorPool {
    pub fn new(dim: usize) -> Self {
        Self::new_for_model(dim, "")
    }

    pub fn new_for_model(dim: usize, model_fp: &str) -> Self {
        Self {
            dim,
            model_fp: model_fp.to_string(),
            slots: Vec::new(),
            data: Vec::new(),
            id_to_idx: HashMap::new(),
            calibration: PoolCalibration::default_for_model(model_fp),
        }
    }

    pub fn calibration(&self) -> PoolCalibration {
        self.calibration
    }

    /// Calibrate semantic and conflict floors from pairwise cosine distribution of active non-private vectors.
    pub fn recalibrate(&mut self) {
        if self.model_fp.starts_with("test-hash:") || self.dim == 0 {
            self.calibration = PoolCalibration::default_for_model(&self.model_fp);
            return;
        }
        let pub_indices: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| !crate::scope::is_private_scope(&s.scope))
            .map(|(i, _)| i)
            .collect();
        let n = pub_indices.len();
        if n < 6 {
            self.calibration = PoolCalibration::default_for_model(&self.model_fp);
            return;
        }

        // Sample up to ~1000 distinct non-private pairs deterministically (O(1000) dot products < 0.2ms)
        let cap_nodes = n.min(48);
        let step = (n / cap_nodes).max(1);
        let sampled_nodes: Vec<usize> = pub_indices
            .into_iter()
            .step_by(step)
            .take(cap_nodes)
            .collect();
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for i in 0..sampled_nodes.len() {
            let ia = sampled_nodes[i];
            let a = &self.data[ia * self.dim..(ia + 1) * self.dim];
            let a_f32: Vec<f32> = a.iter().map(|v| v.to_f32()).collect();
            for &ib in &sampled_nodes[i + 1..] {
                let b = &self.data[ib * self.dim..(ib + 1) * self.dim];
                let cos = dot_f16_f32(b, &a_f32) as f64;
                sum += cos;
                sum_sq += cos * cos;
                count += 1;
            }
        }
        if count < 10 {
            self.calibration = PoolCalibration::default_for_model(&self.model_fp);
            return;
        }
        let mean = (sum / count as f64) as f32;
        let var = ((sum_sq / count as f64) - (mean as f64) * (mean as f64)).max(1e-6);
        let std = (var.sqrt()) as f32;
        let sem_floor = (mean + 1.85 * std).clamp(0.48, 0.92);
        let sem_floor_cross = (sem_floor - 0.10).clamp(0.40, 0.86);
        let warn_floor = (mean + 3.20 * std).clamp(0.80, 0.96);
        let r4 = |x: f32| (x * 1000.0).round() / 1000.0;
        self.calibration = PoolCalibration {
            pairs_sampled: count,
            mean: r4(mean),
            std: r4(std),
            sem_floor: r4(sem_floor),
            sem_floor_cross: r4(sem_floor_cross),
            warn_floor: r4(warn_floor),
            dedup_floor: 0.985,
        };
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn load_from_store(store: &Store, model_fp: &str, dim: usize) -> Result<Self> {
        let mut pool = Self::new_for_model(dim, model_fp);
        if dim == 0 {
            return Ok(pool);
        }
        let mut stmt = store.conn.prepare(
            "SELECT c.rowid, c.id, c.scope, c.kind, v.vec_f16
             FROM vectors v
             JOIN claims c ON c.id = v.claim_id
             WHERE v.model_fp = ?1 AND v.dim = ?2 AND c.invalidated_at IS NULL",
        )?;
        let rows = stmt.query_map(params![model_fp, dim as i64], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                ClaimKind::from_i64(r.get::<_, i64>(3)?),
                r.get::<_, Vec<u8>>(4)?,
            ))
        })?;
        for row in rows {
            let (rowid, id, scope, kind, bytes) = row?;
            let vec_f16 = f16_bytes_to_f16_vec(&bytes);
            if vec_f16.len() == dim {
                let idx = pool.slots.len();
                pool.slots.push(VecSlot {
                    rowid,
                    claim_id: id.clone(),
                    scope,
                    kind,
                });
                pool.data.extend_from_slice(&vec_f16);
                pool.id_to_idx.insert(id, idx);
            }
        }
        pool.recalibrate();
        Ok(pool)
    }

    pub fn upsert(
        &mut self,
        rowid: i64,
        claim_id: String,
        scope: String,
        kind: ClaimKind,
        vec: &[f32],
    ) {
        if self.dim == 0 || vec.len() != self.dim {
            return;
        }
        if let Some(&idx) = self.id_to_idx.get(&claim_id) {
            self.slots[idx] = VecSlot {
                rowid,
                claim_id,
                scope,
                kind,
            };
            let base = idx * self.dim;
            for (i, &val) in vec.iter().enumerate() {
                self.data[base + i] = f16::from_f32(val);
            }
        } else {
            let idx = self.slots.len();
            self.slots.push(VecSlot {
                rowid,
                claim_id: claim_id.clone(),
                scope,
                kind,
            });
            for &val in vec {
                self.data.push(f16::from_f32(val));
            }
            self.id_to_idx.insert(claim_id, idx);
        }
    }

    pub fn remove(&mut self, claim_id: &str) {
        let Some(idx) = self.id_to_idx.remove(claim_id) else {
            return;
        };
        let last = self.slots.len() - 1;
        if idx != last {
            let moved_id = self.slots[last].claim_id.clone();
            self.slots.swap(idx, last);
            let dst = idx * self.dim;
            let src = last * self.dim;
            for i in 0..self.dim {
                self.data[dst + i] = self.data[src + i];
            }
            self.id_to_idx.insert(moved_id, idx);
        }
        self.slots.pop();
        self.data.truncate(self.slots.len() * self.dim);
    }

    /// Top-K cosine search using zero-allocation index scoring (`select_nth_unstable_by`, O(N)).
    /// Only materializes `claim_id` Strings for the final Top-K winners.
    pub fn search_top_k(
        &self,
        query: &[f32],
        k: usize,
        scope_prefix: Option<&str>,
    ) -> Vec<(i64, String, f32)> {
        self.search_top_k_scoped(query, k, scope_prefix, true)
    }

    /// Top-K cosine search supporting Dual-Tier scope fusion (`strict = false` includes `global` alongside `proj:*`).
    pub fn search_top_k_scoped(
        &self,
        query: &[f32],
        k: usize,
        scope_prefix: Option<&str>,
        strict: bool,
    ) -> Vec<(i64, String, f32)> {
        if self.dim == 0 || query.len() != self.dim || self.slots.is_empty() || k == 0 {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.slots.len());
        for (idx, slot) in self.slots.iter().enumerate() {
            if !crate::scope::evaluate_scope_tier(&slot.scope, scope_prefix, strict).is_match() {
                continue;
            }
            let slice = &self.data[idx * self.dim..(idx + 1) * self.dim];
            let cos = dot_f16_f32(slice, query);
            scored.push((idx, cos));
        }
        if scored.len() > k {
            scored.select_nth_unstable_by(k, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored.truncate(k);
        }
        scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .map(|(idx, cos)| {
                let slot = &self.slots[idx];
                (slot.rowid, slot.claim_id.clone(), cos)
            })
            .collect()
    }

    /// Find nearest active claims in the exact same scope (real-time ingestion dedup & conflict gate).
    pub fn nearest_in_scope(&self, vec: &[f32], scope: &str, top_k: usize) -> Vec<(String, f32)> {
        if self.dim == 0
            || vec.len() != self.dim
            || self.slots.is_empty()
            || crate::scope::is_private_scope(scope)
        {
            return Vec::new();
        }
        let mut scored: Vec<(usize, f32)> = Vec::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.scope != scope {
                continue;
            }
            let slice = &self.data[idx * self.dim..(idx + 1) * self.dim];
            let cos = dot_f16_f32(slice, vec);
            if cos >= 0.78 {
                scored.push((idx, cos));
            }
        }
        scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);
        scored
            .into_iter()
            .map(|(idx, cos)| (self.slots[idx].claim_id.clone(), cos))
            .collect()
    }

    /// Scan same-scope active vector pairs whose cosine lies in `[min_cos, max_cos)` for conflict audit.
    pub fn find_near_conflict_pairs(
        &self,
        min_cos: f32,
        max_cos: f32,
        limit: usize,
    ) -> Vec<(String, String, String, f32)> {
        if self.dim == 0 || self.slots.len() < 2 || limit == 0 {
            return Vec::new();
        }
        let mut by_scope: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, slot) in self.slots.iter().enumerate() {
            if crate::scope::is_private_scope(&slot.scope) {
                continue;
            }
            by_scope.entry(slot.scope.as_str()).or_default().push(idx);
        }
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for indices in by_scope.values() {
            if indices.len() < 2 {
                continue;
            }
            // Cap O(N^2) pairwise scan per scope to keep ops conflicts sub-10ms on large corpora
            let capped = &indices[..indices.len().min(600)];
            for i in 0..capped.len() {
                let ia = capped[i];
                let a = &self.data[ia * self.dim..(ia + 1) * self.dim];
                let a_f32: Vec<f32> = a.iter().map(|v| v.to_f32()).collect();
                for &ib in &capped[i + 1..] {
                    let b = &self.data[ib * self.dim..(ib + 1) * self.dim];
                    let cos = dot_f16_f32(b, &a_f32);
                    if cos >= min_cos && cos < max_cos {
                        pairs.push((ia, ib, cos));
                    }
                }
            }
        }
        pairs.sort_unstable_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(limit);
        pairs
            .into_iter()
            .map(|(ia, ib, cos)| {
                (
                    self.slots[ia].claim_id.clone(),
                    self.slots[ib].claim_id.clone(),
                    self.slots[ia].scope.clone(),
                    cos,
                )
            })
            .collect()
    }
}

/// Return the active SIMD acceleration backend used for f16×f32 vector dot products.
pub fn simd_backend_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            return "avx2+f16c+fma";
        }
    }
    "scalar-unrolled"
}

/// Public scalar reference f16×f32 dot product (used as fallback and SIMD parity oracle).
#[inline]
pub fn dot_f16_f32_scalar(a: &[f16], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let chunks = n / 4;
    for i in 0..chunks {
        let j = i * 4;
        acc0 += a[j].to_f32() * b[j];
        acc1 += a[j + 1].to_f32() * b[j + 1];
        acc2 += a[j + 2].to_f32() * b[j + 2];
        acc3 += a[j + 3].to_f32() * b[j + 3];
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    for i in (chunks * 4)..n {
        sum += a[i].to_f32() * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot_f16_f32_avx2_f16c(a: &[f16], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    const _: () = assert!(std::mem::size_of::<f16>() == 2);
    let n = a.len().min(b.len());
    let a_ptr = a.as_ptr() as *const u16;
    let b_ptr = b.as_ptr();
    unsafe {
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            let ah0 = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
            let af0 = _mm256_cvtph_ps(ah0);
            let bf0 = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(af0, bf0, acc0);

            let ah1 = _mm_loadu_si128(a_ptr.add(i + 8) as *const __m128i);
            let af1 = _mm256_cvtph_ps(ah1);
            let bf1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            acc1 = _mm256_fmadd_ps(af1, bf1, acc1);
            i += 16;
        }
        acc0 = _mm256_add_ps(acc0, acc1);
        while i + 8 <= n {
            let ah = _mm_loadu_si128(a_ptr.add(i) as *const __m128i);
            let af = _mm256_cvtph_ps(ah);
            let bf = _mm256_loadu_ps(b_ptr.add(i));
            acc0 = _mm256_fmadd_ps(af, bf, acc0);
            i += 8;
        }
        let hi = _mm256_extractf128_ps(acc0, 1);
        let lo = _mm256_castps256_ps128(acc0);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sums = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < n {
            total += a[i].to_f32() * b[i];
            i += 1;
        }
        total
    }
}

/// Hardware-accelerated f16×f32 dot product (`AVX2+F16C+FMA` on x86_64, scalar fallback elsewhere).
#[inline]
pub fn dot_f16_f32(a: &[f16], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if a.len() >= 16
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU features verified at runtime above; bounds checked inside.
            return unsafe { dot_f16_f32_avx2_f16c(a, b) };
        }
    }
    dot_f16_f32_scalar(a, b)
}

pub fn scope_matches(actual: &str, filter: &str) -> bool {
    if filter.is_empty() || filter == "*" {
        return true;
    }
    if filter.ends_with(':') || filter.ends_with('/') {
        actual.starts_with(filter)
    } else {
        actual == filter || actual.starts_with(&format!("{filter}:"))
    }
}
