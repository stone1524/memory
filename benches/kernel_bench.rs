use criterion::{Criterion, black_box, criterion_group, criterion_main};
use half::f16;
use memory::core::{ClaimKind, CommitOp, CommitReq, RecallReq};
use memory::engine::MemoryEngine;
use memory::search::{Embedder, TestHashEmbedder, VectorPool, dot_f16_f32, dot_f16_f32_scalar};
use memory::store::Store;
use std::sync::Arc;
use tempfile::TempDir;

fn bench_simd_dot(c: &mut Criterion) {
    let a: Vec<f16> = (0..384)
        .map(|i| f16::from_f32((i as f32 / 384.0) - 0.5))
        .collect();
    let b: Vec<f32> = (0..384).map(|i| ((i * 7) % 384) as f32 / 384.0).collect();

    c.bench_function("dot_f16_f32_384d_simd", |bencher| {
        bencher.iter(|| dot_f16_f32(black_box(&a), black_box(&b)))
    });
    c.bench_function("dot_f16_f32_384d_scalar", |bencher| {
        bencher.iter(|| dot_f16_f32_scalar(black_box(&a), black_box(&b)))
    });
}

fn bench_vector_pool_5k(c: &mut Criterion) {
    let mut pool = VectorPool::new(384);
    let base: Vec<f32> = (0..384).map(|i| ((i % 19) as f32) * 0.05).collect();
    for i in 0..5_000usize {
        let scope = if i % 4 == 0 {
            "proj:memory".to_string()
        } else {
            "global".to_string()
        };
        pool.upsert(
            i as i64,
            format!("c_{i:08x}"),
            scope,
            ClaimKind::Fact,
            &base,
        );
    }

    c.bench_function("vector_pool_5k_top100_scoped", |bencher| {
        bencher.iter(|| pool.search_top_k_scoped(black_box(&base), 100, Some("proj:memory"), false))
    });
}

fn bench_warm_recall(c: &mut Criterion) {
    let dir = TempDir::new().unwrap();
    let emb: Arc<dyn Embedder> = Arc::new(TestHashEmbedder::new(64));
    let mut engine = MemoryEngine::open(Store::open(dir.path()).unwrap(), emb).unwrap();
    let ops: Vec<CommitOp> = (0..200)
        .map(|i| CommitOp::Add {
            k: if i % 5 == 0 {
                ClaimKind::Rule
            } else {
                ClaimKind::Fact
            },
            s: if i % 2 == 0 {
                "proj:memory".into()
            } else {
                "global".into()
            },
            c: format!("Atomic claim #{i}: SQLite WAL hybrid RRF benchmark item token_{i}."),
            tags: vec![format!("tag_{}", i % 10)],
            sup: vec![],
            dep: vec![],
            rel: vec![],
            ttl_s: None,
            conf: Some(0.95),
        })
        .collect();
    engine.commit(CommitReq { ops }, "bench").unwrap();

    c.bench_function("warm_recall_200_claims", |bencher| {
        bencher.iter(|| {
            engine
                .recall(RecallReq {
                    q: Some("SQLite WAL hybrid RRF token_42".into()),
                    scope: Some("proj:memory".into()),
                    budget: Some(800),
                    ..Default::default()
                })
                .unwrap()
        })
    });
}

criterion_group!(
    benches,
    bench_simd_dot,
    bench_vector_pool_5k,
    bench_warm_recall
);
criterion_main!(benches);
