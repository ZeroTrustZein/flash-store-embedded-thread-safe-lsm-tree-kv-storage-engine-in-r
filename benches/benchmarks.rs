use criterion::{black_box, criterion_group, criterion_main, Criterion};
use flash_store::prelude::*;
use tempfile::tempdir;

fn bench_puts(c: &mut Criterion) {
    c.bench_function("flashstore_put_seq", |b| {
        let dir = tempdir().unwrap();
        let options = OptionsBuilder::new().dir(dir.path()).build();
        let db = FlashStore::open(options).unwrap();
        let mut i = 0u64;

        b.iter(|| {
            i += 1;
            let key = format!("bench_key_{:08}", i);
            let val = format!("bench_val_{:08}", i);
            db.put(black_box(key.into_bytes()), black_box(val.into_bytes()))
                .unwrap();
        });
    });
}

fn bench_gets(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let options = OptionsBuilder::new().dir(dir.path()).build();
    let db = FlashStore::open(options).unwrap();

    for i in 0..10_000 {
        let key = format!("bench_key_{:08}", i);
        let val = format!("bench_val_{:08}", i);
        db.put(key.into_bytes(), val.into_bytes()).unwrap();
    }

    c.bench_function("flashstore_get_hit", |b| {
        let mut i = 0u64;
        b.iter(|| {
            i = (i + 1) % 10_000;
            let key = format!("bench_key_{:08}", i);
            let _ = db.get(black_box(key.as_bytes())).unwrap();
        });
    });
}

fn bench_feature_store(c: &mut Criterion) {
    let dir = tempdir().unwrap();
    let engine = FeatureStoreEngine::open(dir.path()).unwrap();
    let view_def = FeatureViewDefinition::builder("user_features", "user_id")
        .feature(FeatureSchema::builder("score", FeatureDataType::Float64).build())
        .feature(FeatureSchema::builder("count", FeatureDataType::Int64).build())
        .build();
    engine.register_view(view_def, None).unwrap();

    let mut i = 0u64;
    c.bench_function("feature_store_ingest_batch", |b| {
        b.iter(|| {
            i += 1;
            let mut batch = FeatureBatch::new(Some(FeatureViewId::new("user_features")));
            batch.push(
                FeatureRecord::new("user_features", format!("u_{:06}", i), 1000)
                    .with_feature("score", 99.5f64)
                    .with_feature("count", 10i64),
            );
            engine.ingest_batch(black_box(&batch)).unwrap();
        });
    });

    let on_req = OnlineFeatureRequest::new("user_features", vec!["u_000001".into()]);
    c.bench_function("feature_store_get_online", |b| {
        b.iter(|| {
            let _ = engine.get_online(black_box(&on_req)).unwrap();
        });
    });
}

criterion_group!(benches, bench_puts, bench_gets, bench_feature_store);
criterion_main!(benches);
