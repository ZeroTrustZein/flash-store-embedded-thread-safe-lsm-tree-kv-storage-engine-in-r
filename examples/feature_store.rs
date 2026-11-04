//! # FlashStore Real-Time and Columnar Feature Store Example
//!
//! Demonstrates the complete feature store lifecycle in FlashStore:
//! 1. Initializing the unified `FeatureStoreEngine`.
//! 2. Registering a strongly typed `FeatureViewDefinition` with schemas and tags.
//! 3. Ingesting dual-write feature batches into both online LSM and offline columnar stores.
//! 4. Querying point-in-time online features with column projections.
//! 5. Executing historical queries across offline Parquet row groups.
//! 6. Streaming event aggregation with tumbling windows and Welford accumulators.
//! 7. Detecting statistical distribution drift between baseline and production features.
//! 8. Inspecting operational telemetry and telemetry metrics.

use std::collections::HashMap;
use tempfile::tempdir;

use flash_store::error::Result;
use flash_store::feature_store::{
    AggregationFunction, BaselineFeatureDistribution, DriftDetector, ExtractorSpec, FeatureBatch,
    FeatureDataType, FeatureName, FeatureRecord, FeatureSchema, FeatureStoreEngine,
    FeatureStreamPipeline, FeatureViewDefinition, FeatureViewId, HistoricalFeatureRequest,
    OnlineFeatureRequest, PipelineConfig, PipelineId, StreamEvent, StreamingAccumulator,
    StreamingPipeline, WindowType,
};

fn main() -> Result<()> {
    println!("=== FlashStore Feature Store Subsystem Demo ===\n");

    // 1. Initialize embedded FeatureStoreEngine
    let dir = tempdir().map_err(flash_store::FlashStoreError::Io)?;
    let engine = FeatureStoreEngine::open(dir.path())?;
    println!("[1/7] Opened FeatureStoreEngine at {:?}", dir.path());

    // 2. Register Feature View definition
    let view_id = FeatureViewId::new("user_engagement");
    let view_def = FeatureViewDefinition::builder("user_engagement", "user_id")
        .description("Real-time user engagement and commerce features")
        .feature(
            FeatureSchema::builder("click_count", FeatureDataType::Int64)
                .description("Total clicks recorded in 24h")
                .nullable(false)
                .tag("tier", "p0")
                .build(),
        )
        .feature(
            FeatureSchema::builder("avg_dwell_time_sec", FeatureDataType::Float64)
                .description("Average session dwell time")
                .nullable(false)
                .build(),
        )
        .feature(
            FeatureSchema::builder("primary_interest", FeatureDataType::String)
                .description("Top predicted category")
                .nullable(true)
                .build(),
        )
        .build();

    engine.register_view(view_def.clone(), None)?;
    println!(
        "[2/7] Registered Feature View: '{}' with {} features.",
        view_id,
        view_def.features.len()
    );

    // 3. Dual-write ingestion into Online (LSM) and Offline (Columnar Parquet)
    let mut batch = FeatureBatch::new(Some(view_id.clone()));
    batch.push(
        FeatureRecord::new("user_engagement", "usr_1001", 1_700_000_000_000)
            .with_feature("click_count", 42i64)
            .with_feature("avg_dwell_time_sec", 128.5f64)
            .with_feature("primary_interest", "technology".to_string()),
    );
    batch.push(
        FeatureRecord::new("user_engagement", "usr_1002", 1_700_000_000_000)
            .with_feature("click_count", 15i64)
            .with_feature("avg_dwell_time_sec", 45.2f64)
            .with_feature("primary_interest", "finance".to_string()),
    );
    engine.ingest_batch(&batch)?;
    println!(
        "[3/7] Ingested batch with {} records (dual-write active).",
        batch.len()
    );

    // 4. Online point-in-time low-latency retrieval
    let online_req = OnlineFeatureRequest::new(
        "user_engagement",
        vec!["usr_1001".into(), "usr_1002".into(), "usr_missing".into()],
    )
    .with_features(vec![
        FeatureName::new("click_count"),
        FeatureName::new("primary_interest"),
    ]);

    let online_resp = engine.get_online(&online_req)?;
    println!(
        "[4/7] Online retrieval completed: {} found, {} missing.",
        online_resp.records.len(),
        online_resp.missing_keys.len()
    );
    for rec in &online_resp.records {
        println!(
            "      -> Entity: {}, click_count: {:?}, primary_interest: {:?}",
            rec.entity_id,
            rec.get("click_count"),
            rec.get("primary_interest")
        );
    }

    // 5. Offline historical snapshot query
    let hist_req = HistoricalFeatureRequest {
        view_id: view_id.clone(),
        entity_keys: vec!["usr_1001".into()],
        feature_names: vec![FeatureName::new("avg_dwell_time_sec")],
        start_time_millis: 1_699_000_000_000,
        end_time_millis: 1_701_000_000_000,
        as_of_timestamps: None,
    };
    let hist_resp = engine.query_historical(&hist_req)?;
    println!(
        "[5/7] Historical columnar query returned {} rows across {} row group(s).",
        hist_resp.total_rows,
        hist_resp.row_groups.len()
    );

    // 6. Streaming windowed aggregation pipeline
    let p_cfg = PipelineConfig {
        id: PipelineId::new("click-agg-pipeline"),
        watermark_delay_millis: 500,
        batch_size: 50,
        flush_interval_millis: 1000,
    };
    let mut pipeline =
        StreamingPipeline::new("user_engagement", p_cfg).with_extractor(ExtractorSpec::new(
            "click_count",
            "clicks",
            AggregationFunction::Sum,
            WindowType::Tumbling {
                duration_millis: 1000,
            },
        ));

    let event1 = StreamEvent::new("ev-1", "user_click", "usr_1003", 100).with_field("clicks", 5.0);
    let event2 = StreamEvent::new("ev-2", "user_click", "usr_1003", 250).with_field("clicks", 7.0);
    pipeline.process_event(event1)?;
    pipeline.process_event(event2)?;
    let flushed_records = pipeline.flush()?;
    println!(
        "[6/7] Streaming pipeline flushed {} aggregated feature record(s):",
        flushed_records.len()
    );
    for r in &flushed_records {
        println!(
            "      -> Entity: {}, Aggregated click_count: {:?}",
            r.entity_id,
            r.get("click_count")
        );
    }

    // 7. Statistical Feature Drift Evaluation
    let detector = DriftDetector::new(2.5);
    detector.set_baseline(
        FeatureName::new("avg_dwell_time_sec"),
        BaselineFeatureDistribution::new(45.0, 5.0, 20.0, 70.0, 1000),
    );

    let mut current_accs = HashMap::new();
    let mut dwell_acc = StreamingAccumulator::new();
    // Simulate drifted sample with high mean
    for &sample in &[85.0, 92.0, 88.0, 90.5, 87.0] {
        dwell_acc.update(sample);
    }
    current_accs.insert(FeatureName::new("avg_dwell_time_sec"), dwell_acc);

    let drift_report = detector.evaluate_accumulators(&current_accs);
    println!(
        "[7/7] Feature Drift Analysis: checked={}, drifted={:?}, warnings={:?}",
        drift_report.total_features_checked, drift_report.drifted_features, drift_report.warnings
    );

    let metrics = engine.metrics();
    println!(
        "\nFeature Store Engine metrics: online_reads={}, online_writes={}",
        metrics.online_reads, metrics.online_writes
    );

    println!("\n=== Feature Store Demo Finished Successfully ===");
    Ok(())
}
