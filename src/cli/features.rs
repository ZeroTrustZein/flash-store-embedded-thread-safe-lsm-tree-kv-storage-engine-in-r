//! Feature Store CLI Subcommands and Interface
//!
//! Provides CLI subcommands and orchestrator handlers for:
//! - Registering, inspecting, and deleting feature view schemas.
//! - Online point-in-time feature ingestion, batch writes, and low-latency entity serving.
//! - Historical AS-OF point-in-time analytical queries backed by columnar Parquet storage.
//! - Bi-directional synchronization and consistency parity verification.
//! - Real-time streaming event processing across sliding/tumbling windows.
//! - Telemetry metrics, latency distributions, and statistical drift detection.
//! - Feature store point-in-time snapshotting and recovery.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::Subcommand;
use serde::Deserialize;

use crate::cli::formatter;
pub use crate::cli::rag::parse_output_format;
use crate::cli::{open_db, GlobalOpts, OutputFormat};
use crate::error::{FlashStoreError, Result};
use crate::feature_store::{
    AggregationFunction, BaselineFeatureDistribution, EntityId, ExtractorSpec, FeatureBatch,
    FeatureDataType, FeatureName, FeatureRecord, FeatureSchema, FeatureStoreEngine,
    FeatureStreamPipeline, FeatureValue, FeatureViewBuilder, FeatureViewId,
    HistoricalFeatureRequest, OnlineFeatureRequest, PipelineConfig, PipelineId, StreamEvent,
    StreamingAccumulator, WindowType,
};

/// All Feature Store subcommands.
#[derive(Debug, Subcommand)]
pub enum FeaturesCmd {
    /// Register a new feature view schema definition
    RegisterView {
        /// Unique view identifier (e.g., "user_features")
        #[arg(short, long)]
        id: String,

        /// Primary entity key identifier (default: "entity_id")
        #[arg(short, long, default_value = "entity_id")]
        entity_key: String,

        /// Features formatted as `name:type[:nullable]` (repeatable: -f clicks:int64 -f spend:float64)
        #[arg(short, long = "feature")]
        features: Vec<String>,

        /// Optional Time-To-Live in seconds for online caching
        #[arg(long)]
        ttl: Option<u64>,

        /// Optional view description
        #[arg(short, long)]
        description: Option<String>,

        /// Metadata tags in 'key=value' format (repeatable: --tag team=fraud)
        #[arg(long = "tag")]
        tags: Vec<String>,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// List registered feature view schemas or inspect a specific view
    Views {
        /// Optional view identifier to display details
        #[arg(short, long)]
        id: Option<String>,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Ingest a feature record or batch into the feature store
    Put {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Entity identifier
        #[arg(short, long)]
        entity: Option<String>,

        /// Feature values in 'name=value' format (repeatable: -v clicks=42 -v spend=99.5)
        #[arg(short = 'v', long = "val")]
        values: Vec<String>,

        /// Optional timestamp in milliseconds (defaults to current system time)
        #[arg(short, long)]
        timestamp: Option<i64>,

        /// Path to a JSON file containing a feature record or an array of records
        #[arg(long)]
        file: Option<PathBuf>,

        /// Raw JSON string containing an array of feature records or single record
        #[arg(long)]
        batch: Option<String>,

        /// Only write to online LSM store, skipping offline columnar dual-write
        #[arg(long)]
        online_only: bool,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Read point-in-time online features for entity keys
    Get {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Entity identifier (positional)
        #[arg(value_name = "ENTITY")]
        entity: Option<String>,

        /// Entity identifier via flag
        #[arg(short, long = "entity")]
        entity_flag: Option<String>,

        /// Comma-separated list of multiple entity identifiers
        #[arg(long)]
        entities: Option<String>,

        /// Comma-separated list of feature names to project
        #[arg(short, long)]
        features: Option<String>,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Query historical feature snapshots using point-in-time joins from columnar Parquet storage
    Historical {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Comma-separated list of entity identifiers
        #[arg(short, long)]
        entities: String,

        /// Comma-separated list of feature names to retrieve
        #[arg(short, long)]
        features: Option<String>,

        /// Start of observation window (epoch millis, default 0)
        #[arg(long, default_value_t = 0)]
        start: i64,

        /// End of observation window (epoch millis, default max)
        #[arg(long, default_value_t = i64::MAX)]
        end: i64,

        /// Comma-separated list of AS-OF observation timestamps per entity
        #[arg(long)]
        as_of: Option<String>,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Synchronize data between online LSM and offline columnar stores or verify consistency
    Sync {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Operation: "online-to-offline", "offline-to-online", or "verify"
        #[arg(short, long, default_value = "verify")]
        action: String,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Stream events through a windowed aggregation pipeline
    Stream {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Single event in format `entity:feature_name:value[:timestamp]`
        #[arg(short, long)]
        event: Option<String>,

        /// Path to JSON file containing a list of events
        #[arg(long)]
        file: Option<PathBuf>,

        /// Window size in milliseconds (default: 60000)
        #[arg(long, default_value_t = 60_000)]
        window_size: u64,

        /// Slide duration in milliseconds (for sliding windows)
        #[arg(long)]
        slide: Option<u64>,

        /// Allowed late-arrival watermark delay in milliseconds (default: 5000)
        #[arg(long, default_value_t = 5000)]
        watermark_delay: u64,

        /// Extractors in format 'feature_name:source_field:aggregation' (repeatable)
        #[arg(short = 'x', long = "extractor")]
        extractors: Vec<String>,

        /// Force flush all open windows upon completing stream processing
        #[arg(long)]
        flush: bool,

        /// Ingest emitted window records into feature store
        #[arg(long)]
        ingest: bool,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Display telemetry metrics, latency distributions, and operational counters
    Metrics {
        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Evaluate statistical drift detection on feature distributions
    Drift {
        /// Feature name
        #[arg(short, long)]
        feature: String,

        /// Set baseline in format 'mean,std_dev,sample_count'
        #[arg(long)]
        set_baseline: Option<String>,

        /// Evaluate current distribution in format 'mean,std_dev,sample_count'
        #[arg(long)]
        evaluate: Option<String>,

        /// Drift z-score threshold (default: 3.0)
        #[arg(long, default_value_t = 3.0)]
        threshold: f64,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Create, list, or restore feature store snapshots
    Snapshot {
        /// Action: "create", "restore", "list", or "delete"
        #[arg(default_value = "list")]
        action: String,

        /// Snapshot name
        #[arg(short, long)]
        name: Option<String>,

        /// Output format: text, json, tsv
        #[arg(long, default_value = "text")]
        format: String,
    },

    /// Delete feature view or entity features
    Delete {
        /// Target feature view identifier
        #[arg(short, long)]
        view: String,

        /// Optional entity identifier (if omitted, deletes the view schema)
        #[arg(short, long)]
        entity: Option<String>,
    },
}

/// Opens a `FeatureStoreEngine` initialized with the given global database options.
pub fn open_feature_store(opts: &GlobalOpts) -> Result<FeatureStoreEngine> {
    let db = open_db(opts)?;
    let columnar_dir = opts.path.join("parquet");
    let engine = FeatureStoreEngine::with_db(db, columnar_dir)?;

    // Synchronize registered views from persistent adapter into online memory
    if let Ok(views) = engine.adapter().list_views() {
        for v in views {
            let _ = engine.online_store().register_view(v);
        }
    }

    Ok(engine)
}

/// Runs a `FeaturesCmd` subcommand with the given global options.
pub fn run_features_command(cmd: FeaturesCmd, opts: &GlobalOpts) -> Result<()> {
    match cmd {
        FeaturesCmd::RegisterView {
            id,
            entity_key,
            features,
            ttl,
            description,
            tags,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);

            let mut builder = FeatureViewBuilder::new(id.as_str(), &entity_key);
            if let Some(t) = ttl {
                builder = builder.ttl_seconds(t);
            }
            if let Some(d) = description {
                builder = builder.description(d);
            }

            for tag_str in tags {
                if let Some((k, v)) = tag_str.split_once('=') {
                    builder = builder.tag(k.trim(), v.trim());
                }
            }

            let parsed_features = parse_feature_schemas(&features)?;
            for f in parsed_features {
                builder = builder.feature(f);
            }

            let view = builder.build();
            engine.register_view(view.clone(), None)?;

            if !opts.quiet {
                formatter::format_feature_view_detail(&view, fmt);
                if fmt == OutputFormat::Text {
                    println!("\nFeature view '{}' registered successfully.", id);
                }
            }
        }

        FeaturesCmd::Views { id, format } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);

            if let Some(view_id) = id {
                let vid = FeatureViewId::new(&view_id);
                if let Some(view) = engine.adapter().load_view(&vid)? {
                    formatter::format_feature_view_detail(&view, fmt);
                } else if let Some(view) = engine.online_store().get_view(&vid)? {
                    formatter::format_feature_view_detail(&view, fmt);
                } else {
                    return Err(FlashStoreError::FeatureStore(format!(
                        "Feature view '{}' not found",
                        view_id
                    )));
                }
            } else {
                let views = engine.adapter().list_views()?;
                formatter::format_feature_views(&views, fmt);
            }
        }

        FeaturesCmd::Put {
            view,
            entity,
            values,
            timestamp,
            file,
            batch,
            online_only,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let view_id = FeatureViewId::new(&view);
            let now_millis = now_epoch_millis();
            let ts = timestamp.unwrap_or(now_millis);

            let records = if let Some(path) = file {
                let content = fs::read_to_string(&path)?;
                parse_feature_records_json(&content, &view_id, ts)?
            } else if let Some(batch_str) = batch {
                parse_feature_records_json(&batch_str, &view_id, ts)?
            } else if let Some(ent) = entity {
                let fvalues = parse_feature_kv_pairs(&values)?;
                let mut record = FeatureRecord::new(view_id.clone(), EntityId::new(ent), ts);
                for (k, v) in fvalues {
                    record = record.with_feature(k, v);
                }
                vec![record]
            } else {
                return Err(FlashStoreError::FeatureStore(
                    "Must specify --entity, --file, or --batch for feature ingestion".into(),
                ));
            };

            let count = records.len();
            if online_only {
                for rec in &records {
                    engine.put_online(rec)?;
                }
            } else {
                let mut feature_batch = FeatureBatch::new(Some(view_id.clone()));
                for rec in records {
                    feature_batch.push(rec);
                }
                engine.ingest_batch(&feature_batch)?;
            }

            if !opts.quiet {
                match fmt {
                    OutputFormat::Json => {
                        println!(
                            "{}",
                            serde_json::json!({
                                "status": "ok",
                                "view_id": view,
                                "records_ingested": count,
                                "online_only": online_only
                            })
                        );
                    }
                    OutputFormat::Tsv => {
                        println!("status\tview\trecords\tonline_only");
                        println!("ok\t{}\t{}\t{}", view, count, online_only);
                    }
                    OutputFormat::Text => {
                        println!(
                            "Successfully ingested {} feature record(s) into view '{}' (online_only: {}).",
                            count, view, online_only
                        );
                    }
                }
            }
        }

        FeaturesCmd::Get {
            view,
            entity,
            entity_flag,
            entities,
            features,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let view_id = FeatureViewId::new(&view);

            let mut entity_keys = Vec::new();
            if let Some(ent) = entity.or(entity_flag) {
                entity_keys.push(EntityId::new(ent));
            }
            if let Some(ents) = entities {
                for e in ents.split(',') {
                    let trimmed = e.trim();
                    if !trimmed.is_empty() {
                        entity_keys.push(EntityId::new(trimmed));
                    }
                }
            }

            if entity_keys.is_empty() {
                return Err(FlashStoreError::FeatureStore(
                    "Must specify at least one entity ID to get features".into(),
                ));
            }

            let mut req_features = Vec::new();
            if let Some(fnames) = features {
                for f in fnames.split(',') {
                    let trimmed = f.trim();
                    if !trimmed.is_empty() {
                        req_features.push(FeatureName::new(trimmed));
                    }
                }
            }

            let request = if req_features.is_empty() {
                OnlineFeatureRequest::new(view_id, entity_keys)
            } else {
                OnlineFeatureRequest::new(view_id, entity_keys).with_features(req_features)
            };

            let response = engine.get_online(&request)?;
            formatter::format_online_feature_response(&response, fmt);
        }

        FeaturesCmd::Historical {
            view,
            entities,
            features,
            start,
            end,
            as_of,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let view_id = FeatureViewId::new(&view);

            let entity_keys: Vec<EntityId> = entities
                .split(',')
                .map(|e| EntityId::new(e.trim()))
                .filter(|e| !e.as_str().is_empty())
                .collect();

            let feature_names: Vec<FeatureName> = features
                .map(|f| {
                    f.split(',')
                        .map(|s| FeatureName::new(s.trim()))
                        .filter(|s| !s.as_str().is_empty())
                        .collect()
                })
                .unwrap_or_default();

            let as_of_timestamps = as_of.map(|ts_str| {
                ts_str
                    .split(',')
                    .filter_map(|s| s.trim().parse::<i64>().ok())
                    .collect()
            });

            let request = HistoricalFeatureRequest {
                view_id,
                entity_keys,
                feature_names,
                start_time_millis: start,
                end_time_millis: end,
                as_of_timestamps,
            };

            let response = engine.query_historical(&request)?;
            formatter::format_historical_feature_response(&response, fmt);
        }

        FeaturesCmd::Sync {
            view,
            action,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let view_id = FeatureViewId::new(&view);

            match action.to_lowercase().as_str() {
                "online-to-offline" | "materialize" => {
                    let report = engine.sync_online_to_offline(&view_id)?;
                    formatter::format_feature_sync_report(&report, fmt);
                }
                "offline-to-online" | "backfill" => {
                    let report = engine.sync_offline_to_online(&view_id)?;
                    formatter::format_feature_sync_report(&report, fmt);
                }
                "verify" | "check" | "consistency" => {
                    let report = engine.verify_consistency(&view_id)?;
                    formatter::format_feature_consistency_report(&report, fmt);
                }
                other => {
                    return Err(FlashStoreError::FeatureStore(format!(
                        "Unknown sync action '{}'. Use 'online-to-offline', 'offline-to-online', or 'verify'",
                        other
                    )));
                }
            }
        }

        FeaturesCmd::Stream {
            view,
            event,
            file,
            window_size,
            slide,
            watermark_delay,
            extractors,
            flush,
            ingest,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let view_id = FeatureViewId::new(&view);

            let window_type = if let Some(s) = slide {
                WindowType::Sliding {
                    duration_millis: window_size,
                    slide_millis: s,
                }
            } else {
                WindowType::Tumbling {
                    duration_millis: window_size,
                }
            };

            let config = PipelineConfig {
                id: PipelineId::new(format!("{}-stream", view)),
                watermark_delay_millis: watermark_delay,
                batch_size: 1000,
                flush_interval_millis: 1000,
            };

            let mut pipeline = engine.create_pipeline(view_id.clone(), config);
            for ext_spec in extractors {
                let spec = parse_extractor_spec(&ext_spec, window_type)?;
                pipeline.add_extractor(spec);
            }

            let mut events_to_process = Vec::new();
            if let Some(ev_str) = event {
                events_to_process.push(parse_stream_event(&ev_str)?);
            }
            if let Some(path) = file {
                let content = fs::read_to_string(&path)?;
                let file_events: Vec<StreamEvent> = serde_json::from_str(&content)
                    .map_err(|e| FlashStoreError::FeatureStore(e.to_string()))?;
                events_to_process.extend(file_events);
            }

            let mut emitted_records = Vec::new();
            for ev in events_to_process {
                let emitted = pipeline.process_event(ev)?;
                emitted_records.extend(emitted);
            }

            if flush {
                let flushed = pipeline.flush()?;
                emitted_records.extend(flushed);
            }

            if ingest && !emitted_records.is_empty() {
                // Coerce aggregated numeric values to the declared view schema
                if let Some(view) = engine.online_store().get_view(&view_id)? {
                    for rec in emitted_records.iter_mut() {
                        coerce_record_to_schema(rec, &view);
                    }
                }
                let mut batch = FeatureBatch::new(Some(view_id));
                for r in emitted_records.clone() {
                    batch.push(r);
                }
                engine.ingest_batch(&batch)?;
            }

            formatter::format_feature_records(&emitted_records, fmt);
        }

        FeaturesCmd::Metrics { format } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let snapshot = engine.metrics();
            formatter::format_feature_metrics(&snapshot, fmt);
        }

        FeaturesCmd::Drift {
            feature,
            set_baseline,
            evaluate,
            threshold: _,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);
            let fname = FeatureName::new(&feature);
            let detector = engine.drift_detector();

            if let Some(ref base_str) = set_baseline {
                let (mean, std_dev, count) = parse_distribution_triplet(base_str)?;
                let dist = BaselineFeatureDistribution::new(
                    mean,
                    std_dev,
                    mean - 3.0 * std_dev,
                    mean + 3.0 * std_dev,
                    count,
                );
                detector.set_baseline(fname.clone(), dist);
                if !opts.quiet {
                    println!(
                        "Baseline set for '{}': mean={}, std_dev={}, count={}",
                        feature, mean, std_dev, count
                    );
                }
            }

            if let Some(eval_str) = evaluate {
                let (mean, std_dev, count) = parse_distribution_triplet(&eval_str)?;
                let mut acc = StreamingAccumulator::new();
                acc.count = count;
                acc.mean = mean;
                acc.m2 = std_dev * std_dev * (count as f64);
                let mut current_map = HashMap::new();
                current_map.insert(fname, acc);

                let report = detector.evaluate_accumulators(&current_map);
                formatter::format_drift_report(&report, fmt);
            } else if set_baseline.is_none() {
                let report = detector.evaluate_accumulators(&HashMap::new());
                formatter::format_drift_report(&report, fmt);
            }
        }

        FeaturesCmd::Snapshot {
            action,
            name,
            format,
        } => {
            let engine = open_feature_store(opts)?;
            let fmt = parse_output_format(&format, opts.json);

            match action.to_lowercase().as_str() {
                "create" => {
                    let snap_name =
                        name.unwrap_or_else(|| format!("snapshot_{}", now_epoch_millis()));
                    let snapshot = engine.create_snapshot(&snap_name)?;
                    formatter::format_feature_snapshot_summary(&snapshot, fmt);
                }
                "restore" => {
                    let snap_name = name.ok_or_else(|| {
                        FlashStoreError::FeatureStore("Snapshot name required for restore".into())
                    })?;
                    let snapshot =
                        engine.adapter().load_snapshot(&snap_name)?.ok_or_else(|| {
                            FlashStoreError::FeatureStore(format!(
                                "Snapshot '{}' not found",
                                snap_name
                            ))
                        })?;
                    engine.restore_snapshot(&snapshot)?;
                    if !opts.quiet {
                        println!("Snapshot '{}' restored successfully.", snap_name);
                    }
                }
                "list" => {
                    let snapshots = engine.adapter().list_snapshots()?;
                    match fmt {
                        OutputFormat::Json => {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&snapshots)
                                    .unwrap_or_else(|_| "[]".into())
                            );
                        }
                        OutputFormat::Tsv => {
                            println!("name\ttimestamp\tviews\trecords");
                            for s in &snapshots {
                                println!(
                                    "{}\t{}\t{}\t{}",
                                    s.name,
                                    s.timestamp_millis,
                                    s.views.len(),
                                    s.records.len()
                                );
                            }
                        }
                        OutputFormat::Text => {
                            println!("=== Feature Store Snapshots ({}) ===", snapshots.len());
                            if snapshots.is_empty() {
                                println!("(no snapshots found)");
                            } else {
                                for (i, s) in snapshots.iter().enumerate() {
                                    println!(
                                        "{}) [{}] timestamp: {}, views: {}, records: {}",
                                        i + 1,
                                        s.name,
                                        s.timestamp_millis,
                                        s.views.len(),
                                        s.records.len()
                                    );
                                }
                            }
                        }
                    }
                }
                "delete" => {
                    let snap_name = name.ok_or_else(|| {
                        FlashStoreError::FeatureStore("Snapshot name required for deletion".into())
                    })?;
                    engine.adapter().delete_snapshot(&snap_name)?;
                    if !opts.quiet {
                        println!("Snapshot '{}' deleted.", snap_name);
                    }
                }
                other => {
                    return Err(FlashStoreError::FeatureStore(format!(
                        "Unknown snapshot action '{}'. Use 'create', 'restore', 'list', or 'delete'",
                        other
                    )));
                }
            }
        }

        FeaturesCmd::Delete { view, entity } => {
            let engine = open_feature_store(opts)?;
            let view_id = FeatureViewId::new(&view);

            if let Some(ent) = entity {
                let entity_id = EntityId::new(ent);
                engine
                    .online_store()
                    .delete_features(&view_id, &entity_id)?;
                if !opts.quiet {
                    println!(
                        "Deleted features for entity '{}' in view '{}'.",
                        entity_id, view_id
                    );
                }
            } else {
                engine.adapter().delete_view(&view_id)?;
                if !opts.quiet {
                    println!("Deleted feature view '{}'.", view_id);
                }
            }
        }
    }

    Ok(())
}

// ============================================================================
// Parsing Helpers
// ============================================================================

/// Current epoch time in milliseconds.
pub fn now_epoch_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

/// Parses a list of feature schema specifications in format `name:type[:nullable]`.
/// Allows comma-separated specs within items or across multiple items.
pub fn parse_feature_schemas(specs: &[String]) -> Result<Vec<FeatureSchema>> {
    let mut schemas = Vec::new();
    for spec in specs {
        for s in spec.split(',') {
            let item = s.trim();
            if item.is_empty() {
                continue;
            }
            let parts: Vec<&str> = item.split(':').map(|p| p.trim()).collect();
            if parts.is_empty() || parts[0].is_empty() {
                continue;
            }

            let name = parts[0];
            let dtype_str = parts.get(1).copied().unwrap_or("string");
            let dtype = parse_feature_data_type(dtype_str)?;

            let mut schema = FeatureSchema::builder(name, dtype);
            if let Some(nullable_str) = parts.get(2) {
                if nullable_str.eq_ignore_ascii_case("nullable")
                    || nullable_str.eq_ignore_ascii_case("true")
                {
                    schema = schema.nullable(true);
                } else if nullable_str.eq_ignore_ascii_case("false")
                    || nullable_str.eq_ignore_ascii_case("required")
                {
                    schema = schema.nullable(false);
                }
            }
            schemas.push(schema.build());
        }
    }
    Ok(schemas)
}

/// Coerces values in a `FeatureRecord` to match declared types in a `FeatureViewDefinition`.
pub fn coerce_record_to_schema(
    rec: &mut FeatureRecord,
    view: &crate::feature_store::FeatureViewDefinition,
) {
    for f in &view.features {
        if let Some(val) = rec.values.get_mut(&f.name) {
            match (f.data_type, &*val) {
                (FeatureDataType::Int64, FeatureValue::Float64(fval)) => {
                    *val = FeatureValue::Int64(*fval as i64);
                }
                (FeatureDataType::Int32, FeatureValue::Float64(fval)) => {
                    *val = FeatureValue::Int32(*fval as i32);
                }
                (FeatureDataType::Float32, FeatureValue::Float64(fval)) => {
                    *val = FeatureValue::Float32(*fval as f32);
                }
                (FeatureDataType::Boolean, FeatureValue::Float64(fval)) => {
                    *val = FeatureValue::Boolean(*fval != 0.0);
                }
                _ => {}
            }
        }
    }
}

/// Parses a string representation into a `FeatureDataType`.
pub fn parse_feature_data_type(s: &str) -> Result<FeatureDataType> {
    match s.to_lowercase().as_str() {
        "bool" | "boolean" => Ok(FeatureDataType::Boolean),
        "int32" | "i32" => Ok(FeatureDataType::Int32),
        "int" | "int64" | "i64" | "integer" => Ok(FeatureDataType::Int64),
        "float32" | "f32" => Ok(FeatureDataType::Float32),
        "float" | "float64" | "f64" | "double" => Ok(FeatureDataType::Float64),
        "string" | "str" | "text" => Ok(FeatureDataType::String),
        "bytes" | "binary" => Ok(FeatureDataType::Bytes),
        "timestamp" | "ts" => Ok(FeatureDataType::Timestamp),
        "float_array" | "floats" => Ok(FeatureDataType::FloatArray),
        "int_array" | "ints" => Ok(FeatureDataType::Int64Array),
        "string_array" | "strings" => Ok(FeatureDataType::StringArray),
        other => Err(FlashStoreError::FeatureStore(format!(
            "Unsupported feature data type '{}'. Supported: bool, int32, int64, float32, float64, string, bytes, timestamp, float_array, int_array, string_array",
            other
        ))),
    }
}

/// Parses a key=value string representation into a typed `FeatureValue`.
pub fn parse_feature_value(val_str: &str, dtype: Option<FeatureDataType>) -> FeatureValue {
    if val_str.eq_ignore_ascii_case("null") {
        return FeatureValue::Null;
    }

    if let Some(dt) = dtype {
        match dt {
            FeatureDataType::Boolean => {
                let b = val_str.eq_ignore_ascii_case("true") || val_str == "1";
                FeatureValue::Boolean(b)
            }
            FeatureDataType::Int32 => {
                let v = val_str.parse::<i32>().unwrap_or(0);
                FeatureValue::Int32(v)
            }
            FeatureDataType::Int64 => {
                let v = val_str.parse::<i64>().unwrap_or(0);
                FeatureValue::Int64(v)
            }
            FeatureDataType::Float32 => {
                let v = val_str.parse::<f32>().unwrap_or(0.0);
                FeatureValue::Float32(v)
            }
            FeatureDataType::Float64 => {
                let v = val_str.parse::<f64>().unwrap_or(0.0);
                FeatureValue::Float64(v)
            }
            FeatureDataType::String => FeatureValue::String(val_str.to_string()),
            FeatureDataType::Bytes => FeatureValue::Bytes(val_str.as_bytes().to_vec()),
            FeatureDataType::Timestamp => {
                let v = val_str.parse::<i64>().unwrap_or(0);
                FeatureValue::Timestamp(v)
            }
            FeatureDataType::FloatArray => {
                let arr: Vec<f32> = val_str
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f32>().ok())
                    .collect();
                FeatureValue::FloatArray(arr)
            }
            FeatureDataType::Int64Array => {
                let arr: Vec<i64> = val_str
                    .split(',')
                    .filter_map(|s| s.trim().parse::<i64>().ok())
                    .collect();
                FeatureValue::Int64Array(arr)
            }
            FeatureDataType::StringArray => {
                let arr: Vec<String> = val_str.split(',').map(|s| s.trim().to_string()).collect();
                FeatureValue::StringArray(arr)
            }
        }
    } else {
        // Auto-infer primitive value
        if val_str.eq_ignore_ascii_case("true") {
            FeatureValue::Boolean(true)
        } else if val_str.eq_ignore_ascii_case("false") {
            FeatureValue::Boolean(false)
        } else if let Ok(i) = val_str.parse::<i64>() {
            FeatureValue::Int64(i)
        } else if let Ok(f) = val_str.parse::<f64>() {
            FeatureValue::Float64(f)
        } else {
            FeatureValue::String(val_str.to_string())
        }
    }
}

/// Parses key=value pairs into a map of `FeatureName` to `FeatureValue`.
pub fn parse_feature_kv_pairs(pairs: &[String]) -> Result<HashMap<FeatureName, FeatureValue>> {
    let mut map = HashMap::with_capacity(pairs.len());
    for p in pairs {
        if let Some((k, v)) = p.split_once('=') {
            let key = FeatureName::new(k.trim());
            let val = parse_feature_value(v.trim(), None);
            map.insert(key, val);
        } else {
            return Err(FlashStoreError::FeatureStore(format!(
                "Invalid feature pair '{}'. Expected format 'name=value'",
                p
            )));
        }
    }
    Ok(map)
}

/// Intermediate structure for parsing JSON feature records.
#[derive(Debug, Deserialize)]
struct JsonFeatureRecord {
    pub entity_id: String,
    pub timestamp: Option<i64>,
    pub values: HashMap<String, serde_json::Value>,
}

/// Parses a JSON string containing either a single record or array of records.
pub fn parse_feature_records_json(
    content: &str,
    view_id: &FeatureViewId,
    default_ts: i64,
) -> Result<Vec<FeatureRecord>> {
    let mut records = Vec::new();

    if let Ok(arr) = serde_json::from_str::<Vec<JsonFeatureRecord>>(content) {
        for j in arr {
            let ts = j.timestamp.unwrap_or(default_ts);
            let mut rec = FeatureRecord::new(view_id.clone(), EntityId::new(j.entity_id), ts);
            for (k, v) in j.values {
                let fval = json_value_to_feature_value(v);
                rec = rec.with_feature(FeatureName::new(k), fval);
            }
            records.push(rec);
        }
    } else if let Ok(single) = serde_json::from_str::<JsonFeatureRecord>(content) {
        let ts = single.timestamp.unwrap_or(default_ts);
        let mut rec = FeatureRecord::new(view_id.clone(), EntityId::new(single.entity_id), ts);
        for (k, v) in single.values {
            let fval = json_value_to_feature_value(v);
            rec = rec.with_feature(FeatureName::new(k), fval);
        }
        records.push(rec);
    } else {
        return Err(FlashStoreError::FeatureStore(
            "Failed to parse JSON feature record(s). Expected object or array with 'entity_id' and 'values' keys."
                .into(),
        ));
    }

    Ok(records)
}

/// Converts a `serde_json::Value` to `FeatureValue`.
fn json_value_to_feature_value(v: serde_json::Value) -> FeatureValue {
    match v {
        serde_json::Value::Null => FeatureValue::Null,
        serde_json::Value::Bool(b) => FeatureValue::Boolean(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                FeatureValue::Int64(i)
            } else if let Some(f) = n.as_f64() {
                FeatureValue::Float64(f)
            } else {
                FeatureValue::Null
            }
        }
        serde_json::Value::String(s) => FeatureValue::String(s),
        serde_json::Value::Array(arr) => {
            // Check if all floats
            let mut floats = Vec::new();
            let mut is_floats = true;
            for item in &arr {
                if let Some(f) = item.as_f64() {
                    floats.push(f as f32);
                } else {
                    is_floats = false;
                    break;
                }
            }
            if is_floats && !floats.is_empty() {
                return FeatureValue::FloatArray(floats);
            }

            // String array fallback
            let strings: Vec<String> = arr.iter().map(|item| item.to_string()).collect();
            FeatureValue::StringArray(strings)
        }
        other => FeatureValue::String(other.to_string()),
    }
}

/// Parses an extractor specification formatted as `feature_name:source_field:aggregation`.
pub fn parse_extractor_spec(spec: &str, window: WindowType) -> Result<ExtractorSpec> {
    let parts: Vec<&str> = spec.split(':').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return Err(FlashStoreError::FeatureStore(format!(
            "Invalid extractor spec '{}'. Expected 'feature_name:source_field:aggregation'",
            spec
        )));
    }

    let feature_name = FeatureName::new(parts[0]);
    let source_field = parts[1].to_string();
    let agg = match parts[2].to_lowercase().as_str() {
        "count" => AggregationFunction::Count,
        "sum" => AggregationFunction::Sum,
        "mean" | "avg" => AggregationFunction::Mean,
        "min" => AggregationFunction::Min,
        "max" => AggregationFunction::Max,
        "variance" | "var" => AggregationFunction::Variance,
        "stddev" | "std_dev" => AggregationFunction::StdDev,
        "last" | "latest" => AggregationFunction::Last,
        other => {
            return Err(FlashStoreError::FeatureStore(format!(
                "Unknown aggregation '{}'. Supported: count, sum, mean, min, max, variance, stddev, last",
                other
            )));
        }
    };

    Ok(ExtractorSpec::new(feature_name, source_field, agg, window))
}

/// Parses a stream event in format `entity:feature_name:value[:timestamp]`.
pub fn parse_stream_event(ev_str: &str) -> Result<StreamEvent> {
    let parts: Vec<&str> = ev_str.split(':').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return Err(FlashStoreError::FeatureStore(format!(
            "Invalid stream event '{}'. Expected 'entity:feature_name:value[:timestamp]'",
            ev_str
        )));
    }

    let entity = EntityId::new(parts[0]);
    let fname = parts[1].to_string();
    let fval_num = parts[2].parse::<f64>().map_err(|_| {
        FlashStoreError::FeatureStore(format!("Event value must be numeric, got '{}'", parts[2]))
    })?;

    let ts = if let Some(t_str) = parts.get(3) {
        t_str
            .parse::<i64>()
            .map_err(|_| FlashStoreError::FeatureStore(format!("Invalid timestamp '{}'", t_str)))?
    } else {
        now_epoch_millis()
    };

    let event_id = format!("ev_{}_{}", entity.as_str(), ts);
    let mut ev = StreamEvent::new(event_id, "feature_event", entity, ts);
    ev = ev.with_field(fname, FeatureValue::Float64(fval_num));

    Ok(ev)
}

/// Parses a distribution triplet `mean,std_dev,sample_count`.
pub fn parse_distribution_triplet(s: &str) -> Result<(f64, f64, u64)> {
    let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
    if parts.len() < 3 {
        return Err(FlashStoreError::FeatureStore(format!(
            "Invalid distribution triplet '{}'. Expected 'mean,std_dev,sample_count'",
            s
        )));
    }

    let mean = parts[0]
        .parse::<f64>()
        .map_err(|_| FlashStoreError::FeatureStore(format!("Invalid mean '{}'", parts[0])))?;
    let std_dev = parts[1]
        .parse::<f64>()
        .map_err(|_| FlashStoreError::FeatureStore(format!("Invalid std_dev '{}'", parts[1])))?;
    let count = parts[2]
        .parse::<u64>()
        .map_err(|_| FlashStoreError::FeatureStore(format!("Invalid count '{}'", parts[2])))?;

    Ok((mean, std_dev, count))
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn test_parse_feature_schemas_and_types() {
        let specs = vec![
            "clicks:int64".into(),
            "spend:float64:nullable".into(),
            "active:bool".into(),
            "embedding:float_array".into(),
        ];
        let schemas = parse_feature_schemas(&specs).unwrap();
        assert_eq!(schemas.len(), 4);
        assert_eq!(schemas[0].name.as_str(), "clicks");
        assert_eq!(schemas[0].data_type, FeatureDataType::Int64);
        assert!(schemas[0].is_nullable);

        assert_eq!(schemas[1].name.as_str(), "spend");
        assert_eq!(schemas[1].data_type, FeatureDataType::Float64);
        assert!(schemas[1].is_nullable);

        assert_eq!(schemas[2].name.as_str(), "active");
        assert_eq!(schemas[2].data_type, FeatureDataType::Boolean);

        assert_eq!(schemas[3].name.as_str(), "embedding");
        assert_eq!(schemas[3].data_type, FeatureDataType::FloatArray);
    }

    #[test]
    fn test_parse_feature_kv_pairs_and_infer() {
        let pairs = vec![
            "score=98.5".into(),
            "count=42".into(),
            "verified=true".into(),
            "name=alice".into(),
        ];
        let map = parse_feature_kv_pairs(&pairs).unwrap();
        assert_eq!(map.len(), 4);
        assert_eq!(
            map.get(&FeatureName::new("score")),
            Some(&FeatureValue::Float64(98.5))
        );
        assert_eq!(
            map.get(&FeatureName::new("count")),
            Some(&FeatureValue::Int64(42))
        );
        assert_eq!(
            map.get(&FeatureName::new("verified")),
            Some(&FeatureValue::Boolean(true))
        );
        assert_eq!(
            map.get(&FeatureName::new("name")),
            Some(&FeatureValue::String("alice".into()))
        );
    }

    #[test]
    fn test_parse_extractor_spec_and_event() {
        let window = WindowType::Tumbling {
            duration_millis: 60_000,
        };
        let spec = parse_extractor_spec("total_spend:amount:sum", window).unwrap();
        assert_eq!(spec.feature_name.as_str(), "total_spend");
        assert_eq!(spec.source_field, "amount");
        assert_eq!(spec.aggregation, AggregationFunction::Sum);

        let ev = parse_stream_event("user_1:amount:25.5:1000").unwrap();
        assert_eq!(ev.entity_id.as_str(), "user_1");
        assert_eq!(ev.timestamp_millis, 1000);
        assert_eq!(ev.fields.get("amount"), Some(&FeatureValue::Float64(25.5)));
    }

    #[test]
    fn test_parse_distribution_triplet() {
        let (mean, std, count) = parse_distribution_triplet("10.5, 2.0, 100").unwrap();
        assert_eq!(mean, 10.5);
        assert_eq!(std, 2.0);
        assert_eq!(count, 100);
    }
}
