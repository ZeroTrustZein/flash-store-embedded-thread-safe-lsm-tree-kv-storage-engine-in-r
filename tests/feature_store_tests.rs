//! Integration and Contract Tests for Feature Store and Columnar Storage Engine Types
//!
//! Validates:
//! - Strongly typed identifiers (`EntityId`, `FeatureViewId`, `FeatureName`, `PipelineId`).
//! - Schema validation, nullability, type invariants, and record enforcement.
//! - Feature value polymorphic conversions, numeric casts, and vector embeddings.
//! - Streaming accumulator Welford variance/mean and parallel merge invariants.
//! - Parquet columnar schema descriptors, encodings, and row group structures.
//! - Storage key prefixes and LSM namespace layout.

use flash_store::prelude::*;

#[test]
fn test_feature_store_strongly_typed_identifiers() {
    let entity = EntityId::new("device_sensor_99");
    assert_eq!(entity.as_str(), "device_sensor_99");
    assert_eq!(&*entity, "device_sensor_99");
    assert_eq!(format!("{}", entity), "device_sensor_99");
    let entity_from_str: EntityId = "device_sensor_99".into();
    assert_eq!(entity, entity_from_str);

    let view = FeatureViewId::new("sensor_readings_hourly");
    assert_eq!(view.as_str(), "sensor_readings_hourly");
    assert_eq!(&*view, "sensor_readings_hourly");
    assert_eq!(format!("{}", view), "sensor_readings_hourly");

    let feat = FeatureName::new("mean_temperature");
    assert_eq!(feat.as_str(), "mean_temperature");
    assert_eq!(&*feat, "mean_temperature");

    let pipe = PipelineId::new("telemetry_stream_ingest");
    assert_eq!(pipe.as_str(), "telemetry_stream_ingest");
}

#[test]
fn test_feature_value_polymorphism_and_casting() {
    let bool_val = FeatureValue::Boolean(true);
    assert_eq!(bool_val.data_type(), Some(FeatureDataType::Boolean));
    assert_eq!(bool_val.as_bool(), Some(true));
    assert_eq!(bool_val.to_f64(), Some(1.0));

    let i32_val = FeatureValue::Int32(-10);
    assert_eq!(i32_val.data_type(), Some(FeatureDataType::Int32));
    assert_eq!(i32_val.as_i64(), Some(-10));
    assert_eq!(i32_val.to_f64(), Some(-10.0));

    let i64_val = FeatureValue::Int64(1_000_000_000);
    assert_eq!(i64_val.as_i64(), Some(1_000_000_000));
    assert_eq!(i64_val.to_f64(), Some(1_000_000_000.0));

    let f32_val = FeatureValue::Float32(2.5);
    assert_eq!(f32_val.to_f64(), Some(2.5));

    let f64_val = FeatureValue::Float64(99.99);
    assert_eq!(f64_val.to_f64(), Some(99.99));

    let str_val = FeatureValue::String("hello-store".into());
    assert_eq!(str_val.as_str(), Some("hello-store"));
    assert_eq!(str_val.as_bytes(), Some(b"hello-store".as_slice()));
    assert_eq!(str_val.to_f64(), None);

    let bytes_val = FeatureValue::Bytes(vec![0xAA, 0xBB, 0xCC]);
    assert_eq!(bytes_val.as_bytes(), Some(&[0xAA, 0xBB, 0xCC][..]));

    let vec_val = FeatureValue::FloatArray(vec![0.1, 0.2, 0.3]);
    assert_eq!(vec_val.as_float_array(), Some(&[0.1, 0.2, 0.3][..]));
}

#[test]
fn test_feature_schema_strictness_and_nullability() {
    let non_null_feat = FeatureSchema::builder("user_id", FeatureDataType::Int64)
        .description("Unique integer user ID")
        .nullable(false)
        .tag("tier", "p0")
        .build();

    assert!(non_null_feat.validate(&FeatureValue::Int64(42)).is_ok());
    assert!(non_null_feat.validate(&FeatureValue::Null).is_err());
    assert!(non_null_feat
        .validate(&FeatureValue::String("42".into()))
        .is_err());

    let null_feat = FeatureSchema::builder("user_alias", FeatureDataType::String)
        .nullable(true)
        .build();

    assert!(null_feat.validate(&FeatureValue::Null).is_ok());
    assert!(null_feat
        .validate(&FeatureValue::String("anon".into()))
        .is_ok());
    assert!(null_feat.validate(&FeatureValue::Int32(100)).is_err());
}

#[test]
fn test_feature_view_record_validation_and_access() {
    let view = FeatureViewDefinition::builder("user_orders_view", "user_id")
        .feature(
            FeatureSchema::builder("order_count", FeatureDataType::Int64)
                .nullable(false)
                .build(),
        )
        .feature(
            FeatureSchema::builder("avg_spend", FeatureDataType::Float64)
                .nullable(false)
                .build(),
        )
        .feature(
            FeatureSchema::builder("favorite_item", FeatureDataType::String)
                .nullable(true)
                .build(),
        )
        .ttl_seconds(86400)
        .build();

    let mut record = FeatureRecord::new("user_orders_view", "u-999", 1700000000)
        .with_feature("order_count", 5i64)
        .with_feature("avg_spend", 49.99f64);

    assert!(view.validate_record(&record).is_ok());

    assert_eq!(record.get("order_count"), Some(&FeatureValue::Int64(5)));
    assert_eq!(record.get("avg_spend"), Some(&FeatureValue::Float64(49.99)));
    assert_eq!(record.get("non_existent"), None);

    // Mismatched view id
    let mut mismatched = record.clone();
    mismatched.view_id = FeatureViewId::new("other_view");
    assert!(view.validate_record(&mismatched).is_err());

    // Invalid extra field
    record = record.with_feature("unregistered_field", 123i64);
    assert!(view.validate_record(&record).is_err());
}

#[test]
fn test_feature_record_and_batch_serialization() {
    let mut batch = FeatureBatch::new(Some(FeatureViewId::new("click_metrics")));
    for i in 1..=5 {
        let rec = FeatureRecord::new("click_metrics", format!("entity_{}", i), 1000 + i as i64)
            .with_feature("clicks", i as i64)
            .with_feature("ctr", (i as f64) * 0.05);
        batch.push(rec);
    }

    assert_eq!(batch.len(), 5);
    assert!(!batch.is_empty());

    let rec_bytes = batch.records[0].to_bytes().unwrap();
    let decoded_rec = FeatureRecord::from_bytes(&rec_bytes).unwrap();
    assert_eq!(batch.records[0], decoded_rec);
}

#[test]
fn test_streaming_event_and_welford_accumulator() {
    let event = StreamEvent::new("ev-001", "payment_event", "user-42", 1700001000)
        .with_field("amount", FeatureValue::Float64(120.50))
        .with_field("currency", FeatureValue::String("USD".into()));

    assert_eq!(event.event_id, "ev-001");
    assert_eq!(event.fields.len(), 2);

    let mut acc = StreamingAccumulator::new();
    let samples = [10.0, 20.0, 30.0, 40.0, 50.0];
    for s in samples {
        acc.update(s);
    }

    assert_eq!(acc.compute(AggregationFunction::Count), Some(5.0));
    assert_eq!(acc.compute(AggregationFunction::Sum), Some(150.0));
    assert_eq!(acc.compute(AggregationFunction::Mean), Some(30.0));
    assert_eq!(acc.compute(AggregationFunction::Min), Some(10.0));
    assert_eq!(acc.compute(AggregationFunction::Max), Some(50.0));
    // Sample variance for [10, 20, 30, 40, 50] is 250
    assert_eq!(acc.compute(AggregationFunction::Variance), Some(250.0));
    assert!((acc.compute(AggregationFunction::StdDev).unwrap() - 15.811388).abs() < 1e-4);
    assert_eq!(acc.compute(AggregationFunction::First), Some(10.0));
    assert_eq!(acc.compute(AggregationFunction::Last), Some(50.0));
}

#[test]
fn test_parquet_schema_and_row_group_metadata() {
    assert_eq!(&PARQUET_MAGIC, b"PAR1");

    let col_id = ColumnDescriptor::required("row_id", ParquetPhysicalType::Int64);
    let col_embedding =
        ColumnDescriptor::optional("embedding", ParquetPhysicalType::FixedLenByteArray(64));
    let schema = ParquetSchema::new("features_parquet", vec![col_id, col_embedding]);

    assert_eq!(schema.num_columns(), 2);
    assert_eq!(
        schema.get_column("row_id").unwrap().physical_type,
        ParquetPhysicalType::Int64
    );

    let chunk = ColumnChunk {
        metadata: ColumnChunkMetadata {
            column_name: "row_id".into(),
            physical_type: ParquetPhysicalType::Int64,
            compression: ParquetCompression::Snappy,
            encodings: vec![ParquetEncoding::Plain],
            num_values: 1,
            total_uncompressed_size: 8,
            total_compressed_size: 8,
            data_page_offset: 4,
            dictionary_page_offset: None,
            null_count: 0,
            min_value: Some(FeatureValue::Int64(10)),
            max_value: Some(FeatureValue::Int64(10)),
        },
        data: vec![10, 0, 0, 0, 0, 0, 0, 0],
        values: Some(vec![FeatureValue::Int64(10)]),
    };

    let rg = RowGroup::new(1, vec![chunk]);
    assert_eq!(rg.metadata.num_rows, 1);
    assert_eq!(rg.metadata.total_byte_size, 8);
    assert_eq!(rg.columns.len(), 1);
}

#[test]
fn test_online_and_historical_request_contracts() {
    let on_req = OnlineFeatureRequest::new(
        "user_profile_view",
        vec![EntityId::new("u1"), EntityId::new("u2")],
    )
    .with_features(vec![FeatureName::new("score"), FeatureName::new("level")]);

    assert_eq!(on_req.view_id.as_str(), "user_profile_view");
    assert_eq!(on_req.entity_keys.len(), 2);
    assert_eq!(on_req.feature_names.len(), 2);

    let hist_req = HistoricalFeatureRequest {
        view_id: FeatureViewId::new("user_profile_view"),
        entity_keys: vec![EntityId::new("u1")],
        feature_names: vec![FeatureName::new("score")],
        start_time_millis: 1000,
        end_time_millis: 5000,
        as_of_timestamps: Some(vec![3000]),
    };
    assert_eq!(hist_req.start_time_millis, 1000);
}

#[test]
fn test_online_store_crud_and_projection() {
    let dir = tempfile::tempdir().unwrap();
    let opts = OptionsBuilder::new().dir(dir.path()).create_if_missing(true).build();
    let db = FlashStore::open(opts).unwrap();
    let online = OnlineStore::new(db);

    let view = FeatureViewDefinition::builder("user_features", "user_id")
        .feature(FeatureSchema::builder("age", FeatureDataType::Int32).build())
        .feature(FeatureSchema::builder("score", FeatureDataType::Float64).build())
        .build();

    online.register_view(view).unwrap();

    let rec1 = FeatureRecord::new("user_features", "u1", 1000)
        .with_feature("age", 25i32)
        .with_feature("score", 98.5f64);
    let rec2 = FeatureRecord::new("user_features", "u2", 1000)
        .with_feature("age", 30i32)
        .with_feature("score", 72.0f64);

    online.put_features(&rec1).unwrap();
    online.put_features(&rec2).unwrap();

    let req = OnlineFeatureRequest::new(
        "user_features",
        vec![EntityId::new("u1"), EntityId::new("u2"), EntityId::new("u3")],
    )
    .with_features(vec![FeatureName::new("score")]);

    let res = online.get_features(&req).unwrap();
    assert_eq!(res.records.len(), 2);
    assert_eq!(res.missing_keys.len(), 1);
    assert_eq!(res.missing_keys[0], EntityId::new("u3"));

    // Check projection retained only 'score'
    let u1_rec = res.records.iter().find(|r| r.entity_id.as_str() == "u1").unwrap();
    assert_eq!(u1_rec.get("score"), Some(&FeatureValue::Float64(98.5)));
    assert_eq!(u1_rec.get("age"), None);

    // Scan view records
    let scanned = online.scan_view_records(&FeatureViewId::new("user_features")).unwrap();
    assert_eq!(scanned.len(), 2);

    // Delete record
    online.delete_features(&FeatureViewId::new("user_features"), &EntityId::new("u1")).unwrap();
    let res2 = online.get_features(&req).unwrap();
    assert_eq!(res2.records.len(), 1);
}

#[test]
fn test_streaming_pipeline_tumbling_and_watermark() {
    let config = PipelineConfig {
        id: PipelineId::new("tumbling-test-pipe"),
        watermark_delay_millis: 1000,
        batch_size: 100,
        flush_interval_millis: 1000,
    };

    let mut pipeline = StreamingPipeline::new("stream_view", config)
        .with_extractor(ExtractorSpec::new(
            "amount_sum",
            "amount",
            AggregationFunction::Sum,
            WindowType::Tumbling { duration_millis: 1000 },
        ))
        .with_extractor(ExtractorSpec::new(
            "amount_count",
            "amount",
            AggregationFunction::Count,
            WindowType::Tumbling { duration_millis: 1000 },
        ));

    // Send events in window [0, 1000)
    let ev1 = StreamEvent::new("ev1", "tx", "u1", 200).with_field("amount", 50.0);
    let ev2 = StreamEvent::new("ev2", "tx", "u1", 800).with_field("amount", 25.0);
    assert!(pipeline.process_event(ev1).unwrap().is_empty());
    assert!(pipeline.process_event(ev2).unwrap().is_empty());

    // Advance event time into [2000, 3000), watermark = 2500 - 1000 = 1500 > window_end 1000
    let ev3 = StreamEvent::new("ev3", "tx", "u1", 2500).with_field("amount", 100.0);
    let emitted = pipeline.process_event(ev3).unwrap();

    assert_eq!(emitted.len(), 1);
    let rec = &emitted[0];
    assert_eq!(rec.entity_id.as_str(), "u1");
    assert_eq!(rec.timestamp_millis, 1000); // window_end
    assert_eq!(rec.get("amount_sum"), Some(&FeatureValue::Float64(75.0)));
    assert_eq!(rec.get("amount_count"), Some(&FeatureValue::Int64(2)));

    // Flush remaining open windows
    let flushed = pipeline.flush().unwrap();
    assert_eq!(flushed.len(), 1);
    assert_eq!(flushed[0].get("amount_sum"), Some(&FeatureValue::Float64(100.0)));
}

#[test]
fn test_columnar_store_roundtrip_and_historical_query() {
    let dir = tempfile::tempdir().unwrap();
    let mut store = ColumnarStore::open(dir.path()).unwrap();
    let view_id = FeatureViewId::new("analytics_view");

    let schema = ParquetSchema::new(
        "analytics_view",
        vec![
            ColumnDescriptor::required("entity_id", ParquetPhysicalType::ByteArray),
            ColumnDescriptor::required("timestamp_millis", ParquetPhysicalType::Int64),
            ColumnDescriptor::optional("revenue", ParquetPhysicalType::Double),
        ],
    );

    store.register_schema(view_id.clone(), schema.clone());

    let records = vec![
        FeatureRecord::new("analytics_view", "store_1", 1000).with_feature("revenue", 150.0f64),
        FeatureRecord::new("analytics_view", "store_2", 2000).with_feature("revenue", 300.0f64),
        FeatureRecord::new("analytics_view", "store_1", 3000).with_feature("revenue", 450.0f64),
    ];

    let rg = ColumnarStore::batch_to_row_group(&view_id, &schema, &records).unwrap();
    store.append_row_group(&view_id, rg).unwrap();

    // Query historical
    let req = HistoricalFeatureRequest {
        view_id: view_id.clone(),
        entity_keys: vec![EntityId::new("store_1")],
        feature_names: vec![FeatureName::new("revenue")],
        start_time_millis: 500,
        end_time_millis: 2500,
        as_of_timestamps: None,
    };

    let resp = store.query_historical(&req).unwrap();
    assert_eq!(resp.total_rows, 1);
    assert_eq!(resp.row_groups.len(), 1);
    let col = resp.row_groups[0].get_column("revenue").unwrap();
    assert_eq!(col.values.as_ref().unwrap(), &[FeatureValue::Float64(150.0)]);
}

#[test]
fn test_unified_feature_store_engine_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let engine = FeatureStoreEngine::open(dir.path()).unwrap();
    let view_id = FeatureViewId::new("customer_360");

    let view = FeatureViewDefinition::builder("customer_360", "cust_id")
        .feature(FeatureSchema::builder("ltv", FeatureDataType::Float64).build())
        .feature(FeatureSchema::builder("orders", FeatureDataType::Int64).build())
        .build();

    engine.register_view(view, None).unwrap();

    let mut batch = FeatureBatch::new(Some(view_id.clone()));
    batch.push(
        FeatureRecord::new("customer_360", "c-100", 5000)
            .with_feature("ltv", 1250.50f64)
            .with_feature("orders", 12i64),
    );
    batch.push(
        FeatureRecord::new("customer_360", "c-200", 5000)
            .with_feature("ltv", 450.0f64)
            .with_feature("orders", 3i64),
    );

    // Ingest with dual-write
    engine.ingest_batch(&batch).unwrap();

    // Online verification
    let on_req = OnlineFeatureRequest::new("customer_360", vec![EntityId::new("c-100")]);
    let on_res = engine.get_online(&on_req).unwrap();
    assert_eq!(on_res.records.len(), 1);
    assert_eq!(on_res.records[0].get("ltv"), Some(&FeatureValue::Float64(1250.50)));

    // Offline historical query verification
    let hist_req = HistoricalFeatureRequest {
        view_id,
        entity_keys: vec![EntityId::new("c-200")],
        feature_names: vec![FeatureName::new("orders")],
        start_time_millis: 1000,
        end_time_millis: 6000,
        as_of_timestamps: None,
    };
    let hist_res = engine.query_historical(&hist_req).unwrap();
    assert_eq!(hist_res.total_rows, 1);
}

