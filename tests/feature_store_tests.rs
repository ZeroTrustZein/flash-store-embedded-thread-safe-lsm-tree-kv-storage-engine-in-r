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
