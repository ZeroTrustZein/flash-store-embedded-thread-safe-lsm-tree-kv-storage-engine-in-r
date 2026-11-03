//! # Real-Time Streaming Feature Extraction Pipeline and Columnar Storage Subsystem
//!
//! Provides a feature store engine with:
//! - Online low-latency point-in-time feature serving backed by FlashStore LSM-Tree.
//! - Offline historical analytical queries backed by Parquet columnar format.
//! - Real-time streaming feature extraction with tumbling/sliding/session windows and online accumulators.
//! - Strongly-typed schemas, entities, feature views, and type-safe value system.

pub mod types;

pub use types::{
    AggregationFunction, ColumnChunk, ColumnChunkMetadata, ColumnDescriptor, EntityId,
    ExtractorSpec, FeatureBatch, FeatureDataType, FeatureName, FeatureRecord, FeatureSchema,
    FeatureSchemaBuilder, FeatureStoreKey, FeatureStreamPipeline, FeatureValue,
    FeatureViewBuilder, FeatureViewDefinition, FeatureViewId, HistoricalFeatureRequest,
    HistoricalFeatureResponse, OfflineColumnarStore, OnlineFeatureRequest,
    OnlineFeatureResponse, OnlineFeatureStore, ParquetCompression, ParquetEncoding,
    ParquetFileMetadata, ParquetLogicalType, ParquetPhysicalType, ParquetSchema, PipelineConfig,
    PipelineId, RowGroup, RowGroupMetadata, StreamEvent, StreamingAccumulator, WindowType,
    PARQUET_MAGIC,
};
