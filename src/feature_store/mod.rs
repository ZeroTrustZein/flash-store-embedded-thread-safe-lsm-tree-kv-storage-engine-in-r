//! # Real-Time Streaming Feature Extraction Pipeline and Columnar Storage Subsystem
//!
//! Provides a feature store engine with:
//! - Online low-latency point-in-time feature serving backed by FlashStore LSM-Tree.
//! - Offline historical analytical queries backed by Parquet columnar format.
//! - Real-time streaming feature extraction with tumbling/sliding/session windows and online accumulators.
//! - Strongly-typed schemas, entities, feature views, and type-safe value system.
//! - Supporting modules: storage adapter, telemetry metrics, event bus, and sync coordinator.

pub mod columnar;
pub mod engine;
pub mod events;
pub mod metrics;
pub mod online;
pub mod pipeline;
pub mod store;
pub mod sync;
pub mod types;

pub use columnar::ColumnarStore;
pub use engine::FeatureStoreEngine;
pub use events::{
    CallbackEventHandler, CollectingEventHandler, FeatureCallbackEventHandler,
    FeatureCollectingEventHandler, FeatureEvent, FeatureEventBroadcaster, FeatureEventHandler,
    FeatureMetricsEventHandler, MetricsEventHandler,
};
pub use metrics::{
    BaselineFeatureDistribution, DriftDetector, DriftReport, DurationTracker,
    FeatureMetricsSnapshot, FeatureMetricsTracker, LatencySummary,
};
pub use online::OnlineStore;
pub use pipeline::StreamingPipeline;
pub use store::{
    FeatureStoreAdapter, FeatureStoreSnapshot, PREFIX_FS_ENTITY, PREFIX_FS_ONLINE,
    PREFIX_FS_SNAPSHOT, PREFIX_FS_VIEW,
};
pub use sync::{ConsistencyReport, FeatureSyncCoordinator, SyncReport};
pub use types::{
    AggregationFunction, ColumnChunk, ColumnChunkMetadata, ColumnDescriptor, EntityId,
    ExtractorSpec, FeatureBatch, FeatureDataType, FeatureName, FeatureRecord, FeatureSchema,
    FeatureSchemaBuilder, FeatureStoreKey, FeatureStreamPipeline, FeatureValue, FeatureViewBuilder,
    FeatureViewDefinition, FeatureViewId, HistoricalFeatureRequest, HistoricalFeatureResponse,
    OfflineColumnarStore, OnlineFeatureRequest, OnlineFeatureResponse, OnlineFeatureStore,
    ParquetCompression, ParquetEncoding, ParquetFileMetadata, ParquetLogicalType,
    ParquetPhysicalType, ParquetSchema, PipelineConfig, PipelineId, RowGroup, RowGroupMetadata,
    StreamEvent, StreamingAccumulator, WindowType, PARQUET_MAGIC,
};
