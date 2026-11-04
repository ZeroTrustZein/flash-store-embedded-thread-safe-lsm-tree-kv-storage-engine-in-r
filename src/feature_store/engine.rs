//! Unified Feature Store Engine Orchestrator
//!
//! Provides the primary user-facing engine coordinating:
//! - Low-latency point-in-time online feature serving backed by FlashStore.
//! - Analytical offline historical feature retrieval backed by Parquet columnar storage.
//! - Dual-write synchronization between streaming ingestion, online KV, and offline Parquet.
//! - End-to-end schema validation, metadata persistence, and entity registry.
//! - Telemetry metrics, event broadcasting, drift detection, and storage snapshots.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::config::OptionsBuilder;
use crate::engine::FlashStore;
use crate::error::{FlashStoreError, Result};
use crate::feature_store::columnar::ColumnarStore;
use crate::feature_store::events::{
    FeatureEvent, FeatureEventBroadcaster, FeatureEventHandler, MetricsEventHandler,
};
use crate::feature_store::metrics::{DriftDetector, FeatureMetricsSnapshot, FeatureMetricsTracker};
use crate::feature_store::online::OnlineStore;
use crate::feature_store::pipeline::StreamingPipeline;
use crate::feature_store::store::{FeatureStoreAdapter, FeatureStoreSnapshot};
use crate::feature_store::sync::{ConsistencyReport, FeatureSyncCoordinator, SyncReport};
use crate::feature_store::types::{
    ColumnDescriptor, FeatureBatch, FeatureDataType, FeatureRecord, FeatureViewDefinition,
    FeatureViewId, HistoricalFeatureRequest, HistoricalFeatureResponse, OfflineColumnarStore,
    OnlineFeatureRequest, OnlineFeatureResponse, OnlineFeatureStore, ParquetPhysicalType,
    ParquetSchema, PipelineConfig,
};

/// Primary Feature Store Engine coordinating online serving and offline analytical columnar subsystems.
#[derive(Clone)]
pub struct FeatureStoreEngine {
    online: OnlineStore,
    columnar: Arc<parking_lot::RwLock<ColumnarStore>>,
    base_dir: PathBuf,
    adapter: Arc<FeatureStoreAdapter>,
    metrics: Arc<FeatureMetricsTracker>,
    events: Arc<FeatureEventBroadcaster>,
    sync: FeatureSyncCoordinator,
    drift: Arc<DriftDetector>,
}

impl FeatureStoreEngine {
    /// Opens or initializes a `FeatureStoreEngine` rooted at `base_dir`.
    pub fn open(base_dir: impl AsRef<Path>) -> Result<Self> {
        let base_path = base_dir.as_ref().to_path_buf();
        if !base_path.exists() {
            std::fs::create_dir_all(&base_path)?;
        }

        let lsm_dir = base_path.join("online_lsm");
        let columnar_dir = base_path.join("offline_parquet");

        let lsm_opts = OptionsBuilder::new()
            .dir(&lsm_dir)
            .create_if_missing(true)
            .build();
        let db = FlashStore::open(lsm_opts)?;
        let db_arc = Arc::new(db.clone());

        let adapter = Arc::new(FeatureStoreAdapter::new(db_arc));
        let online = OnlineStore::new(db);
        let columnar = Arc::new(parking_lot::RwLock::new(ColumnarStore::open(
            &columnar_dir,
        )?));

        let metrics = Arc::new(FeatureMetricsTracker::new());
        let events = Arc::new(FeatureEventBroadcaster::new());
        events.add_handler(Arc::new(MetricsEventHandler::new(metrics.clone())));

        let sync = FeatureSyncCoordinator::new(
            online.clone(),
            columnar.clone(),
            metrics.clone(),
            events.clone(),
        );
        let drift = Arc::new(DriftDetector::new(3.0));

        Ok(Self {
            online,
            columnar,
            base_dir: base_path,
            adapter,
            metrics,
            events,
            sync,
            drift,
        })
    }

    /// Creates an engine with an existing FlashStore instance and custom columnar directory.
    pub fn with_db(db: FlashStore, columnar_dir: impl AsRef<Path>) -> Result<Self> {
        let db_arc = Arc::new(db.clone());
        let adapter = Arc::new(FeatureStoreAdapter::new(db_arc));
        let online = OnlineStore::new(db);
        let columnar = Arc::new(parking_lot::RwLock::new(ColumnarStore::open(columnar_dir)?));

        let metrics = Arc::new(FeatureMetricsTracker::new());
        let events = Arc::new(FeatureEventBroadcaster::new());
        events.add_handler(Arc::new(MetricsEventHandler::new(metrics.clone())));

        let sync = FeatureSyncCoordinator::new(
            online.clone(),
            columnar.clone(),
            metrics.clone(),
            events.clone(),
        );
        let drift = Arc::new(DriftDetector::new(3.0));

        Ok(Self {
            online,
            columnar,
            base_dir: PathBuf::new(),
            adapter,
            metrics,
            events,
            sync,
            drift,
        })
    }

    /// Registers a feature view schema into online storage and sets up its offline columnar table.
    pub fn register_view(
        &self,
        view: FeatureViewDefinition,
        parquet_schema: Option<ParquetSchema>,
    ) -> Result<()> {
        let view_id = view.id.clone();
        let feature_count = view.features.len();
        self.online.register_view(view.clone())?;
        self.adapter.save_view(&view)?;

        if let Some(schema) = parquet_schema {
            let mut col_lock = self.columnar.write();
            col_lock.register_schema(view_id.clone(), schema);
        }

        self.events.broadcast(&FeatureEvent::ViewRegistered {
            view_id,
            feature_count,
            timestamp: FeatureEvent::now_ms(),
        });

        Ok(())
    }

    /// Writes a single feature record to the online store.
    pub fn put_online(&self, record: &FeatureRecord) -> Result<()> {
        let start = Instant::now();
        self.online.put_features(record)?;
        let duration = start.elapsed();
        self.metrics.record_write_duration(duration);

        self.events.broadcast(&FeatureEvent::RecordIngested {
            view_id: record.view_id.clone(),
            entity_id: record.entity_id.clone(),
            timestamp: FeatureEvent::now_ms(),
        });

        Ok(())
    }

    /// Reads point-in-time features for entity keys from the online store.
    pub fn get_online(&self, request: &OnlineFeatureRequest) -> Result<OnlineFeatureResponse> {
        let start = Instant::now();
        let response = self.online.get_features(request)?;
        let duration_ms = start.elapsed().as_millis() as u64;

        self.events.broadcast(&FeatureEvent::OnlineRead {
            view_id: request.view_id.clone(),
            entity_count: request.entity_keys.len(),
            duration_ms,
            timestamp: FeatureEvent::now_ms(),
        });

        Ok(response)
    }

    /// Ingests a batch of feature records with dual-write into online KV and offline Parquet.
    pub fn ingest_batch(&self, batch: &FeatureBatch) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }

        let start = Instant::now();
        let view_id = batch
            .view_id
            .as_ref()
            .or_else(|| batch.records.first().map(|r| &r.view_id))
            .ok_or_else(|| FlashStoreError::FeatureStore("Missing view ID for batch".into()))?;

        // 1. Write each record to online store
        for rec in &batch.records {
            self.online.put_features(rec)?;
        }

        // 2. Convert batch to columnar row group and append to offline store
        let mut col_lock = self.columnar.write();
        let schema = col_lock.get_schema(view_id).cloned().unwrap_or_else(|| {
            // Auto-generate parquet schema from record definitions if not registered
            let mut descriptors = vec![
                ColumnDescriptor::required("entity_id", ParquetPhysicalType::ByteArray),
                ColumnDescriptor::required("timestamp_millis", ParquetPhysicalType::Int64),
            ];
            if let Some(first) = batch.records.first() {
                for (fname, fval) in &first.values {
                    let ptype = match fval.data_type() {
                        Some(FeatureDataType::Boolean) => ParquetPhysicalType::Boolean,
                        Some(FeatureDataType::Int32) => ParquetPhysicalType::Int32,
                        Some(FeatureDataType::Int64) => ParquetPhysicalType::Int64,
                        Some(FeatureDataType::Float32) => ParquetPhysicalType::Float,
                        Some(FeatureDataType::Float64) => ParquetPhysicalType::Double,
                        _ => ParquetPhysicalType::ByteArray,
                    };
                    descriptors.push(ColumnDescriptor::optional(fname.as_str(), ptype));
                }
            }
            ParquetSchema::new(view_id.as_str(), descriptors)
        });

        let row_group = ColumnarStore::batch_to_row_group(view_id, &schema, &batch.records)?;
        col_lock.append_row_group(view_id, row_group)?;
        drop(col_lock);

        let duration_ms = start.elapsed().as_millis() as u64;
        self.events.broadcast(&FeatureEvent::BatchIngested {
            view_id: view_id.clone(),
            record_count: batch.records.len(),
            duration_ms,
            timestamp: FeatureEvent::now_ms(),
        });

        Ok(())
    }

    /// Queries historical feature snapshots using point-in-time time-travel semantics.
    pub fn query_historical(
        &self,
        request: &HistoricalFeatureRequest,
    ) -> Result<HistoricalFeatureResponse> {
        let col_lock = self.columnar.read();
        col_lock.query_historical(request)
    }

    /// Creates a streaming pipeline bound to this feature store instance.
    pub fn create_pipeline(
        &self,
        view_id: impl Into<FeatureViewId>,
        config: PipelineConfig,
    ) -> StreamingPipeline {
        StreamingPipeline::new(view_id, config)
    }

    /// Returns a direct handle to the online store.
    pub fn online_store(&self) -> &OnlineStore {
        &self.online
    }

    /// Base filesystem path for engine data files.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// Returns a snapshot summary of current metrics.
    pub fn metrics(&self) -> FeatureMetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Returns a reference to the metrics tracker.
    pub fn metrics_tracker(&self) -> &Arc<FeatureMetricsTracker> {
        &self.metrics
    }

    /// Returns a reference to the event broadcaster.
    pub fn events(&self) -> &Arc<FeatureEventBroadcaster> {
        &self.events
    }

    /// Subscribes a new event handler.
    pub fn add_event_handler(&self, handler: Arc<dyn FeatureEventHandler>) {
        self.events.add_handler(handler);
    }

    /// Returns a reference to the synchronization coordinator.
    pub fn sync_coordinator(&self) -> &FeatureSyncCoordinator {
        &self.sync
    }

    /// Returns a reference to the storage adapter.
    pub fn adapter(&self) -> &Arc<FeatureStoreAdapter> {
        &self.adapter
    }

    /// Returns a reference to the statistical drift detector.
    pub fn drift_detector(&self) -> &Arc<DriftDetector> {
        &self.drift
    }

    /// Synchronizes historical records from offline columnar store into online KV store.
    pub fn sync_offline_to_online(&self, view_id: &FeatureViewId) -> Result<SyncReport> {
        self.sync.sync_offline_to_online(view_id, None, None)
    }

    /// Materializes online store records into offline Parquet storage.
    pub fn sync_online_to_offline(&self, view_id: &FeatureViewId) -> Result<SyncReport> {
        self.sync.sync_online_to_offline(view_id)
    }

    /// Verifies entity consistency between online and offline stores.
    pub fn verify_consistency(&self, view_id: &FeatureViewId) -> Result<ConsistencyReport> {
        self.sync.verify_consistency(view_id)
    }

    /// Captures a point-in-time snapshot of the online store state and schema catalog.
    pub fn create_snapshot(&self, name: &str) -> Result<FeatureStoreSnapshot> {
        let snapshot = self.adapter.create_snapshot(name)?;
        self.events.broadcast(&FeatureEvent::SnapshotCreated {
            snapshot_name: name.to_string(),
            record_count: snapshot.records.len(),
            timestamp: FeatureEvent::now_ms(),
        });
        Ok(snapshot)
    }

    /// Restores online store state and view definitions from a snapshot.
    pub fn restore_snapshot(&self, snapshot: &FeatureStoreSnapshot) -> Result<()> {
        self.adapter.restore_snapshot(snapshot)?;
        for v in &snapshot.views {
            self.online.register_view(v.clone())?;
        }
        for rec in &snapshot.records {
            self.online.put_features(rec)?;
        }
        Ok(())
    }
}
