//! Unified Feature Store Engine Orchestrator
//!
//! Provides the primary user-facing engine coordinating:
//! - Low-latency point-in-time online feature serving backed by FlashStore.
//! - Analytical offline historical feature retrieval backed by Parquet columnar storage.
//! - Dual-write synchronization between streaming ingestion, online KV, and offline Parquet.
//! - End-to-end schema validation, metadata persistence, and entity registry.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::config::OptionsBuilder;
use crate::engine::FlashStore;
use crate::error::{FlashStoreError, Result};
use crate::feature_store::columnar::ColumnarStore;
use crate::feature_store::online::OnlineStore;
use crate::feature_store::pipeline::StreamingPipeline;
use crate::feature_store::types::{
    FeatureBatch, FeatureRecord, FeatureViewDefinition, FeatureViewId, HistoricalFeatureRequest,
    HistoricalFeatureResponse, OfflineColumnarStore, OnlineFeatureRequest, OnlineFeatureResponse,
    OnlineFeatureStore, ParquetSchema, PipelineConfig,
};

/// Primary Feature Store Engine coordinating online serving and offline analytical columnar subsystems.
#[derive(Clone)]
pub struct FeatureStoreEngine {
    online: OnlineStore,
    columnar: Arc<parking_lot::RwLock<ColumnarStore>>,
    base_dir: PathBuf,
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

        let online = OnlineStore::new(db);
        let columnar = ColumnarStore::open(&columnar_dir)?;

        Ok(Self {
            online,
            columnar: Arc::new(parking_lot::RwLock::new(columnar)),
            base_dir: base_path,
        })
    }

    /// Creates an engine with an existing FlashStore instance and custom columnar directory.
    pub fn with_db(db: FlashStore, columnar_dir: impl AsRef<Path>) -> Result<Self> {
        let columnar = ColumnarStore::open(columnar_dir)?;
        Ok(Self {
            online: OnlineStore::new(db),
            columnar: Arc::new(parking_lot::RwLock::new(columnar)),
            base_dir: PathBuf::new(),
        })
    }

    /// Registers a feature view schema into online storage and sets up its offline columnar table.
    pub fn register_view(
        &self,
        view: FeatureViewDefinition,
        parquet_schema: Option<ParquetSchema>,
    ) -> Result<()> {
        let view_id = view.id.clone();
        self.online.register_view(view)?;

        if let Some(schema) = parquet_schema {
            let mut col_lock = self.columnar.write();
            col_lock.register_schema(view_id, schema);
        }
        Ok(())
    }

    /// Writes a single feature record to the online store.
    pub fn put_online(&self, record: &FeatureRecord) -> Result<()> {
        self.online.put_features(record)
    }

    /// Reads point-in-time features for entity keys from the online store.
    pub fn get_online(&self, request: &OnlineFeatureRequest) -> Result<OnlineFeatureResponse> {
        self.online.get_features(request)
    }

    /// Ingests a batch of feature records with dual-write into online KV and offline Parquet.
    pub fn ingest_batch(&self, batch: &FeatureBatch) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }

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
                crate::feature_store::types::ColumnDescriptor::required(
                    "entity_id",
                    crate::feature_store::types::ParquetPhysicalType::ByteArray,
                ),
                crate::feature_store::types::ColumnDescriptor::required(
                    "timestamp_millis",
                    crate::feature_store::types::ParquetPhysicalType::Int64,
                ),
            ];
            if let Some(first) = batch.records.first() {
                for (fname, fval) in &first.values {
                    let ptype = match fval.data_type() {
                        Some(crate::feature_store::types::FeatureDataType::Boolean) => {
                            crate::feature_store::types::ParquetPhysicalType::Boolean
                        }
                        Some(crate::feature_store::types::FeatureDataType::Int32) => {
                            crate::feature_store::types::ParquetPhysicalType::Int32
                        }
                        Some(crate::feature_store::types::FeatureDataType::Int64) => {
                            crate::feature_store::types::ParquetPhysicalType::Int64
                        }
                        Some(crate::feature_store::types::FeatureDataType::Float32) => {
                            crate::feature_store::types::ParquetPhysicalType::Float
                        }
                        Some(crate::feature_store::types::FeatureDataType::Float64) => {
                            crate::feature_store::types::ParquetPhysicalType::Double
                        }
                        _ => crate::feature_store::types::ParquetPhysicalType::ByteArray,
                    };
                    descriptors.push(crate::feature_store::types::ColumnDescriptor::optional(
                        fname.as_str(),
                        ptype,
                    ));
                }
            }
            ParquetSchema::new(view_id.as_str(), descriptors)
        });

        let row_group = ColumnarStore::batch_to_row_group(view_id, &schema, &batch.records)?;
        col_lock.append_row_group(view_id, row_group)?;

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
}
