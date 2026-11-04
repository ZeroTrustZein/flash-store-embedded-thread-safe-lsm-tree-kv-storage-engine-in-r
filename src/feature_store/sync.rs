//! # Online-to-Offline Synchronization and Consistency Coordinator
//!
//! Provides bidirectional sync, backfilling from offline Parquet into online LSM,
//! materialization from online LSM into offline Parquet, and parity verification.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::error::{FlashStoreError, Result};
use crate::feature_store::columnar::ColumnarStore;
use crate::feature_store::events::{FeatureEvent, FeatureEventBroadcaster};
use crate::feature_store::metrics::FeatureMetricsTracker;
use crate::feature_store::online::OnlineStore;
use crate::feature_store::types::{
    ColumnDescriptor, EntityId, FeatureName, FeatureRecord, FeatureViewId,
    HistoricalFeatureRequest, OfflineColumnarStore, OnlineFeatureStore, ParquetPhysicalType,
    ParquetSchema,
};

/// Summary report returned after a synchronization operation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SyncReport {
    /// Target feature view ID.
    pub view_id: FeatureViewId,
    /// Number of feature records synchronized.
    pub rows_synced: usize,
    /// Wall-clock duration of the sync in milliseconds.
    pub duration_ms: u64,
    /// Operational status message.
    pub status: String,
}

/// Report summarizing consistency check between online and offline stores.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConsistencyReport {
    /// Target feature view ID.
    pub view_id: FeatureViewId,
    /// Number of records present in online store.
    pub online_count: usize,
    /// Number of records found in offline store.
    pub offline_count: usize,
    /// Number of entities matching exactly across both stores.
    pub matching_count: usize,
    /// Entities present in online store but missing in offline store.
    pub missing_in_offline: Vec<EntityId>,
    /// Entities present in offline store but missing in online store.
    pub missing_in_online: Vec<EntityId>,
    /// Whether parity is fully preserved.
    pub is_consistent: bool,
}

/// Coordinator orchestrating synchronization and consistency verification
/// between the Online LSM store and the Offline Columnar Parquet store.
#[derive(Clone)]
pub struct FeatureSyncCoordinator {
    online: OnlineStore,
    columnar: Arc<RwLock<ColumnarStore>>,
    metrics: Arc<FeatureMetricsTracker>,
    events: Arc<FeatureEventBroadcaster>,
}

impl FeatureSyncCoordinator {
    /// Creates a new `FeatureSyncCoordinator`.
    pub fn new(
        online: OnlineStore,
        columnar: Arc<RwLock<ColumnarStore>>,
        metrics: Arc<FeatureMetricsTracker>,
        events: Arc<FeatureEventBroadcaster>,
    ) -> Self {
        Self {
            online,
            columnar,
            metrics,
            events,
        }
    }

    /// Backfills historical records from offline Parquet into the online store.
    pub fn sync_offline_to_online(
        &self,
        view_id: &FeatureViewId,
        start_time_millis: Option<i64>,
        end_time_millis: Option<i64>,
    ) -> Result<SyncReport> {
        let start_instant = Instant::now();
        let view_def = self.online.get_view(view_id)?.ok_or_else(|| {
            FlashStoreError::FeatureStore(format!("View '{}' not registered", view_id))
        })?;

        let col_lock = self.columnar.read();
        let feature_names: Vec<FeatureName> =
            view_def.features.iter().map(|f| f.name.clone()).collect();

        let req = HistoricalFeatureRequest {
            view_id: view_id.clone(),
            entity_keys: Vec::new(),
            feature_names: feature_names.clone(),
            start_time_millis: start_time_millis.unwrap_or(0),
            end_time_millis: end_time_millis.unwrap_or(i64::MAX),
            as_of_timestamps: None,
        };

        let hist_resp = col_lock.query_historical(&req)?;
        drop(col_lock);

        let mut synced_count = 0;
        for rg in hist_resp.row_groups {
            let entity_col = rg.get_column("entity_id");
            let ts_col = rg.get_column("timestamp_millis");

            let row_count = rg.metadata.num_rows as usize;
            for i in 0..row_count {
                let entity_val = entity_col
                    .and_then(|c| c.values.as_ref())
                    .and_then(|vals| vals.get(i))
                    .and_then(|v| v.as_str());
                let ts_val = ts_col
                    .and_then(|c| c.values.as_ref())
                    .and_then(|vals| vals.get(i))
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);

                if let Some(entity_str) = entity_val {
                    let mut record = FeatureRecord::new(view_id.as_str(), entity_str, ts_val);
                    for fname in &feature_names {
                        if let Some(col) = rg.get_column(fname.as_str()) {
                            if let Some(vals) = &col.values {
                                if let Some(val) = vals.get(i) {
                                    if !val.is_null() {
                                        record = record.with_feature(fname.as_str(), val.clone());
                                    }
                                }
                            }
                        }
                    }

                    self.online.put_features(&record)?;
                    synced_count += 1;
                }
            }
        }

        let duration_ms = start_instant.elapsed().as_millis() as u64;
        self.metrics.record_ingested(synced_count);
        self.metrics.record_batch_ingested(duration_ms);

        let event = FeatureEvent::SyncCompleted {
            view_id: view_id.clone(),
            rows_synced: synced_count,
            duration_ms,
            timestamp: FeatureEvent::now_ms(),
        };
        self.events.broadcast(&event);

        Ok(SyncReport {
            view_id: view_id.clone(),
            rows_synced: synced_count,
            duration_ms,
            status: format!(
                "Successfully backfilled {} records into online store",
                synced_count
            ),
        })
    }

    /// Materializes online store records into offline Parquet row groups.
    pub fn sync_online_to_offline(&self, view_id: &FeatureViewId) -> Result<SyncReport> {
        let start_instant = Instant::now();
        let records = self.online.scan_view_records(view_id)?;
        if records.is_empty() {
            return Ok(SyncReport {
                view_id: view_id.clone(),
                rows_synced: 0,
                duration_ms: start_instant.elapsed().as_millis() as u64,
                status: "No online records found to materialize".to_string(),
            });
        }

        let mut col_lock = self.columnar.write();
        let schema = col_lock.get_schema(view_id).cloned().unwrap_or_else(|| {
            let mut descriptors = vec![
                ColumnDescriptor::required("entity_id", ParquetPhysicalType::ByteArray),
                ColumnDescriptor::required("timestamp_millis", ParquetPhysicalType::Int64),
            ];
            if let Some(first) = records.first() {
                for (fname, fval) in &first.values {
                    let ptype = match fval.data_type() {
                        Some(crate::feature_store::types::FeatureDataType::Boolean) => {
                            ParquetPhysicalType::Boolean
                        }
                        Some(crate::feature_store::types::FeatureDataType::Int32) => {
                            ParquetPhysicalType::Int32
                        }
                        Some(crate::feature_store::types::FeatureDataType::Int64) => {
                            ParquetPhysicalType::Int64
                        }
                        Some(crate::feature_store::types::FeatureDataType::Float32) => {
                            ParquetPhysicalType::Float
                        }
                        Some(crate::feature_store::types::FeatureDataType::Float64) => {
                            ParquetPhysicalType::Double
                        }
                        _ => ParquetPhysicalType::ByteArray,
                    };
                    descriptors.push(ColumnDescriptor::optional(fname.as_str(), ptype));
                }
            }
            ParquetSchema::new(view_id.as_str(), descriptors)
        });

        let row_group = ColumnarStore::batch_to_row_group(view_id, &schema, &records)?;
        let row_count = records.len();
        col_lock.append_row_group(view_id, row_group)?;
        drop(col_lock);

        let duration_ms = start_instant.elapsed().as_millis() as u64;
        self.metrics.record_batch_ingested(duration_ms);

        let event = FeatureEvent::SyncCompleted {
            view_id: view_id.clone(),
            rows_synced: row_count,
            duration_ms,
            timestamp: FeatureEvent::now_ms(),
        };
        self.events.broadcast(&event);

        Ok(SyncReport {
            view_id: view_id.clone(),
            rows_synced: row_count,
            duration_ms,
            status: format!(
                "Successfully materialized {} online records to columnar storage",
                row_count
            ),
        })
    }

    /// Verifies entity parity between online and offline stores.
    pub fn verify_consistency(&self, view_id: &FeatureViewId) -> Result<ConsistencyReport> {
        let online_records = self.online.scan_view_records(view_id)?;
        let online_entities: HashSet<EntityId> =
            online_records.into_iter().map(|r| r.entity_id).collect();

        let col_lock = self.columnar.read();
        let hist_resp = col_lock.query_historical(&HistoricalFeatureRequest {
            view_id: view_id.clone(),
            entity_keys: Vec::new(),
            feature_names: Vec::new(),
            start_time_millis: 0,
            end_time_millis: i64::MAX,
            as_of_timestamps: None,
        })?;
        drop(col_lock);

        let mut offline_entities = HashSet::new();
        for rg in hist_resp.row_groups {
            if let Some(col) = rg.get_column("entity_id") {
                if let Some(vals) = &col.values {
                    for v in vals {
                        if let Some(s) = v.as_str() {
                            offline_entities.insert(EntityId::new(s));
                        }
                    }
                }
            }
        }

        let mut matching_count = 0;
        let mut missing_in_offline = Vec::new();
        for e in &online_entities {
            if offline_entities.contains(e) {
                matching_count += 1;
            } else {
                missing_in_offline.push(e.clone());
            }
        }

        let mut missing_in_online = Vec::new();
        for e in &offline_entities {
            if !online_entities.contains(e) {
                missing_in_online.push(e.clone());
            }
        }

        let is_consistent = missing_in_offline.is_empty() && missing_in_online.is_empty();

        Ok(ConsistencyReport {
            view_id: view_id.clone(),
            online_count: online_entities.len(),
            offline_count: offline_entities.len(),
            matching_count,
            missing_in_offline,
            missing_in_online,
            is_consistent,
        })
    }
}
