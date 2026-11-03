//! Online Low-Latency Feature Serving Engine backed by FlashStore LSM-Tree
//!
//! Handles:
//! - Writing / updating entity feature records with schema validation & TTL.
//! - Point-in-time entity feature lookups (batch or single).
//! - Feature view registration and schema management.
//! - LSM key encoding and atomic updates.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::RwLock;

use crate::engine::FlashStore;
use crate::error::{FlashStoreError, Result};
use crate::feature_store::types::{
    EntityId, FeatureName, FeatureRecord, FeatureStoreKey, FeatureViewDefinition, FeatureViewId,
    OnlineFeatureRequest, OnlineFeatureResponse, OnlineFeatureStore,
};

/// Online feature store service backed by FlashStore key-value engine.
#[derive(Clone)]
pub struct OnlineStore {
    db: FlashStore,
    schemas: Arc<RwLock<HashMap<FeatureViewId, FeatureViewDefinition>>>,
}

impl OnlineStore {
    /// Creates a new `OnlineStore` using an active `FlashStore` engine instance.
    pub fn new(db: FlashStore) -> Self {
        Self {
            db,
            schemas: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Registers a feature view schema into the online store and persists it into LSM.
    pub fn register_view(&self, view: FeatureViewDefinition) -> Result<()> {
        let key = FeatureStoreKey::schema_key(view.id.as_str());
        let val = bincode::serialize(&view).map_err(FlashStoreError::BincodeError)?;
        self.db.put(key, val)?;

        let mut lock = self.schemas.write();
        lock.insert(view.id.clone(), view);
        Ok(())
    }

    /// Retrieves a registered feature view definition from memory or persisted LSM storage.
    pub fn get_view(&self, view_id: &FeatureViewId) -> Result<Option<FeatureViewDefinition>> {
        {
            let lock = self.schemas.read();
            if let Some(v) = lock.get(view_id) {
                return Ok(Some(v.clone()));
            }
        }

        let key = FeatureStoreKey::schema_key(view_id.as_str());
        if let Some(raw) = self.db.get(key)? {
            let view: FeatureViewDefinition =
                bincode::deserialize(&raw).map_err(FlashStoreError::BincodeError)?;
            let mut lock = self.schemas.write();
            lock.insert(view_id.clone(), view.clone());
            return Ok(Some(view));
        }

        Ok(None)
    }

    /// Scans all online entities for a given feature view.
    pub fn scan_view_records(&self, view_id: &FeatureViewId) -> Result<Vec<FeatureRecord>> {
        let prefix = FeatureStoreKey::online_view_prefix(view_id.as_str());
        let entries = self
            .db
            .scan(Some(bytes::Bytes::copy_from_slice(&prefix)), None)?;
        let mut records = Vec::new();

        for (k, val) in entries {
            if !k.starts_with(&prefix) {
                break;
            }
            if let Ok(rec) = FeatureRecord::from_bytes(&val) {
                records.push(rec);
            }
        }
        Ok(records)
    }

    /// Deletes an entity's feature record from the online store.
    pub fn delete_features(&self, view_id: &FeatureViewId, entity_id: &EntityId) -> Result<()> {
        let key = FeatureStoreKey::online_key(view_id.as_str(), entity_id.as_str());
        self.db.delete(key)
    }
}

impl OnlineFeatureStore for OnlineStore {
    fn put_features(&self, record: &FeatureRecord) -> Result<()> {
        let view = self
            .get_view(&record.view_id)?
            .ok_or_else(|| FlashStoreError::FeatureStore(format!("Unknown view '{}'", record.view_id)))?;

        view.validate_record(record)?;

        let key = FeatureStoreKey::online_key(record.view_id.as_str(), record.entity_id.as_str());
        let val = record.to_bytes()?;
        self.db.put(key, val)
    }

    fn get_features(&self, request: &OnlineFeatureRequest) -> Result<OnlineFeatureResponse> {
        let start = Instant::now();
        let view = self
            .get_view(&request.view_id)?
            .ok_or_else(|| FlashStoreError::FeatureStore(format!("Unknown view '{}'", request.view_id)))?;

        let filter_set: Option<HashSet<&FeatureName>> = if request.feature_names.is_empty() {
            None
        } else {
            Some(request.feature_names.iter().collect())
        };

        let mut records = Vec::new();
        let mut missing_keys = Vec::new();

        for entity_id in &request.entity_keys {
            let key = FeatureStoreKey::online_key(request.view_id.as_str(), entity_id.as_str());
            match self.db.get(key)? {
                Some(raw) => {
                    let mut rec = FeatureRecord::from_bytes(&raw)?;

                    // Check TTL expiration if view specifies ttl_seconds
                    if let Some(ttl_sec) = view.ttl_seconds {
                        let now_millis = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap_or_default()
                            .as_millis() as i64;
                        let age_millis = now_millis - rec.timestamp_millis;
                        if age_millis > (ttl_sec as i64 * 1000) {
                            missing_keys.push(entity_id.clone());
                            continue;
                        }
                    }

                    // Apply feature projection if requested
                    if let Some(ref allowed) = filter_set {
                        rec.values.retain(|k, _| allowed.contains(k));
                    }

                    records.push(rec);
                }
                None => {
                    missing_keys.push(entity_id.clone());
                }
            }
        }

        let latency_micros = start.elapsed().as_micros() as u64;

        Ok(OnlineFeatureResponse {
            view_id: request.view_id.clone(),
            records,
            missing_keys,
            latency_micros,
        })
    }
}
