//! # Persistent Storage Adapter for Feature Store Subsystem
//!
//! Provides atomic persistence, schema registration, record caching,
//! snapshot export/restore, and entity catalog indexing over FlashStore LSM-tree engine.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::batch::WriteBatch;
use crate::engine::FlashStore;
use crate::error::{FlashStoreError, Result};
use crate::feature_store::types::{
    EntityId, FeatureRecord, FeatureStoreKey, FeatureViewDefinition, FeatureViewId,
};

/// Key namespace prefixes for the feature store inside FlashStore LSM engine.
pub const PREFIX_FS_VIEW: &[u8] = b"fs:view:";
pub const PREFIX_FS_ONLINE: &[u8] = b"fs:online:";
pub const PREFIX_FS_ENTITY: &[u8] = b"fs:entity:";
pub const PREFIX_FS_SNAPSHOT: &[u8] = b"fs:snap:";

/// Metadata and serialized payload for a feature store snapshot.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FeatureStoreSnapshot {
    /// Snapshot identifier / label.
    pub name: String,
    /// UNIX timestamp when created.
    pub timestamp_millis: u64,
    /// Registered feature view schemas.
    pub views: Vec<FeatureViewDefinition>,
    /// Persisted entity feature records.
    pub records: Vec<FeatureRecord>,
}

/// Storage adapter providing atomic persistence, recovery, and snapshotting
/// between the feature store subsystem and the underlying FlashStore LSM engine.
#[derive(Clone)]
pub struct FeatureStoreAdapter {
    store: Arc<FlashStore>,
}

impl FeatureStoreAdapter {
    /// Creates a new `FeatureStoreAdapter` wrapping the given `FlashStore` engine.
    pub fn new(store: Arc<FlashStore>) -> Self {
        Self { store }
    }

    /// Returns a reference to the underlying `FlashStore` engine.
    pub fn store(&self) -> &Arc<FlashStore> {
        &self.store
    }

    /// Generates key for feature view schema definition.
    pub fn view_key(view_id: &str) -> Vec<u8> {
        [PREFIX_FS_VIEW, view_id.as_bytes()].concat()
    }

    /// Generates key for entity feature record.
    pub fn online_key(view_id: &str, entity_id: &str) -> Vec<u8> {
        FeatureStoreKey::online_key(view_id, entity_id)
    }

    /// Generates key for entity presence index.
    pub fn entity_index_key(view_id: &str, entity_id: &str) -> Vec<u8> {
        format!("fs:entity:{}:{}", view_id, entity_id).into_bytes()
    }

    /// Generates key for snapshot metadata.
    pub fn snapshot_key(name: &str) -> Vec<u8> {
        [PREFIX_FS_SNAPSHOT, name.as_bytes()].concat()
    }

    /// Saves a feature view definition into persistent storage.
    pub fn save_view(&self, view: &FeatureViewDefinition) -> Result<()> {
        let key = Self::view_key(view.id.as_str());
        let val = bincode::serialize(view).map_err(FlashStoreError::BincodeError)?;
        self.store.put(key, val)
    }

    /// Loads a feature view definition from persistent storage.
    pub fn load_view(&self, view_id: &FeatureViewId) -> Result<Option<FeatureViewDefinition>> {
        let key = Self::view_key(view_id.as_str());
        if let Some(val) = self.store.get(key)? {
            let view = bincode::deserialize(&val).map_err(FlashStoreError::BincodeError)?;
            Ok(Some(view))
        } else {
            Ok(None)
        }
    }

    /// Lists all registered feature view definitions.
    pub fn list_views(&self) -> Result<Vec<FeatureViewDefinition>> {
        let prefix = PREFIX_FS_VIEW;
        let entries = self
            .store
            .scan(Some(bytes::Bytes::copy_from_slice(prefix)), None)?;
        let mut views = Vec::new();
        for (k, v) in entries {
            if !k.starts_with(prefix) {
                break;
            }
            if let Ok(view) = bincode::deserialize::<FeatureViewDefinition>(&v) {
                views.push(view);
            }
        }
        Ok(views)
    }

    /// Deletes a feature view definition.
    pub fn delete_view(&self, view_id: &FeatureViewId) -> Result<()> {
        let key = Self::view_key(view_id.as_str());
        self.store.delete(key)
    }

    /// Persists a single entity feature record atomically with entity indexing.
    pub fn put_record(&self, record: &FeatureRecord) -> Result<()> {
        let mut batch = WriteBatch::new();
        let key = Self::online_key(record.view_id.as_str(), record.entity_id.as_str());
        let bytes = record.to_bytes()?;
        batch.put(key, bytes);

        let entity_key = Self::entity_index_key(record.view_id.as_str(), record.entity_id.as_str());
        batch.put(entity_key, vec![1]);

        self.store.write_batch(batch)
    }

    /// Persists multiple feature records atomically in a single batch.
    pub fn put_records_batch(&self, records: &[FeatureRecord]) -> Result<()> {
        if records.is_empty() {
            return Ok(());
        }
        let mut batch = WriteBatch::new();
        for rec in records {
            let key = Self::online_key(rec.view_id.as_str(), rec.entity_id.as_str());
            let bytes = rec.to_bytes()?;
            batch.put(key, bytes);

            let entity_key = Self::entity_index_key(rec.view_id.as_str(), rec.entity_id.as_str());
            batch.put(entity_key, vec![1]);
        }
        self.store.write_batch(batch)
    }

    /// Retrieves an entity feature record from persistent storage.
    pub fn get_record(
        &self,
        view_id: &FeatureViewId,
        entity_id: &EntityId,
    ) -> Result<Option<FeatureRecord>> {
        let key = Self::online_key(view_id.as_str(), entity_id.as_str());
        if let Some(val) = self.store.get(key)? {
            let rec = FeatureRecord::from_bytes(&val)?;
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    /// Deletes an entity feature record and its entity index.
    pub fn delete_record(&self, view_id: &FeatureViewId, entity_id: &EntityId) -> Result<()> {
        let mut batch = WriteBatch::new();
        let key = Self::online_key(view_id.as_str(), entity_id.as_str());
        batch.delete(key);

        let entity_key = Self::entity_index_key(view_id.as_str(), entity_id.as_str());
        batch.delete(entity_key);

        self.store.write_batch(batch)
    }

    /// Scans all entity feature records belonging to a given feature view.
    pub fn scan_records(&self, view_id: &FeatureViewId) -> Result<Vec<FeatureRecord>> {
        let prefix = FeatureStoreKey::online_view_prefix(view_id.as_str());
        let entries = self
            .store
            .scan(Some(bytes::Bytes::copy_from_slice(&prefix)), None)?;
        let mut records = Vec::new();

        for (k, v) in entries {
            if !k.starts_with(&prefix) {
                break;
            }
            if let Ok(rec) = FeatureRecord::from_bytes(&v) {
                records.push(rec);
            }
        }
        Ok(records)
    }

    /// Returns all entity IDs indexed for a given feature view.
    pub fn entity_keys_for_view(&self, view_id: &FeatureViewId) -> Result<Vec<EntityId>> {
        let prefix = format!("fs:entity:{}:", view_id.as_str()).into_bytes();
        let entries = self
            .store
            .scan(Some(bytes::Bytes::copy_from_slice(&prefix)), None)?;
        let mut entities = HashSet::new();

        for (k, _) in entries {
            if !k.starts_with(&prefix) {
                break;
            }
            if let Ok(str_key) = std::str::from_utf8(&k) {
                if let Some(id_part) =
                    str_key.strip_prefix(&format!("fs:entity:{}:", view_id.as_str()))
                {
                    entities.insert(EntityId::new(id_part));
                }
            }
        }
        Ok(entities.into_iter().collect())
    }

    /// Captures a point-in-time snapshot of registered views and feature records.
    pub fn create_snapshot(&self, name: &str) -> Result<FeatureStoreSnapshot> {
        let views = self.list_views()?;
        let mut records = Vec::new();
        for v in &views {
            records.extend(self.scan_records(&v.id)?);
        }

        let timestamp_millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let snapshot = FeatureStoreSnapshot {
            name: name.to_string(),
            timestamp_millis,
            views,
            records,
        };

        let key = Self::snapshot_key(name);
        let val = bincode::serialize(&snapshot).map_err(FlashStoreError::BincodeError)?;
        self.store.put(key, val)?;

        Ok(snapshot)
    }

    /// Restores view definitions and records from a snapshot.
    pub fn restore_snapshot(&self, snapshot: &FeatureStoreSnapshot) -> Result<()> {
        for v in &snapshot.views {
            self.save_view(v)?;
        }
        self.put_records_batch(&snapshot.records)?;
        Ok(())
    }

    /// Loads a saved snapshot by name.
    pub fn load_snapshot(&self, name: &str) -> Result<Option<FeatureStoreSnapshot>> {
        let key = Self::snapshot_key(name);
        if let Some(val) = self.store.get(key)? {
            let snap = bincode::deserialize(&val).map_err(FlashStoreError::BincodeError)?;
            Ok(Some(snap))
        } else {
            Ok(None)
        }
    }

    /// Lists all saved snapshots.
    pub fn list_snapshots(&self) -> Result<Vec<FeatureStoreSnapshot>> {
        let prefix = PREFIX_FS_SNAPSHOT;
        let entries = self
            .store
            .scan(Some(bytes::Bytes::copy_from_slice(prefix)), None)?;
        let mut snapshots = Vec::new();
        for (k, v) in entries {
            if !k.starts_with(prefix) {
                break;
            }
            if let Ok(snap) = bincode::deserialize::<FeatureStoreSnapshot>(&v) {
                snapshots.push(snap);
            }
        }
        Ok(snapshots)
    }

    /// Deletes a saved snapshot by name.
    pub fn delete_snapshot(&self, name: &str) -> Result<()> {
        let key = Self::snapshot_key(name);
        self.store.delete(key)
    }
}
