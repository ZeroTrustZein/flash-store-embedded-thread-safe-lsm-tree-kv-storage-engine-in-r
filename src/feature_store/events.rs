//! # Real-Time Feature Store Lifecycle Events and Integration Handlers
//!
//! Provides an event-driven bus for auditing, telemetry, streaming monitoring,
//! and metric tracking across feature ingestion, window emission, and storage sync.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::feature_store::metrics::FeatureMetricsTracker;
use crate::feature_store::types::{EntityId, FeatureName, FeatureViewId};

/// Lifecycle events emitted during feature store operations.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum FeatureEvent {
    /// A new feature view definition was registered.
    ViewRegistered {
        view_id: FeatureViewId,
        feature_count: usize,
        timestamp: u64,
    },
    /// A single entity feature record was ingested into the online store.
    RecordIngested {
        view_id: FeatureViewId,
        entity_id: EntityId,
        timestamp: u64,
    },
    /// A batch of feature records was ingested.
    BatchIngested {
        view_id: FeatureViewId,
        record_count: usize,
        duration_ms: u64,
        timestamp: u64,
    },
    /// Point-in-time features were served for entities.
    OnlineRead {
        view_id: FeatureViewId,
        entity_count: usize,
        duration_ms: u64,
        timestamp: u64,
    },
    /// A streaming window closed and emitted aggregated features.
    WindowEmitted {
        view_id: FeatureViewId,
        window_end: i64,
        record_count: usize,
        timestamp: u64,
    },
    /// Distribution drift was detected for a feature.
    DriftDetected {
        view_id: FeatureViewId,
        feature_name: FeatureName,
        drift_score: f64,
        threshold: f64,
        timestamp: u64,
    },
    /// Online store state was materialized or backfilled with offline columnar storage.
    SyncCompleted {
        view_id: FeatureViewId,
        rows_synced: usize,
        duration_ms: u64,
        timestamp: u64,
    },
    /// A storage snapshot was captured.
    SnapshotCreated {
        snapshot_name: String,
        record_count: usize,
        timestamp: u64,
    },
}

impl FeatureEvent {
    /// Returns the UNIX epoch millisecond timestamp of the event.
    pub fn timestamp(&self) -> u64 {
        match self {
            Self::ViewRegistered { timestamp, .. } => *timestamp,
            Self::RecordIngested { timestamp, .. } => *timestamp,
            Self::BatchIngested { timestamp, .. } => *timestamp,
            Self::OnlineRead { timestamp, .. } => *timestamp,
            Self::WindowEmitted { timestamp, .. } => *timestamp,
            Self::DriftDetected { timestamp, .. } => *timestamp,
            Self::SyncCompleted { timestamp, .. } => *timestamp,
            Self::SnapshotCreated { timestamp, .. } => *timestamp,
        }
    }

    /// Returns the associated feature view ID, if applicable.
    pub fn view_id(&self) -> Option<&FeatureViewId> {
        match self {
            Self::ViewRegistered { view_id, .. } => Some(view_id),
            Self::RecordIngested { view_id, .. } => Some(view_id),
            Self::BatchIngested { view_id, .. } => Some(view_id),
            Self::OnlineRead { view_id, .. } => Some(view_id),
            Self::WindowEmitted { view_id, .. } => Some(view_id),
            Self::DriftDetected { view_id, .. } => Some(view_id),
            Self::SyncCompleted { view_id, .. } => Some(view_id),
            Self::SnapshotCreated { .. } => None,
        }
    }

    /// Helper to get current epoch milliseconds.
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    }
}

/// Trait for handling feature store lifecycle events.
pub trait FeatureEventHandler: Send + Sync {
    /// Dispatches an event to the handler.
    fn on_event(&self, event: &FeatureEvent);
}

/// Closure-based event handler implementation.
pub struct FeatureCallbackEventHandler<F>
where
    F: Fn(&FeatureEvent) + Send + Sync,
{
    callback: F,
}

pub type CallbackEventHandler<F> = FeatureCallbackEventHandler<F>;

impl<F> FeatureCallbackEventHandler<F>
where
    F: Fn(&FeatureEvent) + Send + Sync,
{
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> FeatureEventHandler for FeatureCallbackEventHandler<F>
where
    F: Fn(&FeatureEvent) + Send + Sync,
{
    fn on_event(&self, event: &FeatureEvent) {
        (self.callback)(event);
    }
}

/// In-memory event collector for auditing, testing, and inspection.
#[derive(Debug, Default)]
pub struct FeatureCollectingEventHandler {
    events: RwLock<Vec<FeatureEvent>>,
    total_received: AtomicUsize,
}

pub type CollectingEventHandler = FeatureCollectingEventHandler;

impl FeatureCollectingEventHandler {
    pub fn new() -> Self {
        Self {
            events: RwLock::new(Vec::new()),
            total_received: AtomicUsize::new(0),
        }
    }

    /// Returns a copy of all collected events.
    pub fn collected_events(&self) -> Vec<FeatureEvent> {
        self.events.read().clone()
    }

    /// Returns the total count of received events.
    pub fn count(&self) -> usize {
        self.total_received.load(Ordering::Relaxed)
    }

    /// Clears all collected events.
    pub fn clear(&self) {
        let mut lock = self.events.write();
        lock.clear();
        self.total_received.store(0, Ordering::Relaxed);
    }
}

impl FeatureEventHandler for FeatureCollectingEventHandler {
    fn on_event(&self, event: &FeatureEvent) {
        self.total_received.fetch_add(1, Ordering::Relaxed);
        let mut lock = self.events.write();
        lock.push(event.clone());
    }
}

/// Event handler that forwards events into a `FeatureMetricsTracker`.
pub struct FeatureMetricsEventHandler {
    tracker: Arc<FeatureMetricsTracker>,
}

pub type MetricsEventHandler = FeatureMetricsEventHandler;

impl FeatureMetricsEventHandler {
    pub fn new(tracker: Arc<FeatureMetricsTracker>) -> Self {
        Self { tracker }
    }
}

impl FeatureEventHandler for FeatureMetricsEventHandler {
    fn on_event(&self, event: &FeatureEvent) {
        match event {
            FeatureEvent::RecordIngested { .. } => {
                self.tracker.record_online_write();
                self.tracker.record_ingested(1);
            }
            FeatureEvent::BatchIngested {
                record_count,
                duration_ms,
                ..
            } => {
                self.tracker.record_ingested(*record_count);
                self.tracker.record_batch_ingested(*duration_ms);
            }
            FeatureEvent::OnlineRead {
                entity_count,
                duration_ms,
                ..
            } => {
                self.tracker.record_online_read(*entity_count, *duration_ms);
            }
            FeatureEvent::WindowEmitted { record_count, .. } => {
                self.tracker.record_window_emitted(*record_count);
            }
            FeatureEvent::DriftDetected { .. } => {
                self.tracker.record_drift_alert();
            }
            _ => {}
        }
    }
}

/// Thread-safe broadcaster managing fan-out of feature store events.
#[derive(Default)]
pub struct FeatureEventBroadcaster {
    handlers: RwLock<Vec<Arc<dyn FeatureEventHandler>>>,
}

impl FeatureEventBroadcaster {
    pub fn new() -> Self {
        Self {
            handlers: RwLock::new(Vec::new()),
        }
    }

    /// Subscribes a new event handler.
    pub fn add_handler(&self, handler: Arc<dyn FeatureEventHandler>) {
        let mut lock = self.handlers.write();
        lock.push(handler);
    }

    /// Broadcasts an event to all subscribed handlers.
    pub fn broadcast(&self, event: &FeatureEvent) {
        let lock = self.handlers.read();
        for handler in lock.iter() {
            handler.on_event(event);
        }
    }

    /// Returns the number of registered handlers.
    pub fn handler_count(&self) -> usize {
        self.handlers.read().len()
    }
}
