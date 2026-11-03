//! # Feature Store Telemetry, Metrics, and Drift Detection Subsystem
//!
//! Provides thread-safe metrics collection, serving latency tracking,
//! throughput counters, and statistical drift detection for feature values.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

use crate::feature_store::types::{FeatureName, StreamingAccumulator};

/// Snapshot summary of latency metrics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatencySummary {
    pub count: u64,
    pub total_ms: u64,
    pub min_ms: u64,
    pub max_ms: u64,
    pub avg_ms: f64,
}

impl Default for LatencySummary {
    fn default() -> Self {
        Self {
            count: 0,
            total_ms: 0,
            min_ms: 0,
            max_ms: 0,
            avg_ms: 0.0,
        }
    }
}

/// Thread-safe duration and count tracker.
#[derive(Debug)]
pub struct DurationTracker {
    count: AtomicU64,
    total_micros: AtomicU64,
    min_micros: AtomicU64,
    max_micros: AtomicU64,
}

impl Default for DurationTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl DurationTracker {
    pub fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_micros: AtomicU64::new(0),
            min_micros: AtomicU64::new(u64::MAX),
            max_micros: AtomicU64::new(0),
        }
    }

    pub fn record(&self, duration: Duration) {
        let micros = duration.as_micros() as u64;
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total_micros.fetch_add(micros, Ordering::Relaxed);

        let mut curr_min = self.min_micros.load(Ordering::Relaxed);
        while micros < curr_min {
            match self.min_micros.compare_exchange_weak(
                curr_min,
                micros,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => curr_min = actual,
            }
        }

        let mut curr_max = self.max_micros.load(Ordering::Relaxed);
        while micros > curr_max {
            match self.max_micros.compare_exchange_weak(
                curr_max,
                micros,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => curr_max = actual,
            }
        }
    }

    pub fn summary(&self) -> LatencySummary {
        let count = self.count.load(Ordering::Relaxed);
        if count == 0 {
            return LatencySummary::default();
        }

        let total_micros = self.total_micros.load(Ordering::Relaxed);
        let min_micros = self.min_micros.load(Ordering::Relaxed);
        let max_micros = self.max_micros.load(Ordering::Relaxed);

        let total_ms = total_micros / 1000;
        let min_ms = if min_micros == u64::MAX {
            0
        } else {
            min_micros / 1000
        };
        let max_ms = max_micros / 1000;
        let avg_ms = (total_micros as f64 / count as f64) / 1000.0;

        LatencySummary {
            count,
            total_ms,
            min_ms,
            max_ms,
            avg_ms,
        }
    }

    pub fn reset(&self) {
        self.count.store(0, Ordering::Relaxed);
        self.total_micros.store(0, Ordering::Relaxed);
        self.min_micros.store(u64::MAX, Ordering::Relaxed);
        self.max_micros.store(0, Ordering::Relaxed);
    }
}

/// Baseline reference distribution for a feature to detect statistical drift.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BaselineFeatureDistribution {
    pub mean: f64,
    pub std_dev: f64,
    pub min: f64,
    pub max: f64,
    pub count: u64,
}

impl BaselineFeatureDistribution {
    pub fn new(mean: f64, std_dev: f64, min: f64, max: f64, count: u64) -> Self {
        Self {
            mean,
            std_dev: if std_dev.abs() < 1e-9 { 1e-9 } else { std_dev },
            min,
            max,
            count,
        }
    }

    /// Creates a baseline distribution from a `StreamingAccumulator`.
    pub fn from_accumulator(acc: &StreamingAccumulator) -> Option<Self> {
        let count = acc.count;
        if count == 0 {
            return None;
        }
        let mean = acc.mean;
        let std_dev = acc
            .compute(crate::feature_store::types::AggregationFunction::StdDev)
            .unwrap_or(1e-9);
        let min = acc.min;
        let max = acc.max;
        Some(Self::new(mean, std_dev, min, max, count))
    }

    /// Computes the standardized z-score difference of an observed mean.
    pub fn z_score(&self, observed_mean: f64) -> f64 {
        (observed_mean - self.mean).abs() / self.std_dev
    }
}

/// Feature drift evaluation report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DriftReport {
    /// Total features inspected for drift.
    pub total_features_checked: usize,
    /// List of features flagged as drifted.
    pub drifted_features: Vec<FeatureName>,
    /// Calculated z-score or drift metric per feature.
    pub drift_scores: HashMap<FeatureName, f64>,
    /// Threshold used for detection.
    pub threshold: f64,
    /// Detailed warning strings.
    pub warnings: Vec<String>,
}

impl DriftReport {
    pub fn is_drift_detected(&self) -> bool {
        !self.drifted_features.is_empty()
    }
}

/// Statistical drift detector tracking baseline feature distributions and evaluating shifts.
#[derive(Debug, Default)]
pub struct DriftDetector {
    baselines: RwLock<HashMap<FeatureName, BaselineFeatureDistribution>>,
    default_threshold: f64,
}

impl DriftDetector {
    /// Creates a new `DriftDetector` with a specified z-score threshold (e.g. 3.0 for 99.7% confidence).
    pub fn new(threshold: f64) -> Self {
        Self {
            baselines: RwLock::new(HashMap::new()),
            default_threshold: if threshold <= 0.0 { 3.0 } else { threshold },
        }
    }

    /// Registers a baseline distribution for a given feature.
    pub fn set_baseline(&self, feature: FeatureName, dist: BaselineFeatureDistribution) {
        let mut lock = self.baselines.write();
        lock.insert(feature, dist);
    }

    /// Evaluates current feature accumulators against established baselines.
    pub fn evaluate_accumulators(
        &self,
        accumulators: &HashMap<FeatureName, StreamingAccumulator>,
    ) -> DriftReport {
        let baselines = self.baselines.read();
        let mut drifted_features = Vec::new();
        let mut drift_scores = HashMap::new();
        let mut warnings = Vec::new();

        for (feat, acc) in accumulators {
            if let Some(base) = baselines.get(feat) {
                if acc.count > 0 {
                    let z = base.z_score(acc.mean);
                    drift_scores.insert(feat.clone(), z);
                    if z >= self.default_threshold {
                        drifted_features.push(feat.clone());
                        warnings.push(format!(
                            "Feature '{}' drifted: z-score={:.2} (threshold={:.2}), observed_mean={:.2}, baseline_mean={:.2}",
                            feat, z, self.default_threshold, acc.mean, base.mean
                        ));
                    }
                }
            }
        }

        DriftReport {
            total_features_checked: baselines.len(),
            drifted_features,
            drift_scores,
            threshold: self.default_threshold,
            warnings,
        }
    }
}

/// Comprehensive thread-safe metrics tracker for the Feature Store subsystem.
#[derive(Debug)]
pub struct FeatureMetricsTracker {
    start_time: Instant,
    online_reads: AtomicU64,
    online_writes: AtomicU64,
    records_ingested: AtomicU64,
    batches_ingested: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    window_emits: AtomicU64,
    drift_alerts: AtomicU64,

    read_latency: DurationTracker,
    write_latency: DurationTracker,
    batch_latency: DurationTracker,
    streaming_latency: DurationTracker,
}

impl Default for FeatureMetricsTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl FeatureMetricsTracker {
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),
            online_reads: AtomicU64::new(0),
            online_writes: AtomicU64::new(0),
            records_ingested: AtomicU64::new(0),
            batches_ingested: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            window_emits: AtomicU64::new(0),
            drift_alerts: AtomicU64::new(0),

            read_latency: DurationTracker::new(),
            write_latency: DurationTracker::new(),
            batch_latency: DurationTracker::new(),
            streaming_latency: DurationTracker::new(),
        }
    }

    pub fn record_online_write(&self) {
        self.online_writes.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_write_duration(&self, duration: Duration) {
        self.write_latency.record(duration);
    }

    pub fn record_online_read(&self, entity_count: usize, duration_ms: u64) {
        self.online_reads
            .fetch_add(entity_count as u64, Ordering::Relaxed);
        self.read_latency.record(Duration::from_millis(duration_ms));
    }

    pub fn record_ingested(&self, count: usize) {
        self.records_ingested
            .fetch_add(count as u64, Ordering::Relaxed);
    }

    pub fn record_batch_ingested(&self, duration_ms: u64) {
        self.batches_ingested.fetch_add(1, Ordering::Relaxed);
        self.batch_latency
            .record(Duration::from_millis(duration_ms));
    }

    pub fn record_cache_hit(&self) {
        self.cache_hits.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_miss(&self) {
        self.cache_misses.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_window_emitted(&self, count: usize) {
        self.window_emits.fetch_add(count as u64, Ordering::Relaxed);
    }

    pub fn record_streaming_duration(&self, duration: Duration) {
        self.streaming_latency.record(duration);
    }

    pub fn record_drift_alert(&self) {
        self.drift_alerts.fetch_add(1, Ordering::Relaxed);
    }

    /// Captures a complete metrics snapshot for reporting and telemetry.
    pub fn snapshot(&self) -> FeatureMetricsSnapshot {
        let hits = self.cache_hits.load(Ordering::Relaxed);
        let misses = self.cache_misses.load(Ordering::Relaxed);
        let total_cache_lookups = hits + misses;
        let cache_hit_rate = if total_cache_lookups == 0 {
            0.0
        } else {
            hits as f64 / total_cache_lookups as f64
        };

        FeatureMetricsSnapshot {
            uptime_seconds: self.start_time.elapsed().as_secs(),
            online_reads: self.online_reads.load(Ordering::Relaxed),
            online_writes: self.online_writes.load(Ordering::Relaxed),
            records_ingested: self.records_ingested.load(Ordering::Relaxed),
            batches_ingested: self.batches_ingested.load(Ordering::Relaxed),
            cache_hits: hits,
            cache_misses: misses,
            cache_hit_rate,
            window_emits: self.window_emits.load(Ordering::Relaxed),
            drift_alerts: self.drift_alerts.load(Ordering::Relaxed),
            read_latency: self.read_latency.summary(),
            write_latency: self.write_latency.summary(),
            batch_latency: self.batch_latency.summary(),
            streaming_latency: self.streaming_latency.summary(),
        }
    }
}

/// Immutable snapshot summary of all feature store metrics.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FeatureMetricsSnapshot {
    pub uptime_seconds: u64,
    pub online_reads: u64,
    pub online_writes: u64,
    pub records_ingested: u64,
    pub batches_ingested: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_hit_rate: f64,
    pub window_emits: u64,
    pub drift_alerts: u64,
    pub read_latency: LatencySummary,
    pub write_latency: LatencySummary,
    pub batch_latency: LatencySummary,
    pub streaming_latency: LatencySummary,
}
