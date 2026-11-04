//! # Real-Time Streaming Feature Extraction Pipeline
//!
//! Provides:
//! - Windowed state management: Tumbling, Sliding, and Session windows.
//! - Event-time processing with watermarks and late data handling.
//! - Parallel streaming aggregations using Welford accumulators and distinct trackers.
//! - Automated emission and flush of materialized `FeatureRecord` batches.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::error::Result;
use crate::feature_store::types::{
    AggregationFunction, EntityId, ExtractorSpec, FeatureName, FeatureRecord,
    FeatureStreamPipeline, FeatureValue, FeatureViewId, PipelineConfig, StreamEvent,
    StreamingAccumulator, WindowType,
};

/// Internal key identifying an active window instance for an entity and feature.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct WindowKey {
    entity_id: EntityId,
    feature_name: FeatureName,
    window_start: i64,
    window_end: i64,
}

/// Active window aggregation state.
#[derive(Debug, Clone)]
struct WindowState {
    accumulator: StreamingAccumulator,
    distinct_set: HashSet<String>,
    last_event_time: i64,
}

impl WindowState {
    fn new(event_time: i64) -> Self {
        Self {
            accumulator: StreamingAccumulator::new(),
            distinct_set: HashSet::new(),
            last_event_time: event_time,
        }
    }

    fn update(&mut self, val: &FeatureValue) {
        if let Some(num) = val.to_f64() {
            self.accumulator.update(num);
        }
        match val {
            FeatureValue::String(s) => {
                self.distinct_set.insert(s.clone());
            }
            FeatureValue::Int32(i) => {
                self.distinct_set.insert(i.to_string());
            }
            FeatureValue::Int64(i) => {
                self.distinct_set.insert(i.to_string());
            }
            _ => {}
        }
    }

    fn compute(&self, agg: AggregationFunction) -> FeatureValue {
        if agg == AggregationFunction::DistinctCount && !self.distinct_set.is_empty() {
            return FeatureValue::Int64(self.distinct_set.len() as i64);
        }

        match self.accumulator.compute(agg) {
            Some(v) => match agg {
                AggregationFunction::Count => FeatureValue::Int64(v as i64),
                AggregationFunction::DistinctCount => FeatureValue::Int64(v as i64),
                _ => FeatureValue::Float64(v),
            },
            None => FeatureValue::Null,
        }
    }
}

/// Active session tracking for session windows.
#[derive(Debug, Clone)]
struct SessionState {
    entity_id: EntityId,
    feature_name: FeatureName,
    session_start: i64,
    session_end: i64,
    state: WindowState,
}

/// Production-ready streaming feature extraction pipeline.
pub struct StreamingPipeline {
    config: PipelineConfig,
    view_id: FeatureViewId,
    extractors: Vec<ExtractorSpec>,
    active_windows: BTreeMap<WindowKey, WindowState>,
    active_sessions: HashMap<(EntityId, FeatureName), SessionState>,
    max_event_time: i64,
    watermark: i64,
    processed_count: u64,
    late_dropped_count: u64,
}

impl StreamingPipeline {
    /// Creates a new streaming pipeline for a given feature view.
    pub fn new(view_id: impl Into<FeatureViewId>, config: PipelineConfig) -> Self {
        Self {
            view_id: view_id.into(),
            config,
            extractors: Vec::new(),
            active_windows: BTreeMap::new(),
            active_sessions: HashMap::new(),
            max_event_time: 0,
            watermark: 0,
            processed_count: 0,
            late_dropped_count: 0,
        }
    }

    /// Adds an extraction rule to the pipeline.
    pub fn with_extractor(mut self, extractor: ExtractorSpec) -> Self {
        self.extractors.push(extractor);
        self
    }

    /// Registers an extraction rule.
    pub fn add_extractor(&mut self, extractor: ExtractorSpec) {
        self.extractors.push(extractor);
    }

    /// Current watermark timestamp in epoch milliseconds.
    pub fn current_watermark(&self) -> i64 {
        self.watermark
    }

    /// Total count of successfully processed events.
    pub fn processed_events(&self) -> u64 {
        self.processed_count
    }

    /// Total count of late events dropped past watermark.
    pub fn dropped_events(&self) -> u64 {
        self.late_dropped_count
    }

    /// Internal helper: updates watermark based on event timestamp.
    fn advance_watermark(&mut self, event_time: i64) {
        if event_time > self.max_event_time {
            self.max_event_time = event_time;
            let delay = self.config.watermark_delay_millis as i64;
            self.watermark = (self.max_event_time - delay).max(0);
        }
    }

    /// Collects and materializes windows that have closed before the current watermark.
    fn collect_closed_windows(&mut self) -> Vec<FeatureRecord> {
        let watermark = self.watermark;
        let mut closed_keys = Vec::new();

        for key in self.active_windows.keys() {
            if key.window_end <= watermark {
                closed_keys.push(key.clone());
            }
        }

        // Group closed feature values by (entity_id, window_end)
        let mut grouped: HashMap<(EntityId, i64), HashMap<FeatureName, FeatureValue>> =
            HashMap::new();

        for key in closed_keys {
            if let Some(state) = self.active_windows.remove(&key) {
                // Find matching extractor to get aggregation func
                if let Some(ext) = self
                    .extractors
                    .iter()
                    .find(|e| e.feature_name == key.feature_name)
                {
                    let val = state.compute(ext.aggregation);
                    grouped
                        .entry((key.entity_id, key.window_end))
                        .or_default()
                        .insert(key.feature_name, val);
                }
            }
        }

        let mut records = Vec::with_capacity(grouped.len());
        for ((entity_id, end_time), features) in grouped {
            let mut record = FeatureRecord::new(self.view_id.clone(), entity_id, end_time);
            for (fname, fval) in features {
                record = record.with_feature(fname, fval);
            }
            records.push(record);
        }

        records
    }
}

impl FeatureStreamPipeline for StreamingPipeline {
    fn process_event(&mut self, event: StreamEvent) -> Result<Vec<FeatureRecord>> {
        // Late data check
        if self.watermark > 0 && event.timestamp_millis < self.watermark {
            self.late_dropped_count += 1;
            return Ok(Vec::new());
        }

        self.advance_watermark(event.timestamp_millis);
        self.processed_count += 1;

        for ext in &self.extractors {
            let raw_val = match event.fields.get(&ext.source_field) {
                Some(v) => v,
                None => continue,
            };

            // Optional filter condition check
            if let Some(ref filter) = ext.filter_condition {
                if let Some(FeatureValue::String(s)) = event.fields.get(filter) {
                    if s.is_empty() {
                        continue;
                    }
                }
            }

            match ext.window {
                WindowType::Tumbling { duration_millis } => {
                    let dur = duration_millis as i64;
                    let w_start = (event.timestamp_millis / dur) * dur;
                    let w_end = w_start + dur;
                    let key = WindowKey {
                        entity_id: event.entity_id.clone(),
                        feature_name: ext.feature_name.clone(),
                        window_start: w_start,
                        window_end: w_end,
                    };

                    let entry = self
                        .active_windows
                        .entry(key)
                        .or_insert_with(|| WindowState::new(event.timestamp_millis));
                    entry.last_event_time = event.timestamp_millis;
                    entry.update(raw_val);
                }
                WindowType::Sliding {
                    duration_millis,
                    slide_millis,
                } => {
                    let dur = duration_millis as i64;
                    let slide = slide_millis as i64;
                    let first_win_start = ((event.timestamp_millis - dur + slide) / slide) * slide;
                    let mut cur_start = first_win_start.max(0);

                    while cur_start <= event.timestamp_millis {
                        let cur_end = cur_start + dur;
                        if event.timestamp_millis >= cur_start && event.timestamp_millis < cur_end {
                            let key = WindowKey {
                                entity_id: event.entity_id.clone(),
                                feature_name: ext.feature_name.clone(),
                                window_start: cur_start,
                                window_end: cur_end,
                            };
                            let entry = self
                                .active_windows
                                .entry(key)
                                .or_insert_with(|| WindowState::new(event.timestamp_millis));
                            entry.last_event_time = event.timestamp_millis;
                            entry.update(raw_val);
                        }
                        cur_start += slide;
                    }
                }
                WindowType::Session {
                    inactivity_gap_millis,
                } => {
                    let gap = inactivity_gap_millis as i64;
                    let session_key = (event.entity_id.clone(), ext.feature_name.clone());

                    if let Some(session) = self.active_sessions.get_mut(&session_key) {
                        if event.timestamp_millis - session.session_end <= gap {
                            session.session_end = event.timestamp_millis.max(session.session_end);
                            session.state.update(raw_val);
                        } else {
                            // Close existing session and start a new one
                            let closed_key = WindowKey {
                                entity_id: session.entity_id.clone(),
                                feature_name: session.feature_name.clone(),
                                window_start: session.session_start,
                                window_end: session.session_end,
                            };
                            let mut win_state = WindowState::new(session.session_end);
                            win_state.accumulator = session.state.accumulator.clone();
                            win_state.distinct_set = session.state.distinct_set.clone();
                            self.active_windows.insert(closed_key, win_state);

                            *session = SessionState {
                                entity_id: event.entity_id.clone(),
                                feature_name: ext.feature_name.clone(),
                                session_start: event.timestamp_millis,
                                session_end: event.timestamp_millis,
                                state: {
                                    let mut s = WindowState::new(event.timestamp_millis);
                                    s.update(raw_val);
                                    s
                                },
                            };
                        }
                    } else {
                        let mut state = WindowState::new(event.timestamp_millis);
                        state.update(raw_val);
                        self.active_sessions.insert(
                            session_key,
                            SessionState {
                                entity_id: event.entity_id.clone(),
                                feature_name: ext.feature_name.clone(),
                                session_start: event.timestamp_millis,
                                session_end: event.timestamp_millis,
                                state,
                            },
                        );
                    }
                }
            }
        }

        let closed = self.collect_closed_windows();
        Ok(closed)
    }

    fn flush(&mut self) -> Result<Vec<FeatureRecord>> {
        // Force flush all active sessions into active windows
        for (_, session) in self.active_sessions.drain() {
            let key = WindowKey {
                entity_id: session.entity_id,
                feature_name: session.feature_name,
                window_start: session.session_start,
                window_end: session.session_end,
            };
            self.active_windows.insert(key, session.state);
        }

        // Force advance watermark past all open windows
        let max_end = self
            .active_windows
            .keys()
            .map(|k| k.window_end)
            .max()
            .unwrap_or(0);
        self.watermark = max_end + 1;

        let records = self.collect_closed_windows();
        Ok(records)
    }
}
