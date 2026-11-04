//! # Domain Models and Type Annotations for Feature Store and Columnar Engine
//!
//! Provides type-safe domain models for:
//! - Feature definitions, data types, values, schemas, and feature views.
//! - Real-time streaming feature extraction pipelines, sliding/tumbling windows, and stateful accumulators.
//! - Columnar and Parquet-compatible storage abstractions, schemas, chunk metadata, and row groups.
//! - Online low-latency serving and offline historical point-in-time time-travel query contracts.
//! - Storage namespace keys and LSM indexing invariants.

use std::collections::HashMap;
use std::fmt;
use std::ops::Deref;

use serde::{Deserialize, Serialize};

use crate::error::{FlashStoreError, Result};

// ============================================================================
// Strongly-Typed Identifiers
// ============================================================================

/// Strongly-typed identifier for an entity instance (e.g. `user_1001`, `device_42`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct EntityId(String);

impl EntityId {
    /// Creates a new `EntityId`.
    #[inline]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns a string slice of the ID.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Deref for EntityId {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for EntityId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for EntityId {
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for EntityId {
    #[inline]
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// Strongly-typed identifier for a logical feature view or group.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FeatureViewId(String);

impl FeatureViewId {
    /// Creates a new `FeatureViewId`.
    #[inline]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns a string slice of the ID.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for FeatureViewId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Deref for FeatureViewId {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for FeatureViewId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for FeatureViewId {
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for FeatureViewId {
    #[inline]
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// Strongly-typed identifier for an individual feature column name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FeatureName(String);

impl FeatureName {
    /// Creates a new `FeatureName`.
    #[inline]
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// Returns a string slice of the feature name.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for FeatureName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Deref for FeatureName {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for FeatureName {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for FeatureName {
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for FeatureName {
    #[inline]
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

/// Strongly-typed identifier for a streaming feature extraction pipeline.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PipelineId(String);

impl PipelineId {
    /// Creates a new `PipelineId`.
    #[inline]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns a string slice of the ID.
    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PipelineId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Deref for PipelineId {
    type Target = str;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<str> for PipelineId {
    #[inline]
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl From<&str> for PipelineId {
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for PipelineId {
    #[inline]
    fn from(s: String) -> Self {
        Self::new(s)
    }
}

// ============================================================================
// Feature Data Types & Feature Values
// ============================================================================

/// Primitive and complex data types supported by the feature store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FeatureDataType {
    /// 1-bit boolean flag.
    Boolean,
    /// 32-bit signed integer.
    Int32,
    /// 64-bit signed integer.
    Int64,
    /// 32-bit IEEE-754 floating point.
    Float32,
    /// 64-bit IEEE-754 floating point.
    Float64,
    /// UTF-8 encoded string.
    String,
    /// Arbitrary binary blob.
    Bytes,
    /// Microsecond epoch timestamp.
    Timestamp,
    /// Dense float vector (e.g. embeddings).
    FloatArray,
    /// Variable length list of 64-bit signed integers.
    Int64Array,
    /// Variable length list of strings.
    StringArray,
}

impl fmt::Display for FeatureDataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boolean => write!(f, "BOOLEAN"),
            Self::Int32 => write!(f, "INT32"),
            Self::Int64 => write!(f, "INT64"),
            Self::Float32 => write!(f, "FLOAT32"),
            Self::Float64 => write!(f, "FLOAT64"),
            Self::String => write!(f, "STRING"),
            Self::Bytes => write!(f, "BYTES"),
            Self::Timestamp => write!(f, "TIMESTAMP"),
            Self::FloatArray => write!(f, "FLOAT_ARRAY"),
            Self::Int64Array => write!(f, "INT64_ARRAY"),
            Self::StringArray => write!(f, "STRING_ARRAY"),
        }
    }
}

/// Dynamic, strongly-typed feature value representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FeatureValue {
    /// Null or missing value.
    Null,
    /// Boolean flag.
    Boolean(bool),
    /// 32-bit signed integer.
    Int32(i32),
    /// 64-bit signed integer.
    Int64(i64),
    /// 32-bit float.
    Float32(f32),
    /// 64-bit float.
    Float64(f64),
    /// UTF-8 string.
    String(String),
    /// Raw byte buffer.
    Bytes(Vec<u8>),
    /// Epoch timestamp in microseconds.
    Timestamp(i64),
    /// Dense float array for vector/embedding features.
    FloatArray(Vec<f32>),
    /// Array of 64-bit integers.
    Int64Array(Vec<i64>),
    /// Array of strings.
    StringArray(Vec<String>),
}

impl FeatureValue {
    /// Returns the corresponding `FeatureDataType` for this value, or `None` if null.
    pub fn data_type(&self) -> Option<FeatureDataType> {
        match self {
            Self::Null => None,
            Self::Boolean(_) => Some(FeatureDataType::Boolean),
            Self::Int32(_) => Some(FeatureDataType::Int32),
            Self::Int64(_) => Some(FeatureDataType::Int64),
            Self::Float32(_) => Some(FeatureDataType::Float32),
            Self::Float64(_) => Some(FeatureDataType::Float64),
            Self::String(_) => Some(FeatureDataType::String),
            Self::Bytes(_) => Some(FeatureDataType::Bytes),
            Self::Timestamp(_) => Some(FeatureDataType::Timestamp),
            Self::FloatArray(_) => Some(FeatureDataType::FloatArray),
            Self::Int64Array(_) => Some(FeatureDataType::Int64Array),
            Self::StringArray(_) => Some(FeatureDataType::StringArray),
        }
    }

    /// Checks if this value is null.
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Extracts boolean if applicable.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Boolean(b) => Some(*b),
            _ => None,
        }
    }

    /// Extracts 64-bit integer if applicable.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int64(i) => Some(*i),
            Self::Int32(i) => Some(*i as i64),
            Self::Timestamp(ts) => Some(*ts),
            _ => None,
        }
    }

    /// Extracts 64-bit float if applicable.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float64(f) => Some(*f),
            Self::Float32(f) => Some(*f as f64),
            Self::Int32(i) => Some(*i as f64),
            Self::Int64(i) => Some(*i as f64),
            _ => None,
        }
    }

    /// Extracts string reference if applicable.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts byte slice if applicable.
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            Self::String(s) => Some(s.as_bytes()),
            _ => None,
        }
    }

    /// Extracts float array slice if applicable.
    pub fn as_float_array(&self) -> Option<&[f32]> {
        match self {
            Self::FloatArray(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }

    /// Casts any numeric value to `f64` for numerical aggregation.
    pub fn to_f64(&self) -> Option<f64> {
        match self {
            Self::Float64(f) => Some(*f),
            Self::Float32(f) => Some(*f as f64),
            Self::Int64(i) => Some(*i as f64),
            Self::Int32(i) => Some(*i as f64),
            Self::Boolean(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }
}

impl fmt::Display for FeatureValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null"),
            Self::Boolean(b) => write!(f, "{}", b),
            Self::Int32(i) => write!(f, "{}", i),
            Self::Int64(i) => write!(f, "{}", i),
            Self::Float32(fl) => write!(f, "{:.4}", fl),
            Self::Float64(fl) => write!(f, "{:.6}", fl),
            Self::String(s) => write!(f, "\"{}\"", s),
            Self::Bytes(b) => write!(f, "<bytes len={}>", b.len()),
            Self::Timestamp(ts) => write!(f, "ts:{}", ts),
            Self::FloatArray(arr) => write!(f, "<f32[{}]>", arr.len()),
            Self::Int64Array(arr) => write!(f, "<i64[{}]>", arr.len()),
            Self::StringArray(arr) => write!(f, "<str[{}]>", arr.len()),
        }
    }
}

impl From<bool> for FeatureValue {
    fn from(v: bool) -> Self {
        Self::Boolean(v)
    }
}

impl From<i32> for FeatureValue {
    fn from(v: i32) -> Self {
        Self::Int32(v)
    }
}

impl From<i64> for FeatureValue {
    fn from(v: i64) -> Self {
        Self::Int64(v)
    }
}

impl From<f32> for FeatureValue {
    fn from(v: f32) -> Self {
        Self::Float32(v)
    }
}

impl From<f64> for FeatureValue {
    fn from(v: f64) -> Self {
        Self::Float64(v)
    }
}

impl From<&str> for FeatureValue {
    fn from(v: &str) -> Self {
        Self::String(v.to_string())
    }
}

impl From<String> for FeatureValue {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl From<Vec<u8>> for FeatureValue {
    fn from(v: Vec<u8>) -> Self {
        Self::Bytes(v)
    }
}

impl From<Vec<f32>> for FeatureValue {
    fn from(v: Vec<f32>) -> Self {
        Self::FloatArray(v)
    }
}

// ============================================================================
// Feature Schemas & Feature View Definitions
// ============================================================================

/// Schema specification for an individual feature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureSchema {
    /// Unique feature name within its view.
    pub name: FeatureName,
    /// Physical/logical data type of the feature.
    pub data_type: FeatureDataType,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Optional default fallback value.
    pub default_value: Option<FeatureValue>,
    /// Arbitrary user-defined tags/labels.
    pub tags: HashMap<String, String>,
    /// Whether this feature is nullable.
    pub is_nullable: bool,
}

impl FeatureSchema {
    /// Creates a new `FeatureSchema`.
    pub fn new(name: impl Into<FeatureName>, data_type: FeatureDataType) -> Self {
        Self {
            name: name.into(),
            data_type,
            description: None,
            default_value: None,
            tags: HashMap::new(),
            is_nullable: true,
        }
    }

    /// Builder entry point.
    pub fn builder(
        name: impl Into<FeatureName>,
        data_type: FeatureDataType,
    ) -> FeatureSchemaBuilder {
        FeatureSchemaBuilder::new(name, data_type)
    }

    /// Validates whether a given `FeatureValue` conforms to this schema.
    pub fn validate(&self, value: &FeatureValue) -> Result<()> {
        if value.is_null() {
            if self.is_nullable {
                return Ok(());
            } else {
                return Err(FlashStoreError::FeatureStore(format!(
                    "Feature '{}' is not nullable, but received null",
                    self.name
                )));
            }
        }

        if let Some(actual_type) = value.data_type() {
            if actual_type != self.data_type {
                return Err(FlashStoreError::FeatureStore(format!(
                    "Feature '{}' type mismatch: expected {:?}, got {:?}",
                    self.name, self.data_type, actual_type
                )));
            }
        }
        Ok(())
    }
}

/// Builder for constructing `FeatureSchema`.
#[derive(Debug, Clone)]
pub struct FeatureSchemaBuilder {
    schema: FeatureSchema,
}

impl FeatureSchemaBuilder {
    /// Creates a new builder.
    pub fn new(name: impl Into<FeatureName>, data_type: FeatureDataType) -> Self {
        Self {
            schema: FeatureSchema::new(name, data_type),
        }
    }

    /// Sets feature description.
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.schema.description = Some(desc.into());
        self
    }

    /// Sets default value.
    pub fn default_value(mut self, val: FeatureValue) -> Self {
        self.schema.default_value = Some(val);
        self
    }

    /// Sets nullability.
    pub fn nullable(mut self, nullable: bool) -> Self {
        self.schema.is_nullable = nullable;
        self
    }

    /// Adds a metadata tag.
    pub fn tag(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.schema.tags.insert(key.into(), val.into());
        self
    }

    /// Builds the `FeatureSchema`.
    pub fn build(self) -> FeatureSchema {
        self.schema
    }
}

/// Logical grouping of features sharing an entity key and lifecycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureViewDefinition {
    /// Unique name of the feature view.
    pub id: FeatureViewId,
    /// Name of the primary entity identifier (e.g., "user_id").
    pub entity_key: String,
    /// List of feature schemas in this view.
    pub features: Vec<FeatureSchema>,
    /// Optional Time-To-Live in seconds for online caching.
    pub ttl_seconds: Option<u64>,
    /// Optional view description.
    pub description: Option<String>,
    /// Key-value metadata tags.
    pub tags: HashMap<String, String>,
}

impl FeatureViewDefinition {
    /// Creates a new `FeatureViewDefinition`.
    pub fn new(id: impl Into<FeatureViewId>, entity_key: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            entity_key: entity_key.into(),
            features: Vec::new(),
            ttl_seconds: None,
            description: None,
            tags: HashMap::new(),
        }
    }

    /// Builder entry point.
    pub fn builder(
        id: impl Into<FeatureViewId>,
        entity_key: impl Into<String>,
    ) -> FeatureViewBuilder {
        FeatureViewBuilder::new(id, entity_key)
    }

    /// Finds a feature schema by name.
    pub fn get_feature(&self, name: &str) -> Option<&FeatureSchema> {
        self.features.iter().find(|f| f.name.as_str() == name)
    }

    /// Validates all features in a record against this view schema.
    pub fn validate_record(&self, record: &FeatureRecord) -> Result<()> {
        if record.view_id != self.id {
            return Err(FlashStoreError::FeatureStore(format!(
                "Record view ID mismatch: expected '{}', got '{}'",
                self.id, record.view_id
            )));
        }

        for (name, val) in &record.values {
            if let Some(schema) = self.get_feature(name.as_str()) {
                schema.validate(val)?;
            } else {
                return Err(FlashStoreError::FeatureStore(format!(
                    "Unknown feature '{}' for view '{}'",
                    name, self.id
                )));
            }
        }
        Ok(())
    }
}

/// Builder for constructing `FeatureViewDefinition`.
#[derive(Debug, Clone)]
pub struct FeatureViewBuilder {
    view: FeatureViewDefinition,
}

impl FeatureViewBuilder {
    /// Creates a new builder.
    pub fn new(id: impl Into<FeatureViewId>, entity_key: impl Into<String>) -> Self {
        Self {
            view: FeatureViewDefinition::new(id, entity_key),
        }
    }

    /// Adds a feature schema to the view.
    pub fn feature(mut self, schema: FeatureSchema) -> Self {
        self.view.features.push(schema);
        self
    }

    /// Sets the online cache TTL in seconds.
    pub fn ttl_seconds(mut self, ttl: u64) -> Self {
        self.view.ttl_seconds = Some(ttl);
        self
    }

    /// Sets description.
    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.view.description = Some(desc.into());
        self
    }

    /// Adds a metadata tag.
    pub fn tag(mut self, key: impl Into<String>, val: impl Into<String>) -> Self {
        self.view.tags.insert(key.into(), val.into());
        self
    }

    /// Finalizes and returns the `FeatureViewDefinition`.
    pub fn build(self) -> FeatureViewDefinition {
        self.view
    }
}

// ============================================================================
// Feature Records & Batches
// ============================================================================

/// Point-in-time materialized feature values for a specific entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureRecord {
    /// The target feature view ID.
    pub view_id: FeatureViewId,
    /// The entity identifier this record belongs to.
    pub entity_id: EntityId,
    /// Event timestamp in epoch milliseconds.
    pub timestamp_millis: i64,
    /// Map of feature name to typed feature value.
    pub values: HashMap<FeatureName, FeatureValue>,
}

impl FeatureRecord {
    /// Creates a new empty `FeatureRecord`.
    pub fn new(
        view_id: impl Into<FeatureViewId>,
        entity_id: impl Into<EntityId>,
        timestamp_millis: i64,
    ) -> Self {
        Self {
            view_id: view_id.into(),
            entity_id: entity_id.into(),
            timestamp_millis,
            values: HashMap::new(),
        }
    }

    /// Adds a feature value to this record (builder style).
    pub fn with_feature(
        mut self,
        name: impl Into<FeatureName>,
        value: impl Into<FeatureValue>,
    ) -> Self {
        self.values.insert(name.into(), value.into());
        self
    }

    /// Retrieves a reference to a feature value if present.
    pub fn get(&self, name: &str) -> Option<&FeatureValue> {
        self.values.get(&FeatureName::new(name))
    }

    /// Serializes this record to binary using bincode.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        bincode::serialize(self).map_err(FlashStoreError::BincodeError)
    }

    /// Deserializes a record from binary bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        bincode::deserialize(bytes).map_err(FlashStoreError::BincodeError)
    }
}

/// Collection of feature records belonging to the same view.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FeatureBatch {
    /// Optional view identifier.
    pub view_id: Option<FeatureViewId>,
    /// Ordered records.
    pub records: Vec<FeatureRecord>,
}

impl FeatureBatch {
    /// Creates a new empty batch.
    pub fn new(view_id: Option<FeatureViewId>) -> Self {
        Self {
            view_id,
            records: Vec::new(),
        }
    }

    /// Adds a record to the batch.
    pub fn push(&mut self, record: FeatureRecord) {
        if self.view_id.is_none() {
            self.view_id = Some(record.view_id.clone());
        }
        self.records.push(record);
    }

    /// Number of records in the batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Whether the batch is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

// ============================================================================
// Real-Time Streaming Feature Extraction Pipeline Types
// ============================================================================

/// Ingested raw streaming event carrying arbitrary payload fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamEvent {
    /// Unique event identifier.
    pub event_id: String,
    /// Event category or topic name.
    pub event_type: String,
    /// Entity ID associated with this event.
    pub entity_id: EntityId,
    /// Event arrival or generation epoch timestamp in milliseconds.
    pub timestamp_millis: i64,
    /// Arbitrary payload fields.
    pub fields: HashMap<String, FeatureValue>,
}

impl StreamEvent {
    /// Creates a new `StreamEvent`.
    pub fn new(
        event_id: impl Into<String>,
        event_type: impl Into<String>,
        entity_id: impl Into<EntityId>,
        timestamp_millis: i64,
    ) -> Self {
        Self {
            event_id: event_id.into(),
            event_type: event_type.into(),
            entity_id: entity_id.into(),
            timestamp_millis,
            fields: HashMap::new(),
        }
    }

    /// Inserts a field into the event payload.
    pub fn with_field(mut self, key: impl Into<String>, value: impl Into<FeatureValue>) -> Self {
        self.fields.insert(key.into(), value.into());
        self
    }
}

/// Time-windowing specification for streaming feature extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowType {
    /// Fixed-size non-overlapping tumbling window.
    Tumbling {
        /// Window duration in milliseconds.
        duration_millis: u64,
    },
    /// Overlapping sliding window.
    Sliding {
        /// Total window span in milliseconds.
        duration_millis: u64,
        /// Step/hop interval in milliseconds.
        slide_millis: u64,
    },
    /// Inactivity-gap session window.
    Session {
        /// Max inactivity duration before closing session in milliseconds.
        inactivity_gap_millis: u64,
    },
}

/// Streaming aggregation function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AggregationFunction {
    /// Total count of matching occurrences.
    Count,
    /// Sum of numeric field values.
    Sum,
    /// Arithmetic mean.
    Mean,
    /// Minimum value.
    Min,
    /// Maximum value.
    Max,
    /// Sample variance (Welford algorithm).
    Variance,
    /// Standard deviation.
    StdDev,
    /// Earliest observed value in window.
    First,
    /// Latest observed value in window.
    Last,
    /// Approximate or exact distinct count.
    DistinctCount,
}

impl fmt::Display for AggregationFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count => write!(f, "COUNT"),
            Self::Sum => write!(f, "SUM"),
            Self::Mean => write!(f, "MEAN"),
            Self::Min => write!(f, "MIN"),
            Self::Max => write!(f, "MAX"),
            Self::Variance => write!(f, "VARIANCE"),
            Self::StdDev => write!(f, "STDDEV"),
            Self::First => write!(f, "FIRST"),
            Self::Last => write!(f, "LAST"),
            Self::DistinctCount => write!(f, "DISTINCT_COUNT"),
        }
    }
}

/// Single-pass streaming accumulator implementing Welford's algorithm for variance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamingAccumulator {
    /// Number of observations processed.
    pub count: u64,
    /// Cumulative sum.
    pub sum: f64,
    /// Running mean (M_1).
    pub mean: f64,
    /// Sum of squared differences from the mean (M_2).
    pub m2: f64,
    /// Minimum observed value.
    pub min: f64,
    /// Maximum observed value.
    pub max: f64,
    /// First seen numeric value.
    pub first: Option<f64>,
    /// Most recently seen numeric value.
    pub last: Option<f64>,
}

impl Default for StreamingAccumulator {
    fn default() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            first: None,
            last: None,
        }
    }
}

impl StreamingAccumulator {
    /// Creates a fresh accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ingests a new numeric observation into the accumulator.
    pub fn update(&mut self, val: f64) {
        if self.count == 0 {
            self.first = Some(val);
        }
        self.last = Some(val);

        self.count += 1;
        self.sum += val;

        // Welford's algorithm for online mean and variance
        let delta = val - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = val - self.mean;
        self.m2 += delta * delta2;

        if val < self.min {
            self.min = val;
        }
        if val > self.max {
            self.max = val;
        }
    }

    /// Computes the requested aggregation metric.
    pub fn compute(&self, func: AggregationFunction) -> Option<f64> {
        if self.count == 0 {
            return match func {
                AggregationFunction::Count => Some(0.0),
                _ => None,
            };
        }

        match func {
            AggregationFunction::Count => Some(self.count as f64),
            AggregationFunction::Sum => Some(self.sum),
            AggregationFunction::Mean => Some(self.mean),
            AggregationFunction::Min => Some(self.min),
            AggregationFunction::Max => Some(self.max),
            AggregationFunction::Variance => {
                if self.count > 1 {
                    Some(self.m2 / ((self.count - 1) as f64))
                } else {
                    Some(0.0)
                }
            }
            AggregationFunction::StdDev => {
                if self.count > 1 {
                    Some((self.m2 / ((self.count - 1) as f64)).sqrt())
                } else {
                    Some(0.0)
                }
            }
            AggregationFunction::First => self.first,
            AggregationFunction::Last => self.last,
            AggregationFunction::DistinctCount => Some(self.count as f64),
        }
    }

    /// Merges two accumulators (Chan et al. parallel algorithm).
    pub fn merge(&mut self, other: &StreamingAccumulator) {
        if other.count == 0 {
            return;
        }
        if self.count == 0 {
            *self = other.clone();
            return;
        }

        let new_count = self.count + other.count;
        let delta = other.mean - self.mean;
        let new_mean = self.mean + delta * (other.count as f64) / (new_count as f64);
        let new_m2 = self.m2
            + other.m2
            + delta * delta * (self.count as f64) * (other.count as f64) / (new_count as f64);

        self.count = new_count;
        self.sum += other.sum;
        self.mean = new_mean;
        self.m2 = new_m2;
        if other.min < self.min {
            self.min = other.min;
        }
        if other.max > self.max {
            self.max = other.max;
        }
        if self.first.is_none() {
            self.first = other.first;
        }
        if other.last.is_some() {
            self.last = other.last;
        }
    }
}

/// Feature extraction rule mapping stream payload fields to feature aggregations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractorSpec {
    /// Name of the produced feature.
    pub feature_name: FeatureName,
    /// Source field name from `StreamEvent.fields`.
    pub source_field: String,
    /// Aggregation function applied.
    pub aggregation: AggregationFunction,
    /// Window definition.
    pub window: WindowType,
    /// Optional filtering expression or key.
    pub filter_condition: Option<String>,
}

impl ExtractorSpec {
    /// Creates a new `ExtractorSpec`.
    pub fn new(
        feature_name: impl Into<FeatureName>,
        source_field: impl Into<String>,
        aggregation: AggregationFunction,
        window: WindowType,
    ) -> Self {
        Self {
            feature_name: feature_name.into(),
            source_field: source_field.into(),
            aggregation,
            window,
            filter_condition: None,
        }
    }
}

/// Configuration for streaming feature extraction pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Unique pipeline ID.
    pub id: PipelineId,
    /// Maximum allowed watermark out-of-order latency in milliseconds.
    pub watermark_delay_millis: u64,
    /// Batch buffer size before flushing to online/offline store.
    pub batch_size: usize,
    /// Max flush interval in milliseconds.
    pub flush_interval_millis: u64,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            id: PipelineId::new("default-streaming-pipeline"),
            watermark_delay_millis: 5000,
            batch_size: 1000,
            flush_interval_millis: 1000,
        }
    }
}

// ============================================================================
// Parquet & Columnar Storage Engine Types
// ============================================================================

/// Magic bytes identifying Parquet and FlashColumnar files: `PAR1`.
pub const PARQUET_MAGIC: [u8; 4] = *b"PAR1";

/// Physical column storage types following the Parquet columnar specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParquetPhysicalType {
    /// 1-bit boolean values packed into bit vectors.
    Boolean,
    /// 32-bit signed integers.
    Int32,
    /// 64-bit signed integers.
    Int64,
    /// 32-bit IEEE float.
    Float,
    /// 64-bit IEEE double.
    Double,
    /// Variable length byte array (strings, binary payloads).
    ByteArray,
    /// Fixed-size byte array (hashes, UUIDs).
    FixedLenByteArray(usize),
}

/// Logical types annotating Parquet physical column types.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParquetLogicalType {
    /// No logical annotation (raw physical representation).
    None,
    /// UTF-8 encoded text string.
    Utf8,
    /// Unix timestamp in milliseconds.
    TimestampMillis,
    /// Fixed-point decimal number.
    Decimal { precision: u8, scale: u8 },
    /// Nested list/array.
    List,
}

/// Column data encoding schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParquetEncoding {
    /// Standard uncompressed plain encoding.
    Plain,
    /// Run-Length Encoding and bit-packing.
    Rle,
    /// Bit-packed integers.
    BitPacked,
    /// Delta binary packed for monotonic sequences and timestamps.
    DeltaBinaryPacked,
    /// Dictionary-based encoding.
    Dictionary,
}

/// Column compression codec options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParquetCompression {
    /// Uncompressed raw bytes.
    Uncompressed,
    /// Snappy block compression.
    Snappy,
    /// Gzip / DEFLATE compression.
    Gzip,
    /// LZ4 frame compression.
    Lz4,
    /// Zstandard compression.
    Zstd,
}

/// Column schema descriptor specifying physical, logical, and repetition attributes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnDescriptor {
    /// Column identifier.
    pub name: String,
    /// Physical storage type.
    pub physical_type: ParquetPhysicalType,
    /// Optional logical semantic type.
    pub logical_type: ParquetLogicalType,
    /// Maximum definition level (0 for required columns, >0 for nullable).
    pub max_def_level: i16,
    /// Maximum repetition level (0 for scalar columns, >0 for lists).
    pub max_rep_level: i16,
}

impl ColumnDescriptor {
    /// Creates a required column descriptor.
    pub fn required(name: impl Into<String>, physical_type: ParquetPhysicalType) -> Self {
        Self {
            name: name.into(),
            physical_type,
            logical_type: ParquetLogicalType::None,
            max_def_level: 0,
            max_rep_level: 0,
        }
    }

    /// Creates an optional (nullable) column descriptor.
    pub fn optional(name: impl Into<String>, physical_type: ParquetPhysicalType) -> Self {
        Self {
            name: name.into(),
            physical_type,
            logical_type: ParquetLogicalType::None,
            max_def_level: 1,
            max_rep_level: 0,
        }
    }

    /// Attaches a logical type annotation.
    pub fn with_logical(mut self, logical: ParquetLogicalType) -> Self {
        self.logical_type = logical;
        self
    }
}

/// Metadata describing a single column chunk within a row group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnChunkMetadata {
    /// Target column name.
    pub column_name: String,
    /// Physical type.
    pub physical_type: ParquetPhysicalType,
    /// Compression codec applied to data pages.
    pub compression: ParquetCompression,
    /// Encoding applied to data values.
    pub encodings: Vec<ParquetEncoding>,
    /// Total number of values stored in the chunk.
    pub num_values: u64,
    /// Total uncompressed byte size.
    pub total_uncompressed_size: u64,
    /// Total compressed byte size on disk.
    pub total_compressed_size: u64,
    /// Byte offset of the first data page in the file.
    pub data_page_offset: u64,
    /// Byte offset of the dictionary page, if present.
    pub dictionary_page_offset: Option<u64>,
    /// Count of null values in chunk.
    pub null_count: u64,
    /// Minimum observed value for predicate pushdown.
    pub min_value: Option<FeatureValue>,
    /// Maximum observed value for predicate pushdown.
    pub max_value: Option<FeatureValue>,
}

/// An individual chunk of columnar data for a single column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnChunk {
    /// Chunk header metadata.
    pub metadata: ColumnChunkMetadata,
    /// Encoded data page bytes.
    pub data: Vec<u8>,
    /// Optional in-memory typed values for non-serialized representation.
    pub values: Option<Vec<FeatureValue>>,
}

/// Metadata describing a row group spanning all columns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RowGroupMetadata {
    /// Number of rows in this group.
    pub num_rows: u64,
    /// Total uncompressed byte size across all column chunks.
    pub total_byte_size: u64,
    /// Per-column chunk metadata.
    pub columns: Vec<ColumnChunkMetadata>,
}

/// A horizontal partition of rows containing columnar data chunks for each column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RowGroup {
    /// Row group summary metadata.
    pub metadata: RowGroupMetadata,
    /// Column chunks belonging to this row group.
    pub columns: Vec<ColumnChunk>,
}

impl RowGroup {
    /// Creates a new `RowGroup`.
    pub fn new(num_rows: u64, columns: Vec<ColumnChunk>) -> Self {
        let total_byte_size = columns
            .iter()
            .map(|c| c.metadata.total_uncompressed_size)
            .sum();
        let column_metadata = columns.iter().map(|c| c.metadata.clone()).collect();

        Self {
            metadata: RowGroupMetadata {
                num_rows,
                total_byte_size,
                columns: column_metadata,
            },
            columns,
        }
    }

    /// Finds a column chunk by column name.
    pub fn get_column(&self, name: &str) -> Option<&ColumnChunk> {
        self.columns
            .iter()
            .find(|c| c.metadata.column_name.as_str() == name)
    }
}

/// Parquet file schema definition consisting of column descriptors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParquetSchema {
    /// Root schema name.
    pub name: String,
    /// Ordered list of columns.
    pub columns: Vec<ColumnDescriptor>,
}

impl ParquetSchema {
    /// Creates a new schema.
    pub fn new(name: impl Into<String>, columns: Vec<ColumnDescriptor>) -> Self {
        Self {
            name: name.into(),
            columns,
        }
    }

    /// Number of columns in schema.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Finds column descriptor by name.
    pub fn get_column(&self, name: &str) -> Option<&ColumnDescriptor> {
        self.columns.iter().find(|c| c.name == name)
    }
}

/// File-level metadata stored in the Parquet footer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParquetFileMetadata {
    /// Parquet format version.
    pub version: i32,
    /// Table schema.
    pub schema: ParquetSchema,
    /// Total row count across all row groups.
    pub num_rows: u64,
    /// Row group metadata descriptors.
    pub row_groups: Vec<RowGroupMetadata>,
    /// User-defined key-value metadata.
    pub key_value_metadata: HashMap<String, String>,
    /// Tool or library creating this file.
    pub created_by: String,
}

// ============================================================================
// Online & Offline Serving Contracts
// ============================================================================

/// Request for point-in-time online feature values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineFeatureRequest {
    /// Target feature view.
    pub view_id: FeatureViewId,
    /// Target entity keys to fetch features for.
    pub entity_keys: Vec<EntityId>,
    /// Subset of feature names to retrieve (empty means all features in view).
    pub feature_names: Vec<FeatureName>,
}

impl OnlineFeatureRequest {
    /// Creates a new request.
    pub fn new(view_id: impl Into<FeatureViewId>, entity_keys: Vec<EntityId>) -> Self {
        Self {
            view_id: view_id.into(),
            entity_keys,
            feature_names: Vec::new(),
        }
    }

    /// Restricts retrieved features to a specific list.
    pub fn with_features(mut self, features: Vec<FeatureName>) -> Self {
        self.feature_names = features;
        self
    }
}

/// Response returned by the online serving engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnlineFeatureResponse {
    /// Target view ID.
    pub view_id: FeatureViewId,
    /// Found feature records.
    pub records: Vec<FeatureRecord>,
    /// Entity keys that were not found or expired.
    pub missing_keys: Vec<EntityId>,
    /// Latency of the lookup in microseconds.
    pub latency_micros: u64,
}

/// Request for historical features used in training datasets (point-in-time join).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoricalFeatureRequest {
    /// Target feature view ID.
    pub view_id: FeatureViewId,
    /// Target entity keys.
    pub entity_keys: Vec<EntityId>,
    /// Feature names requested.
    pub feature_names: Vec<FeatureName>,
    /// Start of observation window (epoch millis).
    pub start_time_millis: i64,
    /// End of observation window (epoch millis).
    pub end_time_millis: i64,
    /// Optional point-in-time observation timestamps per entity (for AS-OF joins).
    pub as_of_timestamps: Option<Vec<i64>>,
}

/// Response containing historical row groups matching query filters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistoricalFeatureResponse {
    /// Target view ID.
    pub view_id: FeatureViewId,
    /// Matched columnar row groups.
    pub row_groups: Vec<RowGroup>,
    /// Total row count retrieved.
    pub total_rows: u64,
}

// ============================================================================
// Storage Key Namespace Encoding Helpers
// ============================================================================

/// Namespace prefixes for storing feature store artifacts in FlashStore LSM engine.
pub struct FeatureStoreKey;

impl FeatureStoreKey {
    /// Prefix for online entity feature records: `fs:on:<view>:<entity>`.
    pub fn online_key(view: &str, entity: &str) -> Vec<u8> {
        format!("fs:on:{}:{}", view, entity).into_bytes()
    }

    /// Prefix for feature view schema definitions: `fs:schema:<view>`.
    pub fn schema_key(view: &str) -> Vec<u8> {
        format!("fs:schema:{}", view).into_bytes()
    }

    /// Prefix for offline metadata manifests: `fs:offline:manifest:<view>`.
    pub fn offline_manifest_key(view: &str) -> Vec<u8> {
        format!("fs:offline:manifest:{}", view).into_bytes()
    }

    /// Prefix scan range for all online entities in a view: `fs:on:<view>:`.
    pub fn online_view_prefix(view: &str) -> Vec<u8> {
        format!("fs:on:{}:", view).into_bytes()
    }
}

// ============================================================================
// Core Trait Contracts
// ============================================================================

/// Trait defining a real-time streaming feature extraction pipeline.
pub trait FeatureStreamPipeline: Send + Sync {
    /// Ingests a stream event and produces updated feature records.
    fn process_event(&mut self, event: StreamEvent) -> Result<Vec<FeatureRecord>>;

    /// Flushes any buffered window states and emits resulting feature records.
    fn flush(&mut self) -> Result<Vec<FeatureRecord>>;
}

/// Trait defining online feature retrieval and mutation backed by FlashStore.
pub trait OnlineFeatureStore: Send + Sync {
    /// Writes or updates an entity's feature record in the online store.
    fn put_features(&self, record: &FeatureRecord) -> Result<()>;

    /// Fetches features for a batch of entities.
    fn get_features(&self, request: &OnlineFeatureRequest) -> Result<OnlineFeatureResponse>;
}

/// Trait defining offline columnar storage and historical query evaluation.
pub trait OfflineColumnarStore: Send + Sync {
    /// Appends a columnar row group to the offline Parquet store.
    fn write_row_group(&mut self, row_group: RowGroup) -> Result<RowGroupMetadata>;

    /// Executes a point-in-time historical query.
    fn query_historical(
        &self,
        request: &HistoricalFeatureRequest,
    ) -> Result<HistoricalFeatureResponse>;
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entity_id_and_strongly_typed_keys() {
        let e1 = EntityId::new("user_123");
        assert_eq!(e1.as_str(), "user_123");
        assert_eq!(format!("{}", e1), "user_123");
        assert_eq!(&*e1, "user_123");

        let v1 = FeatureViewId::new("user_clicks");
        assert_eq!(v1.as_str(), "user_clicks");

        let f1 = FeatureName::new("click_count_1h");
        assert_eq!(f1.as_str(), "click_count_1h");

        let p1 = PipelineId::new("click_stream_v1");
        assert_eq!(p1.as_str(), "click_stream_v1");
    }

    #[test]
    fn test_feature_value_conversions_and_extractors() {
        let b = FeatureValue::from(true);
        assert_eq!(b.as_bool(), Some(true));
        assert_eq!(b.to_f64(), Some(1.0));

        let i = FeatureValue::from(42i64);
        assert_eq!(i.as_i64(), Some(42));
        assert_eq!(i.to_f64(), Some(42.0));

        let f = FeatureValue::from(4.1234f64);
        assert!((f.as_f64().unwrap() - 4.1234).abs() < 1e-6);

        let s = FeatureValue::from("flash-store");
        assert_eq!(s.as_str(), Some("flash-store"));
        assert_eq!(s.as_bytes(), Some(b"flash-store".as_slice()));

        let arr = FeatureValue::from(vec![1.0f32, 2.0f32, 3.5f32]);
        assert_eq!(arr.as_float_array().unwrap().len(), 3);
    }

    #[test]
    fn test_feature_schema_validation() {
        let schema = FeatureSchema::builder("user_age", FeatureDataType::Int32)
            .description("Age in years")
            .nullable(false)
            .build();

        assert!(schema.validate(&FeatureValue::Int32(25)).is_ok());
        // Wrong type should fail
        assert!(schema.validate(&FeatureValue::String("25".into())).is_err());
        // Null should fail when non-nullable
        assert!(schema.validate(&FeatureValue::Null).is_err());

        let nullable_schema = FeatureSchema::builder("optional_note", FeatureDataType::String)
            .nullable(true)
            .build();
        assert!(nullable_schema.validate(&FeatureValue::Null).is_ok());
    }

    #[test]
    fn test_feature_view_builder_and_record_validation() {
        let view = FeatureViewDefinition::builder("user_features", "user_id")
            .feature(
                FeatureSchema::builder("activity_count", FeatureDataType::Int64)
                    .nullable(false)
                    .build(),
            )
            .feature(
                FeatureSchema::builder("reputation_score", FeatureDataType::Float64)
                    .nullable(true)
                    .build(),
            )
            .ttl_seconds(3600)
            .build();

        let valid_rec = FeatureRecord::new("user_features", "user_101", 1700000000)
            .with_feature("activity_count", 15i64)
            .with_feature("reputation_score", 4.95f64);

        assert!(view.validate_record(&valid_rec).is_ok());

        // Unknown feature should fail
        let invalid_rec = valid_rec.clone().with_feature("unknown_feature", 10i64);
        assert!(view.validate_record(&invalid_rec).is_err());
    }

    #[test]
    fn test_feature_record_bincode_serde_roundtrip() {
        let rec = FeatureRecord::new("user_features", "user_101", 1700000000)
            .with_feature("activity_count", 15i64)
            .with_feature("reputation_score", 4.95f64)
            .with_feature("embedding", vec![0.1f32, 0.2f32, 0.3f32]);

        let bytes = rec.to_bytes().expect("serialization failed");
        let decoded = FeatureRecord::from_bytes(&bytes).expect("deserialization failed");

        assert_eq!(rec, decoded);
    }

    #[test]
    fn test_streaming_accumulator_welford_algorithm() {
        let mut acc = StreamingAccumulator::new();
        let values = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        for v in values {
            acc.update(v);
        }

        assert_eq!(acc.compute(AggregationFunction::Count), Some(8.0));
        assert_eq!(acc.compute(AggregationFunction::Sum), Some(40.0));
        assert_eq!(acc.compute(AggregationFunction::Mean), Some(5.0));
        assert_eq!(acc.compute(AggregationFunction::Min), Some(2.0));
        assert_eq!(acc.compute(AggregationFunction::Max), Some(9.0));

        // Sample variance for [2, 4, 4, 4, 5, 5, 7, 9] is 4.571428...
        let variance = acc.compute(AggregationFunction::Variance).unwrap();
        assert!((variance - 4.571428).abs() < 1e-4);

        let stddev = acc.compute(AggregationFunction::StdDev).unwrap();
        assert!((stddev - 2.138089).abs() < 1e-4);
    }

    #[test]
    fn test_streaming_accumulator_parallel_merge() {
        let mut acc1 = StreamingAccumulator::new();
        for v in [2.0, 4.0, 4.0, 4.0] {
            acc1.update(v);
        }

        let mut acc2 = StreamingAccumulator::new();
        for v in [5.0, 5.0, 7.0, 9.0] {
            acc2.update(v);
        }

        acc1.merge(&acc2);
        assert_eq!(acc1.compute(AggregationFunction::Count), Some(8.0));
        assert_eq!(acc1.compute(AggregationFunction::Mean), Some(5.0));
        let variance = acc1.compute(AggregationFunction::Variance).unwrap();
        assert!((variance - 4.571428).abs() < 1e-4);
    }

    #[test]
    fn test_parquet_schema_and_column_descriptors() {
        let col1 = ColumnDescriptor::required("id", ParquetPhysicalType::Int64);
        let col2 = ColumnDescriptor::optional("name", ParquetPhysicalType::ByteArray)
            .with_logical(ParquetLogicalType::Utf8);
        let col3 = ColumnDescriptor::optional("score", ParquetPhysicalType::Double);

        let schema = ParquetSchema::new("test_table", vec![col1, col2, col3]);
        assert_eq!(schema.num_columns(), 3);
        assert!(schema.get_column("name").is_some());
        assert_eq!(schema.get_column("name").unwrap().max_def_level, 1);
    }

    #[test]
    fn test_row_group_construction_and_column_lookup() {
        let chunk1 = ColumnChunk {
            metadata: ColumnChunkMetadata {
                column_name: "id".to_string(),
                physical_type: ParquetPhysicalType::Int64,
                compression: ParquetCompression::Snappy,
                encodings: vec![ParquetEncoding::Plain],
                num_values: 2,
                total_uncompressed_size: 16,
                total_compressed_size: 16,
                data_page_offset: 4,
                dictionary_page_offset: None,
                null_count: 0,
                min_value: Some(FeatureValue::Int64(1)),
                max_value: Some(FeatureValue::Int64(2)),
            },
            data: vec![0u8; 16],
            values: Some(vec![FeatureValue::Int64(1), FeatureValue::Int64(2)]),
        };

        let row_group = RowGroup::new(2, vec![chunk1]);
        assert_eq!(row_group.metadata.num_rows, 2);
        assert_eq!(row_group.metadata.total_byte_size, 16);
        assert!(row_group.get_column("id").is_some());
        assert!(row_group.get_column("non_existent").is_none());
    }

    #[test]
    fn test_feature_store_key_formatting() {
        let online_key = FeatureStoreKey::online_key("users", "alice");
        assert_eq!(online_key, b"fs:on:users:alice".to_vec());

        let schema_key = FeatureStoreKey::schema_key("users");
        assert_eq!(schema_key, b"fs:schema:users".to_vec());

        let prefix = FeatureStoreKey::online_view_prefix("users");
        assert_eq!(prefix, b"fs:on:users:".to_vec());
    }
}
