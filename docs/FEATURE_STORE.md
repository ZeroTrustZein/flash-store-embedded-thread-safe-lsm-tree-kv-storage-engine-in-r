# 📊 Real-Time & Columnar Feature Store Architecture Guide

## 1. Overview & Architectural Philosophy

FlashStore's **Real-Time & Columnar Feature Store Subsystem** provides a unified dual-tier data engine purpose-built for machine learning inference, real-time feature retrieval, and historical offline point-in-time training dataset generation.

Modern machine learning platforms suffer from the **train-serve skew** problem: online inference pipelines query low-latency key-value stores with recent state, while offline model training queries batch data warehouses or columnar partitions. Inconsistencies between feature logic, time boundaries, and storage formats lead to degraded model accuracy and silent production failures.

FlashStore resolves this by embedding both storage modalities into a single engine:
1. **Low-Latency Online Store**: Backed by FlashStore's core LSM-tree, delivering sub-millisecond point and multi-entity feature lookups with TTL expiration and column projection pushdown.
2. **Analytical Offline Columnar Store**: A lightweight, native Parquet-compatible columnar layout storing horizontal row groups and vertical column chunks with per-chunk min/max statistics for partition and block pruning.
3. **Point-in-Time Correctness & Time Travel**: Reproduce historical feature values exactly as they existed at query timestamp $t$, preventing future-data leakage in offline model training.
4. **Real-Time Streaming Aggregation Engine**: Event-driven ingestion with tumbling, sliding, and session windows, watermark-based late event handling, and single-pass Welford algorithms for variance and mean computation.
5. **Bidirectional Sync & Consistency Coordinator**: Automated materialization from online LSM to offline columnar partitions, historical backfilling from offline Parquet into online tables, parity audits, and repair workflows.
6. **Statistical Distribution Drift Detection**: Online telemetry tracking feature value deviations from baseline distributions using two-sample $z$-score hypothesis testing.

---

## 2. 5-Tier Layered Architecture

FlashStore unifies raw key-value storage, vector search, multi-agent coordination, protocol endpoints, and ML feature storage across 5 coordinated layers:

```
+========================================================================+
|                       MCP CLIENTS & LLM AGENTS                         |
|           (Claude Desktop, Cursor, OpenCode, Custom Swarms)            |
+========================================================================+
                                    |
                         JSON-RPC 2.0 / CLI REPL
                                    |
                                    v
+========================================================================+
|             LAYER 5: REAL-TIME & COLUMNAR FEATURE STORE                |
|                                                                        |
|  +--------------------+  +--------------------+  +------------------+  |
|  |  Online Feature    |  |  Offline Columnar  |  | Streaming Window |  |
|  |  Store (LSM P99)   |  |  Store (Parquet)   |  | Pipeline Engine  |  |
|  +---------+----------+  +---------+----------+  +--------+---------+  |
|            |                       |                      |            |
|            +-----------------------+----------------------+            |
|                                    |                                   |
|                      +-------------v--------------+                    |
|                      |  Sync & Drift Coordinator  |                    |
|                      |  (Parity, Welford, Repair) |                    |
|                      +-------------+--------------+                    |
+====================================|===================================+
                                     |
       +-----------------------------+-----------------------------+
       v                             v                             v
+========================================================================+
|             LAYER 4: MODEL CONTEXT PROTOCOL (MCP) SUBSYSTEM            |
|                                                                        |
|    Tool Registry     ──>  Resource Registry    ──>  Prompt Templates   |
|    JSON-RPC Framing  ──>  Stdio / Channel Bus  ──>  Pub/Sub Broadcaster|
+========================================================================+
                                     |
                                     v
+========================================================================+
|             LAYER 3: AUTONOMOUS MULTI-AGENT SWARM SUBSYSTEM            |
|                                                                        |
|    DAG Task Graphs   ──>  Adaptive Router      ──>  Reflection Engine  |
|    Dynamic Tools     ──>  Episodic Blackboard  ──>  Pub/Sub Telemetry  |
+========================================================================+
                                     |
                                     v
+========================================================================+
|             LAYER 2: HYBRID RAG & CROSS-ENCODER SUBSYSTEM              |
|                                                                        |
|    BM25 Sparse Index ──>  Dense Vector Index   ──>  Hybrid Score Fusion|
|    Cross-Encoder     ──>  MMR Diversity        ──>  Semantic Cache     |
+========================================================================+
                                     |
                                     v
+========================================================================+
|             LAYER 1: CORE FLASHSTORE LSM-TREE ENGINE                   |
|                                                                        |
|    WAL (CRC32 IEEE)  ──>  Concurrent MemTables ──>  SSTables (L0..LN)  |
|    LRU Block Cache   ──>  Leveled Compaction   ──>  Manifest / Version |
+========================================================================+
```

---

## 3. Domain Model & Strongly-Typed Type System

The feature store domain model (`src/feature_store/types.rs`) provides memory-safe, zero-copy serialization abstractions:

### 3.1 Strongly-Typed Identifiers

| Type | Underlying Representation | Purpose | Example |
|---|---|---|---|
| `EntityId` | `String` (with `Deref<Target = str>`) | Primary identifier for entity instances | `usr_1001`, `device_94` |
| `FeatureViewId` | `String` (with `Deref<Target = str>`) | Identifier for a logical feature view schema | `user_engagement`, `fraud_v2` |
| `FeatureName` | `String` (with `Deref<Target = str>`) | Column name of an individual feature | `click_count`, `dwell_time_ms` |
| `PipelineId` | `String` (with `Deref<Target = str>`) | Identifier for a streaming aggregation pipeline | `realtime_click_agg` |

### 3.2 Supported Feature Data Types (`FeatureDataType`)

| Enum Variant | Serialization Size | Equivalent Rust Type | Description |
|---|---|---|---|
| `Boolean` | 1 byte | `bool` | 1-bit boolean flag |
| `Int32` | 4 bytes (LE) | `i32` | 32-bit signed integer |
| `Int64` | 8 bytes (LE) | `i64` | 64-bit signed integer |
| `Float32` | 4 bytes (LE) | `f32` | IEEE 754 single precision float |
| `Float64` | 8 bytes (LE) | `f64` | IEEE 754 double precision float |
| `String` | Variable UTF-8 | `String` | Variable-length UTF-8 text |
| `Bytes` | Variable binary | `Vec<u8>` | Arbitrary binary payload |
| `Timestamp` | 8 bytes | `i64` | Microsecond Unix epoch |
| `FloatArray` | Array of 4-byte LE | `Vec<f32>` | Dense embedding vectors |
| `Int64Array` | Array of 8-byte LE | `Vec<i64>` | Integer lists / sparse indices |
| `StringArray` | Array of strings | `Vec<String>` | Categorical token sets |

### 3.3 Dynamic Values (`FeatureValue`)

`FeatureValue` encapsulates runtime feature data with safe conversion helpers (`as_i64()`, `as_f64()`, `as_str()`, `to_f64()`). All numerical types automatically coerce to `f64` for numerical accumulator computations.

### 3.4 Feature Views & Schema Invariants

```rust
pub struct FeatureViewDefinition {
    pub id: FeatureViewId,
    pub entity_key: String,
    pub features: Vec<FeatureSchema>,
    pub ttl_seconds: Option<u64>,
    pub description: Option<String>,
    pub tags: HashMap<String, String>,
}
```

Every `FeatureSchema` encapsulates data type validation, nullability constraints, and metadata tags:
- `validate(&FeatureValue)` confirms type alignment before mutation.
- Schema changes are rejected if existing records violate updated constraints.

---

## 4. Online Serving Engine (LSM-Tree Backed)

The **Online Store** (`OnlineStore`, `OnlineFeatureStore`) is optimized for low-latency point reads during real-time model inference.

### 4.1 Storage Namespace Key Encoding

Online keys are deterministically formatted with namespace prefixes to allow isolated prefix scans without table contention:

| Artifact | Key Format | Storage Prefix | Example Key |
|---|---|---|---|
| Entity Features | `fs:on:<view>:<entity>` | `PREFIX_FS_ONLINE` (`b"fs:onl:"`) | `fs:on:user_engagement:usr_1001` |
| View Schema | `fs:schema:<view>` | `PREFIX_FS_VIEW` (`b"fs:view:"`) | `fs:schema:user_engagement` |
| View Scan Range | `fs:on:<view>:` | Prefix slice | `fs:on:user_engagement:` |
| Snapshot Catalog | `fs:snap:<view>:<ts>` | `PREFIX_FS_SNAPSHOT` (`b"fs:snap:"`) | `fs:snap:user_engagement:1700000000` |

### 4.2 Online Read Path & Column Projection

When serving an `OnlineFeatureRequest`:
1. **Multi-Key Point Lookup**: For each requested entity ID, lookup `fs:on:<view>:<entity>` in the LSM engine.
2. **TTL Evaluation**: If `view.ttl_seconds` is active, examine the record's `created_at_millis`. Records exceeding the TTL window are rejected as expired and marked missing.
3. **Column Projection Pushdown**: If the request specifies a subset of `features`, only those columns are returned in the response record, skipping deserialization overhead for unused fields.
4. **Missing Key Reporting**: Non-existent or expired entity IDs are returned in `missing_keys` for upstream fallback handling.

```
Request: OnlineFeatureRequest { view: "user_engagement", entities: ["usr_1", "usr_2"], features: ["clicks"] }
                                    |
                    +---------------+---------------+
                    v                               v
         Lookup "fs:on:user:usr_1"       Lookup "fs:on:user:usr_2"
                    |                               |
              [MemTable/SST]                  [MemTable/SST]
                    |                               |
             Found (TTL Valid)                 Not Found
                    |                               |
         Project ["clicks"] only             Add to missing_keys
                    +---------------+---------------+
                                    v
Response: OnlineFeatureResponse { records: [usr_1], missing: ["usr_2"] }
```

---

## 5. Offline Columnar Storage Engine (Parquet Compatible)

The **Offline Store** (`ColumnarStore`, `OfflineColumnarStore`) stores analytical feature data on disk in a structured columnar layout adhering to Parquet format specifications.

### 5.1 Parquet File Layout

```
+------------------------------------------------------------------+
| Magic Bytes: "PAR1" (4 bytes)                                    |
+------------------------------------------------------------------+
| Row Group 1                                                      |
|   +------------------------------------------------------------+ |
|   | Column Chunk 1 (Entity ID): Data Page Bytes + Metadata     | |
|   | Column Chunk 2 (Timestamp): Data Page Bytes + Metadata     | |
|   | Column Chunk 3 (Feature A): Data Page Bytes + Metadata     | |
|   | Column Chunk 4 (Feature B): Data Page Bytes + Metadata     | |
|   +------------------------------------------------------------+ |
+------------------------------------------------------------------+
| Row Group 2 .. N                                                 |
+------------------------------------------------------------------+
| Parquet File Metadata (Bincode/JSON Serialized)                  |
|   - File Version                                                 |
|   - ParquetSchema (Column Descriptors)                           |
|   - Row Group Descriptors (num_rows, byte sizes, statistics)     |
|   - Key-Value User Metadata                                      |
+------------------------------------------------------------------+
| 4-byte Footer Length (LE u32)                                    |
+------------------------------------------------------------------+
| Magic Bytes: "PAR1" (4 bytes)                                    |
+------------------------------------------------------------------+
```

### 5.2 Predicate Pushdown & Chunk Statistics

Each `ColumnChunkMetadata` tracks:
- `num_values`: Total count of elements in the chunk.
- `null_count`: Count of null elements for sparsity calculations.
- `min_value` & `max_value`: Bound statistics enabling queries with time-range or numeric filters to skip reading data pages entirely.

### 5.3 Point-in-Time Historical Query Engine

When training a machine learning model, training records require features evaluated *as of* the observation timestamp.
The `query_historical` engine processes `HistoricalFeatureRequest`:
1. Reads the Parquet file footer to load `RowGroupMetadata`.
2. Evaluates time range bounds `[start_time_millis, end_time_millis]`.
3. Prunes non-matching row groups using min/max chunk statistics.
4. Performs column projection, decoding only requested feature columns.
5. If `as_of_timestamps` are supplied, performs temporal as-of joins matching the latest feature observation prior to each reference timestamp.

---

## 6. Bidirectional Synchronization & Consistency Engine

The `FeatureSyncCoordinator` manages parity between the fast online LSM-tree and the analytical offline columnar storage.

```
       +---------------------------------------------------------+
       |                  FeatureSyncCoordinator                 |
       +---------------------------------------------------------+
                    |                               |
       Materialize  |                               |  Backfill
       (Online->Off)|                               |  (Off->Online)
                    v                               v
       +------------------------+      +------------------------+
       |   Online Store (LSM)   | <==> | Columnar Store (Parquet|
       |  fs:on:<view>:<entity> |      |   <view>.parquet files |
       +------------------------+      +------------------------+
                    \                               /
                     \-- Parity Verification Audit -/
                                    |
                            ConsistencyReport
```

### 6.1 Synchronization Modes

1. **Materialization (`materialize_online_to_offline`)**:
   - Scans all online entities under `fs:on:<view>:`.
   - Encodes them into columnar `ColumnChunk` structures.
   - Appends a new `RowGroup` to the offline `<view>.parquet` partition.
2. **Backfilling (`backfill_offline_to_online`)**:
   - Reads historical records from offline Parquet row groups within a time range.
   - Writes the most recent record per entity into the online LSM store.
3. **Consistency Verification (`check_consistency`)**:
   - Compares online entity keys with offline unique entity keys.
   - Identifies entities missing in either store.
   - Generates a `ConsistencyReport`.
4. **Automated Repair (`repair_parity`)**:
   - Resolves discrepancies by synchronizing missing records according to chosen primary source.

---

## 7. Real-Time Streaming Feature Aggregation Pipeline

The streaming subsystem (`StreamingPipeline`, `FeatureStreamPipeline`) processes unbounded event streams and materializes windowed aggregations.

### 7.1 Windowing Strategies

- **Tumbling Windows**: Fixed-duration, non-overlapping intervals `[t, t + D)`.
- **Sliding Windows**: Overlapping intervals `[t, t + D)` stepping every `S` milliseconds.
- **Session Windows**: Dynamic intervals bounded by inactivity gaps $> G$.

### 7.2 Event Time & Watermarking

Events carry an `event_time_millis` timestamp. The pipeline maintains an internal watermark:
$$\text{Watermark} = \max(\text{event\_time}) - \text{watermark\_delay\_millis}$$

Events arriving with $\text{event\_time} < \text{Watermark}$ are classified as late data and either merged into existing open windows or dropped based on configuration.

### 7.3 Welford's Single-Pass Accumulator

Online variance, standard deviation, and mean are calculated using Welford's numerically stable algorithm without storing raw observation vectors:

For observation $x_n$ at step $n$:
$$\mu_n = \mu_{n-1} + \frac{x_n - \mu_{n-1}}{n}$$
$$M_{2,n} = M_{2,n-1} + (x_n - \mu_{n-1})(x_n - \mu_n)$$
$$\sigma_n^2 = \frac{M_{2,n}}{n - 1} \quad (\text{for } n > 1)$$

Accumulators support parallel merging across worker threads via associative combination formulas.

---

## 8. Statistical Distribution Drift Detection

The `DriftDetector` evaluates continuous production features against historical baseline distributions (`BaselineFeatureDistribution`) to identify data drift.

### 8.1 Drift Hypothesis Testing ($Z$-Score Formulation)

For a feature with baseline mean $\mu_0$ and baseline standard deviation $\sigma_0$, and an observed sample batch with mean $\bar{x}$ and sample count $n$:

$$SE = \frac{\sigma_0}{\sqrt{n}}$$
$$Z = \frac{|\bar{x} - \mu_0|}{SE}$$

If $Z > \text{threshold}$ (default: $3.0$), the feature is flagged as drifted in the resulting `DriftReport`.

### 8.2 Drift Evaluation Workflow

```rust
let detector = DriftDetector::new(3.0); // 3-sigma significance threshold
detector.set_baseline(
    FeatureName::new("purchase_amount"),
    BaselineFeatureDistribution::new(100.0, 15.0, 10.0, 500.0, 5000),
);

let report = detector.evaluate_accumulators(&current_accumulators);
if !report.drifted_features.is_empty() {
    eprintln!("Drift detected on features: {:?}", report.drifted_features);
}
```

---

## 9. Event Telemetry & Pub/Sub Broadcaster

The `FeatureEventBroadcaster` distributes real-time operational events across decoupled listeners:
- `ViewRegistered(FeatureViewId)`
- `BatchIngested { view_id, count }`
- `SyncCompleted(SyncReport)`
- `DriftAlert(DriftReport)`
- `SnapshotCreated { view_id, timestamp }`

Standard handlers include `FeatureMetricsEventHandler` (updates latency and count telemetry) and `FeatureCallbackEventHandler` (dispatches to user-defined closures).

---

## 10. CLI & Interactive REPL Operations

### 10.1 Command-Line Interface (`flash-cli features`)

```bash
# Register a feature view
flash-cli features register-view \
  --id user_engagement \
  --entity-key user_id \
  --ttl 86400 \
  --desc "User engagement behavioral features" \
  --features "clicks:int64:false:tier=p0" "dwell_time:float64:false"

# View registered views
flash-cli features views --format table

# Ingest feature values
flash-cli features put \
  --view user_engagement \
  --entity usr_1001 \
  --features "clicks=42,dwell_time=128.5"

# Online point query
flash-cli features get \
  --view user_engagement \
  --entities usr_1001,usr_1002 \
  --features clicks,dwell_time \
  --format json

# Query historical columnar data
flash-cli features historical \
  --view user_engagement \
  --entities usr_1001 \
  --start 1700000000000 \
  --end 1700100000000

# Bidirectional sync and consistency audit
flash-cli features sync --view user_engagement --repair

# Evaluate statistical drift
flash-cli features drift \
  --feature dwell_time \
  --baseline-mean 45.0 \
  --baseline-std 5.0 \
  --samples "85.0,92.0,88.0,90.5" \
  --threshold 2.5
```

### 10.2 Interactive REPL Commands (`FS` / `FEATURES`)

Within `flash-cli repl`:
```text
flash> FS VIEWS
flash> FS REGISTER user_metrics user_id clicks:int64:false dwell:float64:false
flash> FS PUT user_metrics usr_101 clicks=15 dwell=45.2
flash> FS GET user_metrics usr_101 clicks dwell
flash> FS HISTORICAL user_metrics usr_101 clicks
flash> FS SYNC user_metrics
flash> FS METRICS
flash> FS DRIFT dwell 45.0 5.0 85.0 92.0 88.0
flash> FS SNAPSHOT user_metrics
flash> FS DELETE user_metrics usr_101
```

---

## 11. Rust API Quick Start

```rust
use std::sync::Arc;
use tempfile::tempdir;
use flash_store::error::Result;
use flash_store::feature_store::{
    FeatureStoreEngine, FeatureViewDefinition, FeatureSchema,
    FeatureDataType, FeatureBatch, FeatureRecord, OnlineFeatureRequest,
    HistoricalFeatureRequest, FeatureName,
};

fn main() -> Result<()> {
    let dir = tempdir().unwrap();
    let engine = FeatureStoreEngine::open(dir.path())?;

    // 1. Register View Definition
    let view = FeatureViewDefinition::builder("user_features", "user_id")
        .description("Online serving features for ranking")
        .feature(FeatureSchema::builder("ctr", FeatureDataType::Float64).build())
        .feature(FeatureSchema::builder("impressions", FeatureDataType::Int64).build())
        .build();
    engine.register_view(view, None)?;

    // 2. Dual-Write Ingestion
    let mut batch = FeatureBatch::new(Some("user_features".into()));
    batch.push(
        FeatureRecord::new("user_features", "u1", 1_700_000_000_000)
            .with_feature("ctr", 0.045f64)
            .with_feature("impressions", 1200i64)
    );
    engine.ingest_batch(&batch)?;

    // 3. Online Point Retrieval
    let req = OnlineFeatureRequest::new("user_features", vec!["u1".into()]);
    let resp = engine.get_online(&req)?;
    assert_eq!(resp.records.len(), 1);
    assert_eq!(resp.records[0].get("impressions").unwrap().as_i64(), Some(1200));

    // 4. Historical Offline Query
    let hist_req = HistoricalFeatureRequest {
        view_id: "user_features".into(),
        entity_keys: vec!["u1".into()],
        feature_names: vec![FeatureName::new("ctr")],
        start_time_millis: 1_699_000_000_000,
        end_time_millis: 1_701_000_000_000,
        as_of_timestamps: None,
    };
    let hist_resp = engine.query_historical(&hist_req)?;
    assert!(hist_resp.total_rows >= 1);

    Ok(())
}
```
