//! Parquet-compatible Columnar Storage Engine
//!
//! Handles:
//! - Writing columnar RowGroups with chunk headers, statistics, and encodings.
//! - Predicate pushdown filtering (min/max pruning, column selection).
//! - Time-travel historical query engine (as-of timestamps, point-in-time intervals).
//! - Reading and serializing Parquet file structures with magic header/footer bytes.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{FlashStoreError, Result};
use crate::feature_store::types::{
    ColumnChunk, ColumnChunkMetadata, ColumnDescriptor, EntityId, FeatureName, FeatureRecord,
    FeatureValue, FeatureViewId, HistoricalFeatureRequest, HistoricalFeatureResponse,
    OfflineColumnarStore, ParquetCompression, ParquetEncoding, ParquetFileMetadata, ParquetSchema,
    RowGroup, RowGroupMetadata, PARQUET_MAGIC,
};

/// Columnar storage manager handling historical analytical Parquet-formatted partitions.
#[derive(Debug, Clone)]
pub struct ColumnarStore {
    base_dir: PathBuf,
    view_schemas: HashMap<FeatureViewId, ParquetSchema>,
}

impl ColumnarStore {
    /// Opens or creates an offline columnar store at the specified directory path.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let base_dir = path.as_ref().to_path_buf();
        if !base_dir.exists() {
            std::fs::create_dir_all(&base_dir)?;
        }
        Ok(Self {
            base_dir,
            view_schemas: HashMap::new(),
        })
    }

    /// Registers a columnar schema for a given feature view.
    pub fn register_schema(&mut self, view_id: impl Into<FeatureViewId>, schema: ParquetSchema) {
        self.view_schemas.insert(view_id.into(), schema);
    }

    /// Returns the schema registered for a feature view.
    pub fn get_schema(&self, view_id: &FeatureViewId) -> Option<&ParquetSchema> {
        self.view_schemas.get(view_id)
    }

    /// File path for a feature view's columnar partition file.
    pub fn partition_path(&self, view_id: &FeatureViewId) -> PathBuf {
        self.base_dir.join(format!("{}.parquet", view_id.as_str()))
    }

    /// Encodes a slice of `FeatureValue` items into a columnar data chunk with statistics.
    pub fn encode_column_chunk(
        column_name: impl Into<String>,
        descriptor: &ColumnDescriptor,
        values: &[FeatureValue],
    ) -> Result<ColumnChunk> {
        let col_name = column_name.into();
        let num_values = values.len() as u64;
        let mut null_count = 0u64;
        let mut min_val: Option<FeatureValue> = None;
        let mut max_val: Option<FeatureValue> = None;

        for v in values {
            if v.is_null() {
                null_count += 1;
                continue;
            }
            if min_val.is_none() {
                min_val = Some(v.clone());
            } else if let (Some(m), Some(curr)) =
                (min_val.as_ref().and_then(|x| x.to_f64()), v.to_f64())
            {
                if curr < m {
                    min_val = Some(v.clone());
                }
            }

            if max_val.is_none() {
                max_val = Some(v.clone());
            } else if let (Some(m), Some(curr)) =
                (max_val.as_ref().and_then(|x| x.to_f64()), v.to_f64())
            {
                if curr > m {
                    max_val = Some(v.clone());
                }
            }
        }

        let raw_data = bincode::serialize(values).map_err(FlashStoreError::BincodeError)?;
        let uncompressed_size = raw_data.len() as u64;

        let meta = ColumnChunkMetadata {
            column_name: col_name,
            physical_type: descriptor.physical_type,
            compression: ParquetCompression::Uncompressed,
            encodings: vec![ParquetEncoding::Plain],
            num_values,
            total_uncompressed_size: uncompressed_size,
            total_compressed_size: uncompressed_size,
            data_page_offset: 4, // After PAR1 header
            dictionary_page_offset: None,
            null_count,
            min_value: min_val,
            max_value: max_val,
        };

        Ok(ColumnChunk {
            metadata: meta,
            data: raw_data,
            values: Some(values.to_vec()),
        })
    }

    /// Converts a batch of `FeatureRecord` items into a columnar `RowGroup`.
    pub fn batch_to_row_group(
        _view_id: &FeatureViewId,
        schema: &ParquetSchema,
        records: &[FeatureRecord],
    ) -> Result<RowGroup> {
        if records.is_empty() {
            return Ok(RowGroup::new(0, Vec::new()));
        }

        let num_rows = records.len() as u64;
        let mut columns = Vec::with_capacity(schema.columns.len());

        // Always include entity_id and timestamp_millis as system columns if present in schema
        for col in &schema.columns {
            let mut col_values = Vec::with_capacity(records.len());
            for rec in records {
                if col.name == "entity_id" {
                    col_values.push(FeatureValue::String(rec.entity_id.to_string()));
                } else if col.name == "timestamp_millis" {
                    col_values.push(FeatureValue::Int64(rec.timestamp_millis));
                } else if let Some(val) = rec.values.get(&FeatureName::new(&col.name)) {
                    col_values.push(val.clone());
                } else {
                    col_values.push(FeatureValue::Null);
                }
            }

            let chunk = Self::encode_column_chunk(&col.name, col, &col_values)?;
            columns.push(chunk);
        }

        Ok(RowGroup::new(num_rows, columns))
    }

    /// Appends a `RowGroup` to the parquet partition file on disk.
    pub fn append_row_group(
        &mut self,
        view_id: &FeatureViewId,
        row_group: RowGroup,
    ) -> Result<RowGroupMetadata> {
        let path = self.partition_path(view_id);
        let exists = path.exists();

        let mut file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;

        let mut row_groups = Vec::new();
        let schema = self.get_schema(view_id).cloned().unwrap_or_else(|| {
            let cols = row_group
                .columns
                .iter()
                .map(|c| {
                    ColumnDescriptor::optional(
                        c.metadata.column_name.clone(),
                        c.metadata.physical_type,
                    )
                })
                .collect();
            ParquetSchema::new(view_id.as_str(), cols)
        });

        if !exists || file.metadata()?.len() == 0 {
            // Write magic bytes
            file.write_all(&PARQUET_MAGIC)?;
        } else {
            // Read existing row groups if file already exists
            if let Ok(existing_rgs) = Self::read_row_groups_from_file(&mut file) {
                row_groups = existing_rgs;
            }
        }

        let meta = row_group.metadata.clone();
        row_groups.push(row_group);

        // Serialize all row groups and write Parquet footer
        file.seek(SeekFrom::Start(4))?; // Past magic header
        let rgs_payload = bincode::serialize(&row_groups).map_err(FlashStoreError::BincodeError)?;
        file.write_all(&rgs_payload)?;

        // Build file metadata
        let total_rows = row_groups.iter().map(|rg| rg.metadata.num_rows).sum();
        let rg_metas = row_groups.iter().map(|rg| rg.metadata.clone()).collect();
        let file_meta = ParquetFileMetadata {
            version: 1,
            schema,
            num_rows: total_rows,
            row_groups: rg_metas,
            key_value_metadata: HashMap::new(),
            created_by: "flash-store-columnar 0.1.0".into(),
        };

        let footer_bytes = bincode::serialize(&file_meta).map_err(FlashStoreError::BincodeError)?;
        let footer_len = footer_bytes.len() as u32;

        file.write_all(&footer_bytes)?;
        file.write_all(&footer_len.to_le_bytes())?;
        file.write_all(&PARQUET_MAGIC)?;
        file.flush()?;

        Ok(meta)
    }

    /// Internal reader: extracts row groups from an open file handle.
    fn read_row_groups_from_file(file: &mut File) -> Result<Vec<RowGroup>> {
        let file_len = file.metadata()?.len();
        if file_len < 12 {
            // 4 magic + 4 footer_len + 4 magic = 12 min
            return Ok(Vec::new());
        }

        file.seek(SeekFrom::Start(0))?;
        let mut magic_header = [0u8; 4];
        file.read_exact(&mut magic_header)?;
        if magic_header != PARQUET_MAGIC {
            return Err(FlashStoreError::Corruption(
                "Invalid Parquet magic header".into(),
            ));
        }

        file.seek(SeekFrom::End(-4))?;
        let mut magic_footer = [0u8; 4];
        file.read_exact(&mut magic_footer)?;
        if magic_footer != PARQUET_MAGIC {
            return Err(FlashStoreError::Corruption(
                "Invalid Parquet magic footer".into(),
            ));
        }

        file.seek(SeekFrom::End(-8))?;
        let mut len_buf = [0u8; 4];
        file.read_exact(&mut len_buf)?;
        let footer_len = u32::from_le_bytes(len_buf) as u64;

        if footer_len + 12 > file_len {
            return Err(FlashStoreError::Corruption(
                "Corrupt Parquet footer length".into(),
            ));
        }

        let footer_offset = file_len - 8 - footer_len;
        let rgs_payload_len = footer_offset - 4;

        file.seek(SeekFrom::Start(4))?;
        let mut rgs_buf = vec![0u8; rgs_payload_len as usize];
        file.read_exact(&mut rgs_buf)?;

        let row_groups: Vec<RowGroup> =
            bincode::deserialize(&rgs_buf).map_err(FlashStoreError::BincodeError)?;
        Ok(row_groups)
    }

    /// Reads all row groups belonging to a feature view from disk.
    pub fn read_row_groups(&self, view_id: &FeatureViewId) -> Result<Vec<RowGroup>> {
        let path = self.partition_path(view_id);
        if !path.exists() {
            return Ok(Vec::new());
        }
        let mut file = File::open(&path)?;
        Self::read_row_groups_from_file(&mut file)
    }
}

impl OfflineColumnarStore for ColumnarStore {
    fn write_row_group(&mut self, row_group: RowGroup) -> Result<RowGroupMetadata> {
        let view_id = self
            .view_schemas
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| FeatureViewId::new("default_view"));
        self.append_row_group(&view_id, row_group)
    }

    fn query_historical(
        &self,
        request: &HistoricalFeatureRequest,
    ) -> Result<HistoricalFeatureResponse> {
        let row_groups = self.read_row_groups(&request.view_id)?;
        let target_entities: Option<std::collections::HashSet<&EntityId>> =
            if request.entity_keys.is_empty() {
                None
            } else {
                Some(request.entity_keys.iter().collect())
            };

        let mut matched_groups = Vec::new();
        let mut total_rows = 0u64;

        for rg in row_groups {
            // Predicate pushdown check on timestamp_millis column
            if let Some(ts_col) = rg.get_column("timestamp_millis") {
                if let (Some(FeatureValue::Int64(min_ts)), Some(FeatureValue::Int64(max_ts))) =
                    (&ts_col.metadata.min_value, &ts_col.metadata.max_value)
                {
                    // Skip row group if out of time bounds
                    if *max_ts < request.start_time_millis || *min_ts > request.end_time_millis {
                        continue;
                    }
                }
            }

            // Row-level filtering and projection
            let entity_col = rg.get_column("entity_id");
            let ts_col = rg.get_column("timestamp_millis");

            if let (Some(ec), Some(tc)) = (entity_col, ts_col) {
                let e_vals = match &ec.values {
                    Some(v) => v,
                    None => continue,
                };
                let t_vals = match &tc.values {
                    Some(v) => v,
                    None => continue,
                };

                let mut matching_indices = Vec::new();
                for (idx, (e, t)) in e_vals.iter().zip(t_vals.iter()).enumerate() {
                    let e_id = EntityId::new(e.as_str().unwrap_or_default());
                    let ts = t.as_i64().unwrap_or_default();

                    if ts < request.start_time_millis || ts > request.end_time_millis {
                        continue;
                    }

                    if let Some(ref entities) = target_entities {
                        if !entities.contains(&e_id) {
                            continue;
                        }
                    }

                    // As-of point-in-time check if provided
                    if let Some(ref as_of_list) = request.as_of_timestamps {
                        if !as_of_list.iter().any(|&as_of| ts <= as_of) {
                            continue;
                        }
                    }

                    matching_indices.push(idx);
                }

                if !matching_indices.is_empty() {
                    // Project matched rows and selected columns
                    let mut projected_columns = Vec::new();
                    for col in &rg.columns {
                        let is_requested = request.feature_names.is_empty()
                            || col.metadata.column_name == "entity_id"
                            || col.metadata.column_name == "timestamp_millis"
                            || request
                                .feature_names
                                .iter()
                                .any(|f| f.as_str() == col.metadata.column_name);

                        if is_requested {
                            if let Some(ref vals) = col.values {
                                let filtered_vals: Vec<FeatureValue> = matching_indices
                                    .iter()
                                    .map(|&i| vals.get(i).cloned().unwrap_or(FeatureValue::Null))
                                    .collect();
                                let mut chunk = col.clone();
                                chunk.metadata.num_values = filtered_vals.len() as u64;
                                chunk.values = Some(filtered_vals);
                                projected_columns.push(chunk);
                            }
                        }
                    }

                    let filtered_rows = matching_indices.len() as u64;
                    total_rows += filtered_rows;
                    matched_groups.push(RowGroup::new(filtered_rows, projected_columns));
                }
            } else {
                // If system columns absent, retain row group as is
                total_rows += rg.metadata.num_rows;
                matched_groups.push(rg);
            }
        }

        Ok(HistoricalFeatureResponse {
            view_id: request.view_id.clone(),
            row_groups: matched_groups,
            total_rows,
        })
    }
}
