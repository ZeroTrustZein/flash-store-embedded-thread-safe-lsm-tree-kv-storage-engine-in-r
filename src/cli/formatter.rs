use crate::agent::{
    AgentDefinition, AgentMetricsSnapshot, AgentTask, ScoredMemory, TaskExecutionReport,
    ToolDefinition, ToolOutput, WorkflowSummary,
};
use crate::cli::OutputFormat;
use crate::engine::Stats;
use crate::feature_store::{
    ConsistencyReport, DriftReport, FeatureMetricsSnapshot, FeatureRecord, FeatureStoreSnapshot,
    FeatureViewDefinition, HistoricalFeatureResponse, OnlineFeatureResponse, SyncReport,
};
use crate::mcp::{
    McpContent, McpGetPromptResult, McpPromptDefinition, McpResourceContent, McpResourceDefinition,
    McpToolDefinition, McpToolResult,
};
use crate::rag::{Document, EvaluationSummary, PipelineQueryResult, RagEngine, ScoredDocument};
use crate::types::{Key, Value};
use serde_json::json;

/// Truncates string to `max_bytes`, safely snapping down to the nearest UTF-8 character boundary.
pub fn safe_truncate_str(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        s
    } else {
        let mut end = max_bytes;
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        &s[..end]
    }
}

/// Format and display a slice of key-value pairs according to the chosen format.
pub fn format_kv_pairs(pairs: &[(Key, Value)], format: OutputFormat, quiet: bool) {
    match format {
        OutputFormat::Json => {
            let json_array: Vec<serde_json::Value> = pairs
                .iter()
                .map(|(k, v)| {
                    json!({
                        "key": String::from_utf8_lossy(k).into_owned(),
                        "value": String::from_utf8_lossy(v).into_owned(),
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json_array).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            for (k, v) in pairs {
                println!(
                    "{}\t{}",
                    String::from_utf8_lossy(k),
                    String::from_utf8_lossy(v)
                );
            }
        }
        OutputFormat::Text => {
            if pairs.is_empty() {
                if !quiet {
                    println!("(empty scan result)");
                }
                return;
            }
            for (k, v) in pairs {
                println!(
                    "{}: {}",
                    String::from_utf8_lossy(k),
                    String::from_utf8_lossy(v)
                );
            }
            if !quiet {
                println!("Total entries: {}", pairs.len());
            }
        }
    }
}

/// Format and print database statistics.
pub fn format_stats(stats: &Stats, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let json_obj = json!({
                "active_memtable_size_bytes": stats.active_memtable_size,
                "immutable_memtables_count": stats.immutable_memtables_count,
                "levels_file_count": stats.levels_file_count,
                "total_sstable_files": stats.levels_file_count.iter().sum::<usize>(),
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&json_obj).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("metric\tvalue");
            println!("active_memtable_size_bytes\t{}", stats.active_memtable_size);
            println!(
                "immutable_memtables_count\t{}",
                stats.immutable_memtables_count
            );
            for (lvl, count) in stats.levels_file_count.iter().enumerate() {
                println!("level_{}_sstable_count\t{}", lvl, count);
            }
        }
        OutputFormat::Text => {
            println!("=== FlashStore Statistics ===");
            println!(
                "Active Memtable Size:     {} bytes",
                stats.active_memtable_size
            );
            println!(
                "Immutable Memtables:      {}",
                stats.immutable_memtables_count
            );
            let total_sst: usize = stats.levels_file_count.iter().sum();
            println!("Total SSTable Files:      {}", total_sst);
            println!("Levels Distribution:");
            for (lvl, count) in stats.levels_file_count.iter().enumerate() {
                println!("  Level {}: {} SSTable(s)", lvl, count);
            }
        }
    }
}

/// Format and display retrieved RAG search hits.
pub fn format_rag_results(hits: &[ScoredDocument], format: OutputFormat, show_explanation: bool) {
    match format {
        OutputFormat::Json => {
            let json_arr: Vec<serde_json::Value> = hits
                .iter()
                .enumerate()
                .map(|(rank, doc)| {
                    let mut obj = json!({
                        "rank": rank + 1,
                        "doc_id": doc.id.as_str(),
                        "score": doc.score,
                        "dense_score": doc.dense_score,
                        "sparse_score": doc.sparse_score,
                        "text": doc.text,
                        "metadata": doc.metadata,
                    });
                    if show_explanation {
                        if let Some(ref exp) = doc.explanation {
                            obj["explanation"] = json!({
                                "token_coverage": exp.token_coverage,
                                "phrase_match": exp.phrase_match,
                                "proximity": exp.proximity,
                                "combined_score": exp.combined_score,
                            });
                        }
                    }
                    obj
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json_arr).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("rank\tdoc_id\tscore\tdense_score\tsparse_score\ttext");
            for (i, d) in hits.iter().enumerate() {
                let text_preview = d
                    .text
                    .as_deref()
                    .unwrap_or("")
                    .replace(['\n', '\r', '\t'], " ");
                let text_preview = if text_preview.len() > 60 {
                    format!("{}...", safe_truncate_str(&text_preview, 60))
                } else {
                    text_preview
                };
                println!(
                    "{}\t{}\t{:.4}\t{}\t{}\t{}",
                    i + 1,
                    d.id.as_str(),
                    d.score,
                    d.dense_score
                        .map(|s| format!("{:.4}", s))
                        .unwrap_or_else(|| "-".into()),
                    d.sparse_score
                        .map(|s| format!("{:.4}", s))
                        .unwrap_or_else(|| "-".into()),
                    text_preview
                );
            }
        }
        OutputFormat::Text => {
            if hits.is_empty() {
                println!("(no documents found)");
                return;
            }
            println!("Found {} relevant document(s):", hits.len());
            for (i, d) in hits.iter().enumerate() {
                let scores_detail = match (d.dense_score, d.sparse_score) {
                    (Some(dense), Some(sparse)) => {
                        format!(" (dense: {:.4}, sparse: {:.4})", dense, sparse)
                    }
                    (Some(dense), None) => format!(" (dense: {:.4})", dense),
                    (None, Some(sparse)) => format!(" (sparse: {:.4})", sparse),
                    (None, None) => String::new(),
                };
                println!(
                    "\n{}) [{}] score: {:.4}{}",
                    i + 1,
                    d.id.as_str(),
                    d.score,
                    scores_detail
                );
                if let Some(ref text) = d.text {
                    let snippet = if text.len() > 200 {
                        format!("{}...", safe_truncate_str(text, 200))
                    } else {
                        text.clone()
                    };
                    println!("   Content: {}", snippet);
                }
                if let Some(ref meta) = d.metadata {
                    if !meta.is_empty() {
                        let meta_str: Vec<String> =
                            meta.iter().map(|(k, v)| format!("{}: {}", k, v)).collect();
                        println!("   Metadata: {{{}}}", meta_str.join(", "));
                    }
                }
                if show_explanation {
                    if let Some(ref exp) = d.explanation {
                        println!(
                            "   Explanation: coverage={:.2}, phrase={:.2}, proximity={:.2}, combined={:.4}",
                            exp.token_coverage,
                            exp.phrase_match,
                            exp.proximity,
                            exp.combined_score
                        );
                    }
                }
            }
        }
    }
}

/// Format and display end-to-end pipeline query result with prompt and citations.
pub fn format_pipeline_query_result(res: &PipelineQueryResult, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(res).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("query\tdocuments_retrieved\tcontext_chars\twas_truncated");
            println!(
                "{}\t{}\t{}\t{}",
                res.query,
                res.documents.len(),
                res.context.total_chars,
                res.context.was_truncated
            );
        }
        OutputFormat::Text => {
            println!("=== Pipeline Query: \"{}\" ===", res.query);
            println!(
                "Retrieved: {} document(s), Context Size: {} chars (truncated: {})",
                res.documents.len(),
                res.context.total_chars,
                res.context.was_truncated
            );
            if !res.context.citations.is_empty() {
                println!("Citations:");
                for c in &res.context.citations {
                    let title = c
                        .source
                        .as_deref()
                        .or_else(|| c.metadata.get_string("title"))
                        .unwrap_or("Untitled");
                    println!("  - [{}] {} ({})", c.index, c.doc_id, title);
                }
            }
            println!("\n=== Generated Prompt ===");
            println!("{}", res.prompt);
        }
    }
}

/// Format and display RAG engine statistics and telemetry.
pub fn format_rag_stats(engine: &RagEngine, format: OutputFormat) {
    let cache = engine.semantic_cache_stats();
    let metrics = engine.metrics();
    match format {
        OutputFormat::Json => {
            let json_stats = json!({
                "documents_count": engine.doc_count(),
                "dense_vectors_count": engine.dense_vector_count(),
                "sparse_terms_count": engine.sparse_term_count(),
                "semantic_cache": {
                    "capacity": cache.capacity,
                    "len": cache.len,
                    "hits": cache.hits,
                    "misses": cache.misses,
                    "hit_rate": cache.hit_rate,
                },
                "telemetry": {
                    "total_searches": metrics.total_searches,
                    "cache_hits": metrics.cache_hits,
                    "cache_misses": metrics.cache_misses,
                    "search_latency_micros": {
                        "avg": metrics.search_latency.avg_micros,
                        "min": metrics.search_latency.min_micros,
                        "max": metrics.search_latency.max_micros,
                    }
                }
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&json_stats).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("metric\tvalue");
            println!("documents_count\t{}", engine.doc_count());
            println!("dense_vectors_count\t{}", engine.dense_vector_count());
            println!("sparse_terms_count\t{}", engine.sparse_term_count());
            println!("cache_capacity\t{}", cache.capacity);
            println!("cache_entries\t{}", cache.len);
            println!("cache_hits\t{}", cache.hits);
            println!("cache_misses\t{}", cache.misses);
            println!("cache_hit_rate\t{:.4}", cache.hit_rate);
        }
        OutputFormat::Text => {
            println!("=== FlashStore RAG Telemetry & Statistics ===");
            println!("Indexed Documents:      {}", engine.doc_count());
            println!("Dense Vectors:          {}", engine.dense_vector_count());
            println!("Sparse Terms:           {}", engine.sparse_term_count());
            println!("Semantic Query Cache:");
            println!("  Capacity:             {}", cache.capacity);
            println!("  Entries:              {}", cache.len);
            println!("  Hits:                 {}", cache.hits);
            println!("  Misses:               {}", cache.misses);
            println!("  Hit Rate:             {:.2}%", cache.hit_rate * 100.0);
            println!("Search Telemetry:");
            println!("  Total Searches:       {}", metrics.total_searches);
            println!(
                "  Latency (avg / max):  {:.1} µs / {} µs",
                metrics.search_latency.avg_micros, metrics.search_latency.max_micros
            );
        }
    }
}

/// Format and display Information Retrieval benchmark evaluation summary.
pub fn format_evaluation_summary(summary: &EvaluationSummary, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(summary).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("metric\tvalue");
            println!("sample_count\t{}", summary.sample_count);
            println!("cutoff_k\t{}", summary.k);
            println!("mrr\t{:.4}", summary.mrr);
            println!("ndcg_at_k\t{:.4}", summary.ndcg_at_k);
            println!("precision_at_k\t{:.4}", summary.precision_at_k);
            println!("recall_at_k\t{:.4}", summary.recall_at_k);
            println!("hit_rate_at_k\t{:.4}", summary.hit_rate_at_k);
        }
        OutputFormat::Text => {
            println!("=== RAG IR Retrieval Evaluation (K = {}) ===", summary.k);
            println!("Evaluated Queries:      {}", summary.sample_count);
            println!("Mean Reciprocal Rank:   {:.4}", summary.mrr);
            println!(
                "NDCG@{}:                 {:.4}",
                summary.k, summary.ndcg_at_k
            );
            println!(
                "Precision@{}:            {:.4}",
                summary.k, summary.precision_at_k
            );
            println!(
                "Recall@{}:               {:.4}",
                summary.k, summary.recall_at_k
            );
            println!(
                "Hit Rate@{}:             {:.2}%",
                summary.k,
                summary.hit_rate_at_k * 100.0
            );
        }
    }
}

/// Format and display a single indexed document.
pub fn format_rag_doc(doc: &Document, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(doc).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("doc_id\ttext_len\tchunks_count\thas_embedding");
            println!(
                "{}\t{}\t{}\t{}",
                doc.id.as_str(),
                doc.text.len(),
                doc.chunks.len(),
                doc.embedding.is_some()
            );
        }
        OutputFormat::Text => {
            println!("Document: [{}]", doc.id.as_str());
            println!("Length:   {} chars", doc.text.len());
            println!("Chunks:   {}", doc.chunks.len());
            println!(
                "Vector:   {}",
                if doc.embedding.is_some() {
                    "Indexed"
                } else {
                    "None"
                }
            );
            if !doc.metadata.is_empty() {
                println!("Metadata:");
                for (k, v) in doc.metadata.iter() {
                    println!("  {}: {}", k, v);
                }
            }
            println!("Content:\n{}", doc.text);
        }
    }
}

/// Format and display a list of documents.
pub fn format_rag_doc_list(docs: &[Document], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            let list: Vec<serde_json::Value> = docs
                .iter()
                .map(|d| {
                    json!({
                        "id": d.id.as_str(),
                        "text_length": d.text.len(),
                        "chunks_count": d.chunks.len(),
                        "has_embedding": d.embedding.is_some(),
                        "metadata": d.metadata,
                    })
                })
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&list).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("id\tlength\tchunks\thas_embedding\ttitle");
            for d in docs {
                let title = d.metadata.get_string("title").unwrap_or("-");
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    d.id.as_str(),
                    d.text.len(),
                    d.chunks.len(),
                    d.embedding.is_some(),
                    title
                );
            }
        }
        OutputFormat::Text => {
            if docs.is_empty() {
                println!("(no documents indexed)");
                return;
            }
            println!("=== Indexed Documents (Total: {}) ===", docs.len());
            for (i, d) in docs.iter().enumerate() {
                let title = d
                    .metadata
                    .get_string("title")
                    .map(|t| format!(" \"{}\"", t))
                    .unwrap_or_default();
                println!(
                    "{}) [{}] ({} chars, {} chunks){}",
                    i + 1,
                    d.id.as_str(),
                    d.text.len(),
                    d.chunks.len(),
                    title
                );
            }
        }
    }
}

/// Format and print a list of registered agents.
pub fn format_agent_list(agents: &[AgentDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(agents).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("id\tname\trole\tcapabilities\titerations");
            for a in agents {
                let caps: Vec<String> = a.capabilities.iter().map(|c| c.to_string()).collect();
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    a.id.as_str(),
                    a.name,
                    a.role,
                    caps.join(","),
                    a.max_iterations
                );
            }
        }
        OutputFormat::Text => {
            if agents.is_empty() {
                println!("(no active agents registered)");
                return;
            }
            println!("=== Active Swarm Agents ({}) ===", agents.len());
            for (i, a) in agents.iter().enumerate() {
                let caps: Vec<String> = a.capabilities.iter().map(|c| c.to_string()).collect();
                println!(
                    "{}) [{}] {} (Role: {})",
                    i + 1,
                    a.id.as_str(),
                    a.name,
                    a.role
                );
                println!(
                    "   Capabilities:   {}",
                    if caps.is_empty() {
                        "none".into()
                    } else {
                        caps.join(", ")
                    }
                );
                println!("   Max Iterations: {}", a.max_iterations);
                if !a.system_prompt.is_empty() {
                    let prompt_snippet = safe_truncate_str(&a.system_prompt, 80);
                    let suffix = if a.system_prompt.len() > 80 {
                        "..."
                    } else {
                        ""
                    };
                    println!("   Prompt:         {}{}", prompt_snippet, suffix);
                }
            }
        }
    }
}

/// Format and print a list of workflow tasks.
pub fn format_task_list(tasks: &[AgentTask], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(tasks).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("id\ttitle\tpriority\tstatus\tassigned");
            for t in tasks {
                let assigned = t.assigned_agent.as_ref().map(|a| a.as_str()).unwrap_or("-");
                println!(
                    "{}\t{}\t{}\t{:?}\t{}",
                    t.id.as_str(),
                    t.title,
                    t.priority.as_str(),
                    t.status,
                    assigned
                );
            }
        }
        OutputFormat::Text => {
            if tasks.is_empty() {
                println!("(no tasks found)");
                return;
            }
            println!("=== Swarm Workflow Tasks ({}) ===", tasks.len());
            for (i, t) in tasks.iter().enumerate() {
                let assigned = t
                    .assigned_agent
                    .as_ref()
                    .map(|a| a.as_str())
                    .unwrap_or("unassigned");
                println!(
                    "{}) [{}] \"{}\" | status: {:?} | priority: {} | agent: {}",
                    i + 1,
                    t.id.as_str(),
                    t.title,
                    t.status,
                    t.priority.as_str(),
                    assigned
                );
                let desc_truncated = safe_truncate_str(&t.description, 100);
                let desc_suffix = if t.description.len() > 100 { "..." } else { "" };
                println!("   Desc: {}{}", desc_truncated, desc_suffix);
                if let Some(ref out) = t.output_artifacts {
                    let out_str = out.to_string();
                    let out_truncated = safe_truncate_str(&out_str, 80);
                    let out_suffix = if out_str.len() > 80 { "..." } else { "" };
                    println!("   Out:  {}{}", out_truncated, out_suffix);
                }
            }
        }
    }
}

/// Format and print detailed task metadata and execution history.
pub fn format_task_detail(task: &AgentTask, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(task).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            let assigned = task
                .assigned_agent
                .as_ref()
                .map(|a| a.as_str())
                .unwrap_or("-");
            println!(
                "{}\t{}\t{}\t{:?}\t{}",
                task.id.as_str(),
                task.title,
                task.priority.as_str(),
                task.status,
                assigned
            );
        }
        OutputFormat::Text => {
            println!("=== Task Detail: [{}] ===", task.id.as_str());
            println!("Title:       {}", task.title);
            println!("Status:      {:?}", task.status);
            println!("Priority:    {}", task.priority.as_str());
            println!(
                "Assigned:    {}",
                task.assigned_agent
                    .as_ref()
                    .map(|a| a.as_str())
                    .unwrap_or("(none)")
            );
            println!("Description: {}", task.description);
            if !task.input_context.is_null() {
                println!("Input:       {}", task.input_context);
            }
            if let Some(ref output) = task.output_artifacts {
                println!("Output:      {}", output);
            }
            if let Some(ref err) = task.error_message {
                println!("Error:       {}", err);
            }
            println!("Created At:  {}", task.created_at);
            println!("Updated At:  {}", task.updated_at);
        }
    }
}

/// Format and print execution report of a single task.
pub fn format_task_report(report: &TaskExecutionReport, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!(
                "{}\t{}\t{:?}\t{}\t{}",
                report.task_id.as_str(),
                report.assigned_agent.as_str(),
                report.status,
                report.execution_time_ms,
                report.tool_calls_executed
            );
        }
        OutputFormat::Text => {
            println!("=== Task Execution Report ===");
            println!("Task ID:             {}", report.task_id.as_str());
            println!("Assigned Agent:      {}", report.assigned_agent.as_str());
            println!("Status:              {:?}", report.status);
            println!("Execution Time:      {} ms", report.execution_time_ms);
            println!("Routing:             {}", report.routing_decision.rationale);
            println!("Tool Calls:          {}", report.tool_calls_executed);
            println!("Reflection Passes:   {}", report.reflection_iterations);
            if let Some(ref verdict) = report.reflection_verdict {
                println!("Reflection Verdict:  {:?}", verdict);
            }
            if let Some(ref out) = report.output {
                println!(
                    "Output:\n{}",
                    serde_json::to_string_pretty(out).unwrap_or_default()
                );
            }
            if let Some(ref err) = report.error {
                println!("Error:               {}", err);
            }
        }
    }
}

/// Format and print summary of full workflow execution.
pub fn format_workflow_summary(summary: &WorkflowSummary, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(summary).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!(
                "{}\t{:?}\t{}\t{}\t{}\t{}",
                summary.workflow_id,
                summary.status,
                summary.total_tasks,
                summary.completed_tasks,
                summary.failed_tasks,
                summary.total_duration_ms
            );
        }
        OutputFormat::Text => {
            println!("=== Workflow Execution Summary ===");
            println!("Workflow ID:     {}", summary.workflow_id);
            println!("Status:          {:?}", summary.status);
            println!("Total Tasks:     {}", summary.total_tasks);
            println!("Completed Tasks: {}", summary.completed_tasks);
            println!("Failed Tasks:    {}", summary.failed_tasks);
            println!("Tool Calls:      {}", summary.total_tool_calls);
            println!("Messages:        {}", summary.total_messages);
            println!("Duration:        {} ms", summary.total_duration_ms);
            println!("\nTask Breakdown:");
            for r in &summary.reports {
                println!(
                    "  - [{}] agent: {}, status: {:?}, time: {}ms",
                    r.task_id.as_str(),
                    r.assigned_agent.as_str(),
                    r.status,
                    r.execution_time_ms
                );
            }
        }
    }
}

/// Format and print list of registered tools.
pub fn format_tools_list(tools: &[ToolDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(tools).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("name\tdescription\tparameters_count\tdeterministic\ttimeout_ms");
            for t in tools {
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    t.name,
                    t.description,
                    t.parameters.len(),
                    t.is_deterministic,
                    t.timeout_ms
                );
            }
        }
        OutputFormat::Text => {
            if tools.is_empty() {
                println!("(no registered tools)");
                return;
            }
            println!("=== Registered Swarm Tools ({}) ===", tools.len());
            for (i, t) in tools.iter().enumerate() {
                println!("{}) Tool: '{}'", i + 1, t.name);
                println!("   Description: {}", t.description);
                if !t.parameters.is_empty() {
                    let param_strs: Vec<String> = t
                        .parameters
                        .iter()
                        .map(|p| {
                            let req = if p.required { "*" } else { "" };
                            format!("{}{}: {:?}", p.name, req, p.param_type)
                        })
                        .collect();
                    println!("   Parameters:  {}", param_strs.join(", "));
                }
            }
        }
    }
}

/// Format and print output of a tool execution.
pub fn format_tool_output(output: &ToolOutput, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(output).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!(
                "{}\t{}\t{}\t{}\t{}",
                output.call_id,
                output.tool_name,
                output.success,
                output.execution_time_ms,
                output.result
            );
        }
        OutputFormat::Text => {
            println!("=== Tool Output: '{}' ===", output.tool_name);
            println!("Call ID:        {}", output.call_id);
            println!("Success:        {}", output.success);
            println!("Execution Time: {} ms", output.execution_time_ms);
            if let Some(ref err) = output.error {
                println!("Error:          {}", err);
            }
            println!(
                "Result:\n{}",
                serde_json::to_string_pretty(&output.result).unwrap_or_default()
            );
        }
    }
}

/// Format and print episodic memory entries.
pub fn format_agent_memories(memories: &[ScoredMemory], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(memories).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("id\tagent\tscore\timportance\tcontent");
            for m in memories {
                println!(
                    "{}\t{}\t{:.4}\t{:.2}\t{}",
                    m.memory.id,
                    m.memory.agent_id.as_str(),
                    m.score,
                    m.memory.importance,
                    m.memory.content
                );
            }
        }
        OutputFormat::Text => {
            if memories.is_empty() {
                println!("(no memories found)");
                return;
            }
            println!("=== Recalled Swarm Memories ({}) ===", memories.len());
            for (i, m) in memories.iter().enumerate() {
                println!(
                    "{}) [{}] Agent: '{}' (Score: {:.4}, Imp: {:.2})",
                    i + 1,
                    m.memory.id,
                    m.memory.agent_id.as_str(),
                    m.score,
                    m.memory.importance
                );
                if !m.memory.tags.is_empty() {
                    println!("   Tags:    {}", m.memory.tags.join(", "));
                }
                println!("   Content: {}", m.memory.content);
            }
        }
    }
}

/// Format and print agent telemetry metrics snapshot.
pub fn format_agent_metrics(metrics: &AgentMetricsSnapshot, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(metrics).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!(
                "{}\t{}\t{}\t{:.2}\t{}\t{}\t{}",
                metrics.tasks_submitted,
                metrics.tasks_completed,
                metrics.tasks_failed,
                metrics.task_success_rate * 100.0,
                metrics.total_tool_calls,
                metrics.successful_tool_calls,
                metrics.total_reflection_passes
            );
        }
        OutputFormat::Text => {
            println!("=== Swarm Telemetry & Metrics ===");
            println!("Tasks Submitted:     {}", metrics.tasks_submitted);
            println!("Tasks Completed:     {}", metrics.tasks_completed);
            println!("Tasks Failed:        {}", metrics.tasks_failed);
            println!("Tasks Preempted:     {}", metrics.tasks_preempted);
            println!(
                "Success Rate:        {:.2}%",
                metrics.task_success_rate * 100.0
            );
            println!(
                "Task Latency (avg):  {:.2} ms",
                metrics.task_execution_latency.avg_ms
            );
            println!(
                "Task Latency (max):  {:.2} ms",
                metrics.task_execution_latency.max_ms
            );
            println!("Total Tool Calls:    {}", metrics.total_tool_calls);
            println!(
                "Tool Success Rate:   {:.2}%",
                metrics.tool_success_rate * 100.0
            );
            println!(
                "Tool Latency (avg):  {:.2} ms",
                metrics.tool_execution_latency.avg_ms
            );
            println!("Total Reflections:   {}", metrics.total_reflection_passes);
            println!(
                "Reflection Approval: {:.2}%",
                metrics.reflection_approval_rate * 100.0
            );
            println!("Episodic Records:    {}", metrics.episodic_records);
            println!("Episodic Recalls:    {}", metrics.episodic_recalls);
            println!(
                "Blackboard Ops:      {} writes, {} reads",
                metrics.blackboard_writes, metrics.blackboard_reads
            );
        }
    }
}

/// Format and print list of registered MCP tools.
pub fn format_mcp_tools(tools: &[McpToolDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(tools).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("name\tdescription\thas_input_schema");
            for t in tools {
                let has_schema = !t.input_schema.is_null();
                println!(
                    "{}\t{}\t{}",
                    t.name,
                    t.description.as_deref().unwrap_or("-"),
                    has_schema
                );
            }
        }
        OutputFormat::Text => {
            if tools.is_empty() {
                println!("(no registered MCP tools)");
                return;
            }
            println!("=== Registered MCP Tools ({}) ===", tools.len());
            for (i, t) in tools.iter().enumerate() {
                println!("{}) Tool: '{}'", i + 1, t.name);
                if let Some(desc) = &t.description {
                    println!("   Description: {}", desc);
                }
                if !t.input_schema.is_null() {
                    let schema_str = serde_json::to_string(&t.input_schema).unwrap_or_default();
                    println!("   Input Schema: {}", safe_truncate_str(&schema_str, 80));
                }
            }
        }
    }
}

/// Format and print output of an MCP tool execution.
pub fn format_mcp_tool_result(result: &McpToolResult, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(result).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("is_error\tcontent_type\tcontent_text");
            let err = result.is_error.unwrap_or(false);
            for c in &result.content {
                match c {
                    McpContent::Text { text } => {
                        println!("{}\ttext\t{}", err, text.replace('\n', " "));
                    }
                    McpContent::Image { mime_type, .. } => {
                        println!("{}\timage\t[{} image data]", err, mime_type);
                    }
                    McpContent::Resource { resource } => {
                        println!("{}\tresource\t{}", err, resource);
                    }
                }
            }
        }
        OutputFormat::Text => {
            let status = if result.is_error.unwrap_or(false) {
                "ERROR"
            } else {
                "SUCCESS"
            };
            println!("=== MCP Tool Execution [{}] ===", status);
            for (i, c) in result.content.iter().enumerate() {
                match c {
                    McpContent::Text { text } => {
                        if result.content.len() > 1 {
                            println!("[Content #{}]\n{}", i + 1, text);
                        } else {
                            println!("{}", text);
                        }
                    }
                    McpContent::Image { mime_type, data } => {
                        println!(
                            "[Image Content #{}: {} ({} bytes base64)]",
                            i + 1,
                            mime_type,
                            data.len()
                        );
                    }
                    McpContent::Resource { resource } => {
                        println!("[Embedded Resource #{}]\n{}", i + 1, resource);
                    }
                }
            }
        }
    }
}

/// Format and print list of available MCP resources.
pub fn format_mcp_resources(resources: &[McpResourceDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(resources).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("uri\tname\tmime_type\tdescription");
            for r in resources {
                println!(
                    "{}\t{}\t{}\t{}",
                    r.uri,
                    r.name,
                    r.mime_type.as_deref().unwrap_or("-"),
                    r.description.as_deref().unwrap_or("-")
                );
            }
        }
        OutputFormat::Text => {
            if resources.is_empty() {
                println!("(no available MCP resources)");
                return;
            }
            println!("=== Available MCP Resources ({}) ===", resources.len());
            for (i, r) in resources.iter().enumerate() {
                let mime = r.mime_type.as_deref().unwrap_or("unknown");
                println!("{}) Resource: [{}] ({})", i + 1, r.name, mime);
                println!("   URI:         {}", r.uri);
                if let Some(desc) = &r.description {
                    println!("   Description: {}", desc);
                }
            }
        }
    }
}

/// Format and print content of an MCP resource.
pub fn format_mcp_resource_contents(contents: &[McpResourceContent], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(contents).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("uri\tmime_type\ttext_or_blob");
            for c in contents {
                let mime = c.mime_type.as_deref().unwrap_or("-");
                let body = if let Some(txt) = &c.text {
                    txt.replace('\n', " ")
                } else if let Some(b) = &c.blob {
                    format!("[blob {} bytes]", b.len())
                } else {
                    "-".into()
                };
                println!("{}\t{}\t{}", c.uri, mime, body);
            }
        }
        OutputFormat::Text => {
            if contents.is_empty() {
                println!("(empty resource content)");
                return;
            }
            for (i, c) in contents.iter().enumerate() {
                let mime = c.mime_type.as_deref().unwrap_or("text/plain");
                println!("=== Resource Content #{}: {} [{}] ===", i + 1, c.uri, mime);
                if let Some(txt) = &c.text {
                    println!("{}", txt);
                } else if let Some(b) = &c.blob {
                    println!("[Binary blob: {} base64 chars]", b.len());
                } else {
                    println!("(null content)");
                }
            }
        }
    }
}

/// Format and print list of registered MCP prompts.
pub fn format_mcp_prompts(prompts: &[McpPromptDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(prompts).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("name\tdescription\targuments_count");
            for p in prompts {
                let args_len = p.arguments.as_ref().map(|a| a.len()).unwrap_or(0);
                println!(
                    "{}\t{}\t{}",
                    p.name,
                    p.description.as_deref().unwrap_or("-"),
                    args_len
                );
            }
        }
        OutputFormat::Text => {
            if prompts.is_empty() {
                println!("(no registered MCP prompt templates)");
                return;
            }
            println!(
                "=== Registered MCP Prompt Templates ({}) ===",
                prompts.len()
            );
            for (i, p) in prompts.iter().enumerate() {
                println!("{}) Prompt: '{}'", i + 1, p.name);
                if let Some(desc) = &p.description {
                    println!("   Description: {}", desc);
                }
                if let Some(args) = &p.arguments {
                    if !args.is_empty() {
                        let arg_strs: Vec<String> = args
                            .iter()
                            .map(|a| {
                                let req = if a.required.unwrap_or(false) { "*" } else { "" };
                                format!("{}{}", a.name, req)
                            })
                            .collect();
                        println!("   Arguments:   {}", arg_strs.join(", "));
                    }
                }
            }
        }
    }
}

/// Format and print result of an MCP get-prompt call.
pub fn format_mcp_prompt_result(result: &McpGetPromptResult, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(result).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("role\tcontent_type\tcontent");
            for m in &result.messages {
                match &m.content {
                    McpContent::Text { text } => {
                        println!("{}\ttext\t{}", m.role, text.replace('\n', " "));
                    }
                    McpContent::Image { mime_type, .. } => {
                        println!("{}\timage\t[{} image]", m.role, mime_type);
                    }
                    McpContent::Resource { resource } => {
                        println!("{}\tresource\t{}", m.role, resource);
                    }
                }
            }
        }
        OutputFormat::Text => {
            if let Some(desc) = &result.description {
                println!("=== Rendered Prompt: {} ===", desc);
            } else {
                println!(
                    "=== Rendered Prompt Messages ({}) ===",
                    result.messages.len()
                );
            }
            for (i, m) in result.messages.iter().enumerate() {
                println!("[Message #{} - Role: {}]", i + 1, m.role);
                match &m.content {
                    McpContent::Text { text } => {
                        println!("{}", text);
                    }
                    McpContent::Image { mime_type, .. } => {
                        println!("[Image: {}]", mime_type);
                    }
                    McpContent::Resource { resource } => {
                        println!("[Resource: {}]", resource);
                    }
                }
                println!();
            }
        }
    }
}

/// Format and print MCP server info and capabilities.
pub fn format_mcp_server_info(info: &serde_json::Value, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(info).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            if let Some(obj) = info.as_object() {
                println!("metric\tvalue");
                for (k, v) in obj {
                    println!("{}\t{}", k, v);
                }
            }
        }
        OutputFormat::Text => {
            println!("=== FlashStore MCP Server Information ===");
            if let Some(obj) = info.as_object() {
                for (k, v) in obj {
                    println!("{:<24} {}", format!("{}:", k), v);
                }
            }
        }
    }
}

/// Format and display a list of registered feature view schemas.
pub fn format_feature_views(views: &[FeatureViewDefinition], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(views).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("id\tentity_key\tfeatures\tttl_seconds\tdescription");
            for v in views {
                println!(
                    "{}\t{}\t{}\t{}\t{}",
                    v.id,
                    v.entity_key,
                    v.features.len(),
                    v.ttl_seconds
                        .map(|t| t.to_string())
                        .unwrap_or_else(|| "none".into()),
                    v.description.as_deref().unwrap_or("")
                );
            }
        }
        OutputFormat::Text => {
            println!("=== Registered Feature Views ({}) ===", views.len());
            if views.is_empty() {
                println!("(no registered feature views)");
            } else {
                for (i, v) in views.iter().enumerate() {
                    let ttl_str = match v.ttl_seconds {
                        Some(t) => format!("ttl: {}s", t),
                        None => "ttl: none".into(),
                    };
                    let desc = v.description.as_deref().unwrap_or("no description");
                    println!(
                        "{}) [{}] entity_key: '{}', features: {}, {} - {}",
                        i + 1,
                        v.id,
                        v.entity_key,
                        v.features.len(),
                        ttl_str,
                        desc
                    );
                }
            }
        }
    }
}

/// Format and display full details of a single feature view schema.
pub fn format_feature_view_detail(view: &FeatureViewDefinition, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(view).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\tfeature_name\tdata_type\tis_nullable\tdescription");
            for f in &view.features {
                println!(
                    "{}\t{}\t{:?}\t{}\t{}",
                    view.id,
                    f.name,
                    f.data_type,
                    f.is_nullable,
                    f.description.as_deref().unwrap_or("")
                );
            }
        }
        OutputFormat::Text => {
            println!("=== Feature View: {} ===", view.id);
            println!("Entity Key:   {}", view.entity_key);
            println!(
                "TTL:          {}",
                view.ttl_seconds
                    .map(|t| format!("{} seconds", t))
                    .unwrap_or_else(|| "none (infinite)".into())
            );
            if let Some(desc) = &view.description {
                println!("Description:  {}", desc);
            }
            if !view.tags.is_empty() {
                println!("Tags:         {:?}", view.tags);
            }
            println!("Features ({}):", view.features.len());
            for f in &view.features {
                let nullable_tag = if f.is_nullable { " (nullable)" } else { "" };
                let desc = f
                    .description
                    .as_ref()
                    .map(|d| format!(" - {}", d))
                    .unwrap_or_default();
                println!(
                    "  * {:<20} [{:?}]{}{}",
                    f.name, f.data_type, nullable_tag, desc
                );
            }
        }
    }
}

/// Format and display online serving feature responses.
pub fn format_online_feature_response(res: &OnlineFeatureResponse, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(res).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\tentity_id\tfeature_name\tvalue\ttimestamp");
            for rec in &res.records {
                for (fname, fval) in &rec.values {
                    println!(
                        "{}\t{}\t{}\t{}\t{}",
                        res.view_id, rec.entity_id, fname, fval, rec.timestamp_millis
                    );
                }
            }
        }
        OutputFormat::Text => {
            println!(
                "=== Online Feature Serving: {} (latency: {} µs) ===",
                res.view_id, res.latency_micros
            );
            if res.records.is_empty() && res.missing_keys.is_empty() {
                println!("(no feature records returned)");
            } else {
                for rec in &res.records {
                    println!(
                        "Entity: {} (timestamp: {})",
                        rec.entity_id, rec.timestamp_millis
                    );
                    for (fname, fval) in &rec.values {
                        println!("  {:<20} = {}", fname, fval);
                    }
                }
                if !res.missing_keys.is_empty() {
                    let missing: Vec<&str> = res.missing_keys.iter().map(|k| k.as_str()).collect();
                    println!("Missing / Expired Entities: {}", missing.join(", "));
                }
            }
        }
    }
}

/// Format and display historical columnar feature responses.
pub fn format_historical_feature_response(res: &HistoricalFeatureResponse, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(res).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\ttotal_rows\trow_groups");
            println!(
                "{}\t{}\t{}",
                res.view_id,
                res.total_rows,
                res.row_groups.len()
            );
        }
        OutputFormat::Text => {
            println!("=== Historical Feature Retrieval: {} ===", res.view_id);
            println!("Total Rows Retrieved: {}", res.total_rows);
            println!("Columnar Row Groups:  {}", res.row_groups.len());
            for (i, rg) in res.row_groups.iter().enumerate() {
                println!(
                    "  RowGroup #{}: {} rows, {} columns, {} bytes",
                    i + 1,
                    rg.metadata.num_rows,
                    rg.columns.len(),
                    rg.metadata.total_byte_size
                );
            }
        }
    }
}

/// Format and display a slice of feature records (e.g., from streaming pipeline output).
pub fn format_feature_records(records: &[FeatureRecord], format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(records).unwrap_or_else(|_| "[]".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\tentity_id\ttimestamp\tfeature_name\tvalue");
            for rec in records {
                for (fname, fval) in &rec.values {
                    println!(
                        "{}\t{}\t{}\t{}\t{}",
                        rec.view_id, rec.entity_id, rec.timestamp_millis, fname, fval
                    );
                }
            }
        }
        OutputFormat::Text => {
            println!("=== Feature Records ({}) ===", records.len());
            if records.is_empty() {
                println!("(no records emitted)");
            } else {
                for (i, rec) in records.iter().enumerate() {
                    println!(
                        "{}) [{}] Entity: {} (timestamp: {})",
                        i + 1,
                        rec.view_id,
                        rec.entity_id,
                        rec.timestamp_millis
                    );
                    for (k, v) in &rec.values {
                        println!("     * {:<16} = {}", k, v);
                    }
                }
            }
        }
    }
}

/// Format and display a feature synchronization report.
pub fn format_feature_sync_report(report: &SyncReport, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\trows_synced\tduration_ms\tstatus");
            println!(
                "{}\t{}\t{}\t{}",
                report.view_id, report.rows_synced, report.duration_ms, report.status
            );
        }
        OutputFormat::Text => {
            println!("=== Feature Sync Report: {} ===", report.view_id);
            println!("Rows Synchronized:   {}", report.rows_synced);
            println!("Execution Duration:  {} ms", report.duration_ms);
            println!("Operational Status:  {}", report.status);
        }
    }
}

/// Format and display an online-offline consistency report.
pub fn format_feature_consistency_report(report: &ConsistencyReport, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("view_id\tis_consistent\tonline_count\toffline_count\tmatching_count");
            println!(
                "{}\t{}\t{}\t{}\t{}",
                report.view_id,
                report.is_consistent,
                report.online_count,
                report.offline_count,
                report.matching_count
            );
        }
        OutputFormat::Text => {
            println!("=== Feature Parity & Consistency: {} ===", report.view_id);
            println!(
                "Consistent:          {}",
                if report.is_consistent {
                    "YES (100% parity)"
                } else {
                    "NO (drift/mismatch)"
                }
            );
            println!("Online Entities:     {}", report.online_count);
            println!("Offline Entities:    {}", report.offline_count);
            println!("Matching Entities:   {}", report.matching_count);
            if !report.missing_in_offline.is_empty() {
                let ids: Vec<&str> = report
                    .missing_in_offline
                    .iter()
                    .map(|e| e.as_str())
                    .collect();
                println!("Missing in Offline:  {}", ids.join(", "));
            }
            if !report.missing_in_online.is_empty() {
                let ids: Vec<&str> = report
                    .missing_in_online
                    .iter()
                    .map(|e| e.as_str())
                    .collect();
                println!("Missing in Online:   {}", ids.join(", "));
            }
        }
    }
}

/// Format and display feature store metrics and latency summaries.
pub fn format_feature_metrics(metrics: &FeatureMetricsSnapshot, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(metrics).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("metric\tvalue");
            println!("uptime_seconds\t{}", metrics.uptime_seconds);
            println!("online_reads\t{}", metrics.online_reads);
            println!("online_writes\t{}", metrics.online_writes);
            println!("records_ingested\t{}", metrics.records_ingested);
            println!("batches_ingested\t{}", metrics.batches_ingested);
            println!("cache_hits\t{}", metrics.cache_hits);
            println!("cache_misses\t{}", metrics.cache_misses);
            println!("cache_hit_rate\t{:.4}", metrics.cache_hit_rate);
            println!("window_emits\t{}", metrics.window_emits);
            println!("drift_alerts\t{}", metrics.drift_alerts);
            println!("read_latency_avg_ms\t{:.3}", metrics.read_latency.avg_ms);
            println!("write_latency_avg_ms\t{:.3}", metrics.write_latency.avg_ms);
            println!("batch_latency_avg_ms\t{:.3}", metrics.batch_latency.avg_ms);
        }
        OutputFormat::Text => {
            println!("=== Feature Store Telemetry & Metrics ===");
            println!("Uptime:              {} seconds", metrics.uptime_seconds);
            println!("Online Reads:        {}", metrics.online_reads);
            println!("Online Writes:       {}", metrics.online_writes);
            println!("Records Ingested:    {}", metrics.records_ingested);
            println!("Batches Ingested:    {}", metrics.batches_ingested);
            println!(
                "Cache Hits / Misses: {} / {} ({:.2}% hit rate)",
                metrics.cache_hits,
                metrics.cache_misses,
                metrics.cache_hit_rate * 100.0
            );
            println!("Window Emits:        {}", metrics.window_emits);
            println!("Drift Alerts:        {}", metrics.drift_alerts);
            println!(
                "Read Latency:        avg: {:.3}ms, min: {:.3}ms, max: {:.3}ms",
                metrics.read_latency.avg_ms,
                metrics.read_latency.min_ms,
                metrics.read_latency.max_ms
            );
            println!(
                "Write Latency:       avg: {:.3}ms, min: {:.3}ms, max: {:.3}ms",
                metrics.write_latency.avg_ms,
                metrics.write_latency.min_ms,
                metrics.write_latency.max_ms
            );
            println!(
                "Batch Latency:       avg: {:.3}ms, min: {:.3}ms, max: {:.3}ms",
                metrics.batch_latency.avg_ms,
                metrics.batch_latency.min_ms,
                metrics.batch_latency.max_ms
            );
        }
    }
}

/// Format and display a statistical drift detection report.
pub fn format_drift_report(report: &DriftReport, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("feature\tz_score\tdrifted");
            for (fname, score) in &report.drift_scores {
                let is_drift = report.drifted_features.contains(fname);
                println!("{}\t{:.4}\t{}", fname, score, is_drift);
            }
        }
        OutputFormat::Text => {
            println!("=== Feature Distribution Drift Report ===");
            println!("Features Checked:    {}", report.total_features_checked);
            println!("Detection Threshold: z-score > {:.2}", report.threshold);
            println!(
                "Drift Detected:      {}",
                if report.is_drift_detected() {
                    "YES (STATISTICAL SHIFT)"
                } else {
                    "NO (STABLE)"
                }
            );
            if !report.drift_scores.is_empty() {
                println!("Feature Z-Scores:");
                for (fname, score) in &report.drift_scores {
                    let flag = if report.drifted_features.contains(fname) {
                        " [DRIFTED]"
                    } else {
                        ""
                    };
                    println!("  * {:<20} z-score = {:.4}{}", fname, score, flag);
                }
            }
            if !report.warnings.is_empty() {
                println!("Warnings:");
                for w in &report.warnings {
                    println!("  ! {}", w);
                }
            }
        }
    }
}

/// Format and display a feature store snapshot summary.
pub fn format_feature_snapshot_summary(snapshot: &FeatureStoreSnapshot, format: OutputFormat) {
    match format {
        OutputFormat::Json => {
            println!(
                "{}",
                serde_json::to_string_pretty(snapshot).unwrap_or_else(|_| "{}".into())
            );
        }
        OutputFormat::Tsv => {
            println!("name\ttimestamp\tviews\trecords");
            println!(
                "{}\t{}\t{}\t{}",
                snapshot.name,
                snapshot.timestamp_millis,
                snapshot.views.len(),
                snapshot.records.len()
            );
        }
        OutputFormat::Text => {
            println!("=== Feature Store Snapshot: {} ===", snapshot.name);
            println!("Creation Timestamp:  {}", snapshot.timestamp_millis);
            println!("Saved Feature Views: {}", snapshot.views.len());
            for v in &snapshot.views {
                println!("  * view: {} (entity: {})", v.id, v.entity_key);
            }
            println!("Persisted Records:   {}", snapshot.records.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;

    #[test]
    fn test_format_stats_structure() {
        let stats = Stats {
            active_memtable_size: 1024,
            immutable_memtables_count: 2,
            levels_file_count: vec![3, 1, 0, 0],
        };
        format_stats(&stats, OutputFormat::Json);
        format_stats(&stats, OutputFormat::Tsv);
        format_stats(&stats, OutputFormat::Text);
    }

    #[test]
    fn test_format_kv_pairs_output() {
        let pairs = vec![
            (Bytes::from_static(b"k1"), Bytes::from_static(b"v1")),
            (Bytes::from_static(b"k2"), Bytes::from_static(b"v2")),
        ];
        format_kv_pairs(&pairs, OutputFormat::Json, false);
        format_kv_pairs(&pairs, OutputFormat::Tsv, false);
        format_kv_pairs(&pairs, OutputFormat::Text, false);
    }

    #[test]
    fn test_format_rag_results_and_documents() {
        use crate::rag::{DocumentId, DocumentMetadata, RagConfig};

        let mut meta = DocumentMetadata::new();
        meta.insert("title", "Test Title");
        meta.insert("author", "Zein");

        let doc = Document {
            id: DocumentId::new("doc_100"),
            text: "This is test document text for CLI formatting tests.".into(),
            embedding: None,
            metadata: meta.clone(),
            chunks: Vec::new(),
            created_at: 0,
            updated_at: 0,
        };

        format_rag_doc(&doc, OutputFormat::Json);
        format_rag_doc(&doc, OutputFormat::Tsv);
        format_rag_doc(&doc, OutputFormat::Text);

        format_rag_doc_list(std::slice::from_ref(&doc), OutputFormat::Json);
        format_rag_doc_list(std::slice::from_ref(&doc), OutputFormat::Tsv);
        format_rag_doc_list(std::slice::from_ref(&doc), OutputFormat::Text);
        format_rag_doc_list(&[], OutputFormat::Text);

        let hit = ScoredDocument {
            id: DocumentId::new("doc_100"),
            score: 0.95,
            dense_score: Some(0.92),
            sparse_score: Some(0.88),
            text: Some("This is test document text.".into()),
            metadata: Some(meta),
            explanation: None,
        };

        format_rag_results(std::slice::from_ref(&hit), OutputFormat::Json, true);
        format_rag_results(std::slice::from_ref(&hit), OutputFormat::Tsv, true);
        format_rag_results(std::slice::from_ref(&hit), OutputFormat::Text, true);
        format_rag_results(&[], OutputFormat::Text, false);

        let engine = RagEngine::new(RagConfig::default());
        format_rag_stats(&engine, OutputFormat::Json);
        format_rag_stats(&engine, OutputFormat::Tsv);
        format_rag_stats(&engine, OutputFormat::Text);

        let summary = EvaluationSummary {
            sample_count: 5,
            k: 5,
            mrr: 0.85,
            precision_at_k: 0.8,
            recall_at_k: 0.9,
            ndcg_at_k: 0.87,
            hit_rate_at_k: 1.0,
        };
        format_evaluation_summary(&summary, OutputFormat::Json);
        format_evaluation_summary(&summary, OutputFormat::Tsv);
        format_evaluation_summary(&summary, OutputFormat::Text);
    }

    #[test]
    fn test_format_agent_structures() {
        use crate::agent::{
            AgentCapability, AgentDefinition, AgentId, AgentRole, AgentTask, EpisodicMemoryEntry,
            LatencySummary, ReflectionVerdict, RoutingDecision, RoutingStrategy, TaskPriority,
            TaskStatus, ToolParamType, ToolParameter, WorkflowStatus,
        };

        let agent = AgentDefinition::builder("coder_1", AgentRole::Coder)
            .name("Coder Alpha")
            .capability(AgentCapability::CodeExecution)
            .capability(AgentCapability::ToolCalling)
            .system_prompt("You are a professional software engineer.")
            .max_iterations(5)
            .build();

        format_agent_list(std::slice::from_ref(&agent), OutputFormat::Json);
        format_agent_list(std::slice::from_ref(&agent), OutputFormat::Tsv);
        format_agent_list(&[agent], OutputFormat::Text);
        format_agent_list(&[], OutputFormat::Text);

        let mut task = AgentTask::builder("task_001", "Quicksort")
            .description("Implement quicksort in Rust")
            .priority(TaskPriority::High)
            .build();
        task.assign(AgentId::new("coder_1"));

        format_task_list(std::slice::from_ref(&task), OutputFormat::Json);
        format_task_list(std::slice::from_ref(&task), OutputFormat::Tsv);
        format_task_list(std::slice::from_ref(&task), OutputFormat::Text);
        format_task_list(&[], OutputFormat::Text);

        format_task_detail(&task, OutputFormat::Json);
        format_task_detail(&task, OutputFormat::Tsv);
        format_task_detail(&task, OutputFormat::Text);

        let report = TaskExecutionReport {
            task_id: task.id.clone(),
            assigned_agent: AgentId::new("coder_1"),
            status: TaskStatus::Completed,
            routing_decision: RoutingDecision::new(
                task.id.clone(),
                AgentId::new("coder_1"),
                RoutingStrategy::Adaptive,
                0.95,
                "Best match for code",
            ),
            tool_calls_executed: 2,
            reflection_iterations: 1,
            reflection_verdict: Some(ReflectionVerdict::Approved),
            output: Some(json!({"result_text": "Fn implemented"})),
            execution_time_ms: 120,
            error: None,
        };

        format_task_report(&report, OutputFormat::Json);
        format_task_report(&report, OutputFormat::Tsv);
        format_task_report(&report, OutputFormat::Text);

        let summary = WorkflowSummary {
            workflow_id: "wf_1".into(),
            status: WorkflowStatus::Succeeded,
            total_tasks: 1,
            completed_tasks: 1,
            failed_tasks: 0,
            total_tool_calls: 2,
            total_messages: 5,
            total_duration_ms: 150,
            reports: vec![report],
        };

        format_workflow_summary(&summary, OutputFormat::Json);
        format_workflow_summary(&summary, OutputFormat::Tsv);
        format_workflow_summary(&summary, OutputFormat::Text);

        let tool = ToolDefinition::new("calculator", "Performs math calculations").with_parameter(
            ToolParameter {
                name: "expression".into(),
                description: "Math string".into(),
                param_type: ToolParamType::String,
                required: true,
                default_value: None,
            },
        );

        format_tools_list(&[tool], OutputFormat::Json);
        format_tools_list(&[], OutputFormat::Text);

        let tool_out = ToolOutput::success("call_1", "calculator", json!({"value": 42}), 5);
        format_tool_output(&tool_out, OutputFormat::Json);
        format_tool_output(&tool_out, OutputFormat::Tsv);
        format_tool_output(&tool_out, OutputFormat::Text);

        let entry = EpisodicMemoryEntry::new(
            AgentId::new("coder_1"),
            "Recalled solution for quicksort",
            0.85,
        )
        .with_task_id(task.id)
        .with_tags(vec!["algo".into()]);

        let scored = ScoredMemory {
            memory: entry,
            score: 0.92,
            recency_score: 0.95,
            importance_score: 0.85,
            relevance_score: 0.90,
        };

        format_agent_memories(&[scored], OutputFormat::Json);
        format_agent_memories(&[], OutputFormat::Text);

        let metrics = AgentMetricsSnapshot {
            tasks_submitted: 10,
            tasks_completed: 9,
            tasks_failed: 1,
            tasks_preempted: 0,
            task_success_rate: 0.9,
            task_execution_latency: LatencySummary::default(),
            total_routing_decisions: 10,
            preemptive_routings: 0,
            fallback_routings: 1,
            avg_routing_confidence: 0.95,
            total_tool_calls: 15,
            successful_tool_calls: 14,
            failed_tool_calls: 1,
            tool_success_rate: 0.933,
            tool_execution_latency: LatencySummary::default(),
            tool_usage_by_name: std::collections::HashMap::new(),
            total_reflection_passes: 8,
            approved_reflections: 7,
            revision_reflections: 1,
            rejected_reflections: 0,
            escalated_reflections: 0,
            reflection_approval_rate: 0.875,
            avg_reflection_iterations: 1.1,
            blackboard_reads: 20,
            blackboard_writes: 15,
            episodic_records: 10,
            episodic_recalls: 5,
        };

        format_agent_metrics(&metrics, OutputFormat::Json);
        format_agent_metrics(&metrics, OutputFormat::Tsv);
        format_agent_metrics(&metrics, OutputFormat::Text);
    }

    #[test]
    fn test_format_mcp_structures() {
        use crate::mcp::{McpPromptArgument, McpPromptMessage};

        let tools = vec![McpToolDefinition::new(
            "flash_get",
            "Get key",
            json!({"type": "object", "properties": {"key": {"type": "string"}}}),
        )];
        format_mcp_tools(&tools, OutputFormat::Json);
        format_mcp_tools(&tools, OutputFormat::Tsv);
        format_mcp_tools(&tools, OutputFormat::Text);
        format_mcp_tools(&[], OutputFormat::Text);

        let result = McpToolResult::success("val1");
        format_mcp_tool_result(&result, OutputFormat::Json);
        format_mcp_tool_result(&result, OutputFormat::Tsv);
        format_mcp_tool_result(&result, OutputFormat::Text);

        let err_result = McpToolResult::error("Key not found");
        format_mcp_tool_result(&err_result, OutputFormat::Text);

        let resources = vec![McpResourceDefinition::new(
            "flash://storage/stats",
            "Storage Stats",
            "Telemetry",
            "application/json",
        )];
        format_mcp_resources(&resources, OutputFormat::Json);
        format_mcp_resources(&resources, OutputFormat::Tsv);
        format_mcp_resources(&resources, OutputFormat::Text);
        format_mcp_resources(&[], OutputFormat::Text);

        let contents = vec![McpResourceContent::text(
            "flash://storage/stats",
            "application/json",
            "{\"keys\": 10}",
        )];
        format_mcp_resource_contents(&contents, OutputFormat::Json);
        format_mcp_resource_contents(&contents, OutputFormat::Tsv);
        format_mcp_resource_contents(&contents, OutputFormat::Text);
        format_mcp_resource_contents(&[], OutputFormat::Text);

        let prompt = McpPromptDefinition::new(
            "troubleshoot_lsm",
            "Troubleshoot LSM tree",
            Some(vec![McpPromptArgument::required(
                "error_message",
                "Error text",
            )]),
        );
        format_mcp_prompts(&[prompt], OutputFormat::Json);
        format_mcp_prompts(&[], OutputFormat::Text);

        let prompt_result = McpGetPromptResult {
            description: Some("Guided debug".into()),
            messages: vec![McpPromptMessage::user("Please analyze error")],
        };
        format_mcp_prompt_result(&prompt_result, OutputFormat::Json);
        format_mcp_prompt_result(&prompt_result, OutputFormat::Tsv);
        format_mcp_prompt_result(&prompt_result, OutputFormat::Text);

        let info = json!({
            "server_name": "flash-store-mcp",
            "server_version": "0.1.0",
            "tools_count": 5
        });
        format_mcp_server_info(&info, OutputFormat::Json);
        format_mcp_server_info(&info, OutputFormat::Tsv);
        format_mcp_server_info(&info, OutputFormat::Text);
    }

    #[test]
    fn test_format_feature_store_structures() {
        use crate::feature_store::{
            ConsistencyReport, DriftReport, EntityId, FeatureDataType, FeatureMetricsSnapshot,
            FeatureName, FeatureRecord, FeatureSchema, FeatureStoreSnapshot, FeatureValue,
            FeatureViewDefinition, FeatureViewId, HistoricalFeatureResponse, LatencySummary,
            OnlineFeatureResponse, SyncReport,
        };
        use std::collections::HashMap;

        let mut view = FeatureViewDefinition::new("user_features", "user_id");
        view.features
            .push(FeatureSchema::new("clicks", FeatureDataType::Int64));
        view.features.push(
            FeatureSchema::builder("spend", FeatureDataType::Float64)
                .nullable(true)
                .build(),
        );
        view.ttl_seconds = Some(3600);
        view.description = Some("User level aggregated behavioral features".into());

        format_feature_views(&[view.clone()], OutputFormat::Json);
        format_feature_views(&[view.clone()], OutputFormat::Tsv);
        format_feature_views(&[view.clone()], OutputFormat::Text);
        format_feature_views(&[], OutputFormat::Text);

        format_feature_view_detail(&view, OutputFormat::Json);
        format_feature_view_detail(&view, OutputFormat::Tsv);
        format_feature_view_detail(&view, OutputFormat::Text);

        let record = FeatureRecord::new("user_features", "usr_1", 1000)
            .with_feature("clicks", FeatureValue::Int64(42))
            .with_feature("spend", FeatureValue::Float64(99.5));

        let online_res = OnlineFeatureResponse {
            view_id: FeatureViewId::new("user_features"),
            records: vec![record.clone()],
            missing_keys: vec![EntityId::new("usr_missing")],
            latency_micros: 250,
        };

        format_online_feature_response(&online_res, OutputFormat::Json);
        format_online_feature_response(&online_res, OutputFormat::Tsv);
        format_online_feature_response(&online_res, OutputFormat::Text);

        let empty_online = OnlineFeatureResponse {
            view_id: FeatureViewId::new("user_features"),
            records: vec![],
            missing_keys: vec![],
            latency_micros: 50,
        };
        format_online_feature_response(&empty_online, OutputFormat::Text);

        let hist_res = HistoricalFeatureResponse {
            view_id: FeatureViewId::new("user_features"),
            row_groups: vec![],
            total_rows: 0,
        };
        format_historical_feature_response(&hist_res, OutputFormat::Json);
        format_historical_feature_response(&hist_res, OutputFormat::Tsv);
        format_historical_feature_response(&hist_res, OutputFormat::Text);

        format_feature_records(std::slice::from_ref(&record), OutputFormat::Json);
        format_feature_records(std::slice::from_ref(&record), OutputFormat::Tsv);
        format_feature_records(&[record], OutputFormat::Text);
        format_feature_records(&[], OutputFormat::Text);

        let sync_rep = SyncReport {
            view_id: FeatureViewId::new("user_features"),
            rows_synced: 100,
            duration_ms: 15,
            status: "SUCCESS".into(),
        };
        format_feature_sync_report(&sync_rep, OutputFormat::Json);
        format_feature_sync_report(&sync_rep, OutputFormat::Tsv);
        format_feature_sync_report(&sync_rep, OutputFormat::Text);

        let consistency_rep = ConsistencyReport {
            view_id: FeatureViewId::new("user_features"),
            online_count: 50,
            offline_count: 50,
            matching_count: 50,
            missing_in_offline: vec![],
            missing_in_online: vec![],
            is_consistent: true,
        };
        format_feature_consistency_report(&consistency_rep, OutputFormat::Json);
        format_feature_consistency_report(&consistency_rep, OutputFormat::Tsv);
        format_feature_consistency_report(&consistency_rep, OutputFormat::Text);

        let metrics = FeatureMetricsSnapshot {
            uptime_seconds: 3600,
            online_reads: 1000,
            online_writes: 500,
            records_ingested: 500,
            batches_ingested: 20,
            cache_hits: 800,
            cache_misses: 200,
            cache_hit_rate: 0.8,
            window_emits: 50,
            drift_alerts: 1,
            read_latency: LatencySummary::default(),
            write_latency: LatencySummary::default(),
            batch_latency: LatencySummary::default(),
            streaming_latency: LatencySummary::default(),
        };
        format_feature_metrics(&metrics, OutputFormat::Json);
        format_feature_metrics(&metrics, OutputFormat::Tsv);
        format_feature_metrics(&metrics, OutputFormat::Text);

        let mut drift_scores = HashMap::new();
        drift_scores.insert(FeatureName::new("spend"), 4.2);
        let drift_rep = DriftReport {
            total_features_checked: 2,
            drifted_features: vec![FeatureName::new("spend")],
            drift_scores,
            threshold: 3.0,
            warnings: vec!["spend shifted significantly".into()],
        };
        format_drift_report(&drift_rep, OutputFormat::Json);
        format_drift_report(&drift_rep, OutputFormat::Tsv);
        format_drift_report(&drift_rep, OutputFormat::Text);

        let snapshot = FeatureStoreSnapshot {
            name: "snap_test".into(),
            timestamp_millis: 123456789,
            views: vec![view],
            records: vec![],
        };
        format_feature_snapshot_summary(&snapshot, OutputFormat::Json);
        format_feature_snapshot_summary(&snapshot, OutputFormat::Tsv);
        format_feature_snapshot_summary(&snapshot, OutputFormat::Text);
    }
}
