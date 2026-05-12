use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ort::session::Session;

mod embed;
mod index;
mod search;
mod text;

use embed::Embedder;
use index::SemanticIndex;
use search::search_index;
use text::discover_chunks;

/// sgrep: local-first semantic grep powered by offline ONNX embeddings.
#[derive(Debug, Parser)]
#[command(name = "sgrep")]
#[command(version)]
#[command(about = "Local-first semantic search for text and markdown files")]
struct Cli {
    /// Path to the local ONNX embedding model.
    ///
    /// Recommended: all-MiniLM-L6-v2 exported to ONNX, under 100MB.
    #[arg(
        long,
        value_name = "MODEL.onnx",
        default_value = "models/all-MiniLM-L6-v2/model.onnx"
    )]
    model: PathBuf,

    /// Path to the local tokenizer.json file.
    #[arg(
        long,
        value_name = "TOKENIZER.json",
        default_value = "models/all-MiniLM-L6-v2/tokenizer.json"
    )]
    tokenizer: PathBuf,

    /// Path to the local sgrep index file.
    #[arg(long, value_name = "INDEX", default_value = ".sgrep_index")]
    index: PathBuf,

    /// Maximum token sequence length passed to the embedding model.
    #[arg(long, default_value_t = 256)]
    max_seq_len: usize,

    /// Number of search results to return.
    #[arg(long, default_value_t = 10)]
    top_k: usize,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Clone, Subcommand)]
enum Command {
    /// Recursively discover and chunk text/markdown files under a path.
    ///
    /// Phase 2 prints discovered chunks and line ranges. Embedding/storage lands in Phase 3.
    Index {
        /// Directory or file to index.
        path: PathBuf,

        /// Number of source lines per chunk.
        #[arg(long, default_value_t = 20)]
        chunk_lines: usize,

        /// Number of overlapping source lines between adjacent chunks.
        #[arg(long, default_value_t = 4)]
        overlap_lines: usize,

        /// Maximum number of chunk previews to print.
        #[arg(long, default_value_t = 25)]
        preview_limit: usize,
    },

    /// Inspect a local .sgrep_index file.
    Inspect,

    /// Explicitly validate that the configured ONNX model can be loaded.
    LoadModel,

    /// Explicit search command.
    Search {
        /// Natural language search query.
        query: Vec<String>,
    },

    /// Default shorthand for `sgrep "query"`.
    #[command(external_subcommand)]
    DefaultSearch(Vec<String>),
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let command = cli.command.clone();

    match command {
        Some(Command::Index {
            path,
            chunk_lines,
            overlap_lines,
            preview_limit,
        }) => {
            let report = discover_chunks(&path, chunk_lines, overlap_lines)?;

            println!("Loading local embedding model...");
            let mut embedder = Embedder::load(&cli.model, &cli.tokenizer, cli.max_seq_len)?;

            let mut index = SemanticIndex::from_chunks(&path, &cli.model, report.chunks)?;
            let total_chunks = index.chunks.len();
            for (idx, chunk) in index.chunks.iter_mut().enumerate() {
                if idx == 0 || (idx + 1) % 25 == 0 || idx + 1 == total_chunks {
                    println!("Embedding chunk {}/{}", idx + 1, total_chunks);
                }
                chunk.embedding = embedder.embed_text(&chunk.text).with_context(|| {
                    format!(
                        "failed to embed {}:{}-{}",
                        chunk.path.display(),
                        chunk.start_line,
                        chunk.end_line
                    )
                })?;
            }
            index.set_embedding_dim_from_chunks()?;
            index.save(&cli.index)?;

            println!("Index discovery complete for {}", path.display());
            println!("  files seen:    {}", report.files_seen);
            println!("  files indexed: {}", report.files_indexed);
            println!("  files skipped: {}", report.files_skipped);
            println!("  chunks:        {}", index.chunks.len());
            println!("  index file:    {}", cli.index.display());
            println!("  vector dim:    {}", index.embedding_dim);

            let preview_count = usize::min(preview_limit, index.chunks.len());
            if preview_count > 0 {
                println!();
                println!(
                    "Chunk preview showing {preview_count} of {}:",
                    index.chunks.len()
                );
            }

            for chunk in index.chunks.iter().take(preview_count) {
                let preview = chunk_preview(&chunk.text, 96);
                println!(
                    "{}:{}-{}  {}",
                    chunk.path.display(),
                    chunk.start_line,
                    chunk.end_line,
                    preview
                );
            }

            if index.chunks.len() > preview_count {
                println!(
                    "... {} more chunks not shown",
                    index.chunks.len() - preview_count
                );
            }

            println!();
            println!("Phase 4 OK: chunks embedded and persisted to local binary index storage.");
        }
        Some(Command::Inspect) => {
            let index = SemanticIndex::load(&cli.index)?;
            let summary = index.summary();

            println!("sgrep index: {}", cli.index.display());
            println!("  source root:     {}", summary.source_root.display());
            println!("  model path:      {}", summary.model_path.display());
            println!("  embedding dim:   {}", summary.embedding_dim);
            println!("  chunks:          {}", summary.chunk_count);
            println!("  embedded chunks: {}", summary.embedded_chunk_count);
        }
        Some(Command::LoadModel) => {
            load_model(&cli.model)?;
            println!("Phase 1 OK: ONNX model is loadable on this machine.");
        }
        Some(Command::Search { query }) => {
            run_search(&cli, query)?;
        }
        Some(Command::DefaultSearch(query)) => {
            run_search(&cli, query)?;
        }
        None => {
            println!("sgrep is ready.");
            println!("Index:  sgrep index <path>");
            println!("Search: sgrep \"query\"");
            println!("Inspect: sgrep inspect");
            println!("Model check: sgrep --model models/all-MiniLM-L6-v2/model.onnx load-model");
        }
    }

    Ok(())
}

fn run_search(cli: &Cli, query_parts: Vec<String>) -> Result<()> {
    let query = query_parts.join(" ");
    if query.trim().is_empty() {
        anyhow::bail!("search query cannot be empty");
    }

    let index = SemanticIndex::load(&cli.index)?;
    if !index.is_searchable() {
        anyhow::bail!(
            "index {} does not contain embeddings yet\n\nRun `sgrep index <path>` with a valid --model and --tokenizer first.",
            cli.index.display()
        );
    }

    let mut embedder = Embedder::load(&cli.model, &cli.tokenizer, cli.max_seq_len)?;
    let query_embedding = embedder.embed_text(&query)?;

    let results = search_index(&index, &query_embedding, cli.top_k);
    if results.is_empty() {
        println!("No results found.");
        return Ok(());
    }

    for (rank, result) in results.iter().enumerate() {
        let chunk = result.chunk;
        println!(
            "{}. {:.4}  {}:{}-{}",
            rank + 1,
            result.score,
            chunk.path.display(),
            chunk.start_line,
            chunk.end_line
        );
        println!("   {}", chunk_preview(&chunk.text, 180));
    }

    Ok(())
}

fn chunk_preview(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");

    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }

    let mut preview = collapsed.chars().take(max_chars).collect::<String>();
    preview.push('…');
    preview
}

fn load_model(model_path: &Path) -> Result<Session> {
    if !model_path.exists() {
        anyhow::bail!(
            "ONNX model file not found: {}\n\nPlace a small local embedding model at that path, or pass --model <path>.\nRecommended target: all-MiniLM-L6-v2 ONNX under models/all-MiniLM-L6-v2/model.onnx",
            model_path.display()
        );
    }

    println!("Loading ONNX model from {}", model_path.display());

    let session = Session::builder()
        .context("failed to create ONNX Runtime session builder")?
        .commit_from_file(model_path)
        .with_context(|| format!("failed to load ONNX model from {}", model_path.display()))?;

    println!("Loaded ONNX model successfully.");
    Ok(session)
}
