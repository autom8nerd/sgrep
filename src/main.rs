use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ort::session::Session;

mod index;
mod text;

use index::SemanticIndex;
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

    /// Path to the local sgrep index file.
    #[arg(long, value_name = "INDEX", default_value = ".sgrep_index")]
    index: PathBuf,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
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

    /// Explicit search command. The final CLI will also support: sgrep "query".
    ///
    /// Phase 1 validates model loading only; query embedding and vector search land later.
    Search {
        /// Natural language search query.
        query: Vec<String>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Some(Command::Index {
            path,
            chunk_lines,
            overlap_lines,
            preview_limit,
        }) => {
            let report = discover_chunks(&path, chunk_lines, overlap_lines)?;

            let index = SemanticIndex::from_chunks(&path, &cli.model, report.chunks)?;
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
            println!("Phase 3 OK: chunks persisted to local binary index storage.");
            println!("Phase 4 will embed these chunks and write normalized vectors.");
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
            let query = query.join(" ");
            if query.trim().is_empty() {
                anyhow::bail!("search query cannot be empty");
            }

            load_model(&cli.model)?;
            println!("Phase 1 OK: model loaded. Search scaffold received query: {query}");
            println!("Phase 4 will embed the query and rank chunks by cosine similarity.");
        }
        None => {
            println!("sgrep Phase 3 scaffold is installed.");
            println!("Try: sgrep index <path>");
            println!("Try: sgrep inspect");
            println!("Try: sgrep --model models/all-MiniLM-L6-v2/model.onnx load-model");
            println!("Next phase will add model inference, embeddings, and semantic search.");
        }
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
