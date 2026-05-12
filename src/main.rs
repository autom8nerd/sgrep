use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ort::session::Session;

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

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Recursively index text/markdown files under a path.
    ///
    /// Phase 1 validates model loading only; recursive indexing lands in Phase 2.
    Index {
        /// Directory or file to index.
        path: PathBuf,
    },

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
        Some(Command::Index { path }) => {
            load_model(&cli.model)?;
            println!(
                "Phase 1 OK: model loaded. Indexing scaffold received path: {}",
                path.display()
            );
            println!("Phase 2 will walk text/md files, clean text, and create chunks.");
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
            println!("sgrep Phase 1 scaffold is installed.");
            println!("Try: sgrep --model models/all-MiniLM-L6-v2/model.onnx load-model");
            println!("Next phases will add: sgrep index <path> and sgrep \"query\".");
        }
    }

    Ok(())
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
