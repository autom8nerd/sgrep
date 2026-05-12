use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::text::TextChunk;

const INDEX_MAGIC: &[u8] = b"SGREPIDX\0";
const FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticIndex {
    pub format_version: u32,
    pub created_at_unix_seconds: u64,
    pub source_root: PathBuf,
    pub model_path: PathBuf,
    pub embedding_dim: usize,
    pub chunks: Vec<IndexedChunk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedChunk {
    pub path: PathBuf,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct IndexSummary {
    pub source_root: PathBuf,
    pub model_path: PathBuf,
    pub embedding_dim: usize,
    pub chunk_count: usize,
    pub embedded_chunk_count: usize,
}

impl SemanticIndex {
    pub fn from_chunks(
        source_root: &Path,
        model_path: &Path,
        chunks: Vec<TextChunk>,
    ) -> Result<Self> {
        let created_at_unix_seconds = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .context("system clock is before UNIX epoch")?
            .as_secs();

        let chunks = chunks
            .into_iter()
            .map(|chunk| IndexedChunk {
                path: chunk.path,
                start_line: chunk.start_line,
                end_line: chunk.end_line,
                text: chunk.text,
                embedding: Vec::new(),
            })
            .collect();

        Ok(Self {
            format_version: FORMAT_VERSION,
            created_at_unix_seconds,
            source_root: source_root.to_path_buf(),
            model_path: model_path.to_path_buf(),
            embedding_dim: 0,
            chunks,
        })
    }

    pub fn save(&self, index_path: &Path) -> Result<()> {
        if let Some(parent) = index_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create index directory {}", parent.display())
                })?;
            }
        }

        let payload = bincode::serialize(self).context("failed to serialize index payload")?;
        let tmp_path = temporary_index_path(index_path);

        {
            let mut file = fs::File::create(&tmp_path).with_context(|| {
                format!("failed to create temporary index {}", tmp_path.display())
            })?;
            file.write_all(INDEX_MAGIC)
                .context("failed to write index magic header")?;
            file.write_all(&payload)
                .context("failed to write index payload")?;
            file.sync_all()
                .context("failed to sync temporary index file")?;
        }

        fs::rename(&tmp_path, index_path).with_context(|| {
            format!(
                "failed to move temporary index {} to {}",
                tmp_path.display(),
                index_path.display()
            )
        })?;

        Ok(())
    }

    pub fn load(index_path: &Path) -> Result<Self> {
        let mut file = fs::File::open(index_path)
            .with_context(|| format!("failed to open index file {}", index_path.display()))?;

        let mut magic = vec![0u8; INDEX_MAGIC.len()];
        file.read_exact(&mut magic).with_context(|| {
            format!("failed to read index header from {}", index_path.display())
        })?;

        if magic != INDEX_MAGIC {
            anyhow::bail!(
                "{} is not an sgrep index file or uses an unsupported header",
                index_path.display()
            );
        }

        let mut payload = Vec::new();
        file.read_to_end(&mut payload).with_context(|| {
            format!("failed to read index payload from {}", index_path.display())
        })?;

        let index: Self =
            bincode::deserialize(&payload).context("failed to deserialize index payload")?;
        index.validate(index_path)?;
        Ok(index)
    }

    pub fn set_embedding_dim_from_chunks(&mut self) -> Result<()> {
        let Some(first_embedded_chunk) =
            self.chunks.iter().find(|chunk| !chunk.embedding.is_empty())
        else {
            self.embedding_dim = 0;
            return Ok(());
        };

        let embedding_dim = first_embedded_chunk.embedding.len();
        if embedding_dim == 0 {
            anyhow::bail!("cannot persist zero-dimensional embeddings");
        }

        for chunk in &self.chunks {
            if chunk.embedding.len() != embedding_dim {
                anyhow::bail!(
                    "inconsistent embedding dimensions: expected {}, got {} for {}:{}-{}",
                    embedding_dim,
                    chunk.embedding.len(),
                    chunk.path.display(),
                    chunk.start_line,
                    chunk.end_line
                );
            }
        }

        self.embedding_dim = embedding_dim;
        Ok(())
    }

    pub fn is_searchable(&self) -> bool {
        self.embedding_dim > 0
            && !self.chunks.is_empty()
            && self
                .chunks
                .iter()
                .all(|chunk| chunk.embedding.len() == self.embedding_dim)
    }

    pub fn summary(&self) -> IndexSummary {
        IndexSummary {
            source_root: self.source_root.clone(),
            model_path: self.model_path.clone(),
            embedding_dim: self.embedding_dim,
            chunk_count: self.chunks.len(),
            embedded_chunk_count: self
                .chunks
                .iter()
                .filter(|chunk| !chunk.embedding.is_empty())
                .count(),
        }
    }

    fn validate(&self, index_path: &Path) -> Result<()> {
        if self.format_version != FORMAT_VERSION {
            anyhow::bail!(
                "{} uses index format version {}, but this binary supports version {}",
                index_path.display(),
                self.format_version,
                FORMAT_VERSION
            );
        }

        if self.embedding_dim == 0 {
            if self.chunks.iter().any(|chunk| !chunk.embedding.is_empty()) {
                anyhow::bail!(
                    "{} has embeddings but declares embedding_dim = 0",
                    index_path.display()
                );
            }
            return Ok(());
        }

        for chunk in &self.chunks {
            if chunk.embedding.len() != self.embedding_dim {
                anyhow::bail!(
                    "{} has inconsistent embedding dimensions: expected {}, got {} for {}:{}-{}",
                    index_path.display(),
                    self.embedding_dim,
                    chunk.embedding.len(),
                    chunk.path.display(),
                    chunk.start_line,
                    chunk.end_line
                );
            }
        }

        Ok(())
    }
}

fn temporary_index_path(index_path: &Path) -> PathBuf {
    let mut tmp_path = index_path.to_path_buf();
    let extension = index_path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| format!("{ext}.tmp"))
        .unwrap_or_else(|| "tmp".to_string());
    tmp_path.set_extension(extension);
    tmp_path
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_and_loads_index_roundtrip() {
        let tmp_path = std::env::temp_dir().join(format!(
            "sgrep-index-test-{}-{}.sgrep_index",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));

        let chunks = vec![TextChunk {
            path: PathBuf::from("docs/example.md"),
            start_line: 3,
            end_line: 7,
            text: "semantic search chunk".to_string(),
        }];

        let index = SemanticIndex::from_chunks(
            Path::new("docs"),
            Path::new("models/all-MiniLM-L6-v2/model.onnx"),
            chunks,
        )
        .unwrap();

        index.save(&tmp_path).unwrap();
        let loaded = SemanticIndex::load(&tmp_path).unwrap();
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(loaded.format_version, FORMAT_VERSION);
        assert_eq!(loaded.embedding_dim, 0);
        assert_eq!(loaded.chunks.len(), 1);
        assert_eq!(loaded.chunks[0].path, PathBuf::from("docs/example.md"));
        assert_eq!(loaded.chunks[0].start_line, 3);
        assert_eq!(loaded.chunks[0].end_line, 7);
        assert_eq!(loaded.chunks[0].embedding, Vec::<f32>::new());
    }

    #[test]
    fn derives_embedding_dim_from_chunks() {
        let chunks = vec![TextChunk {
            path: PathBuf::from("docs/example.md"),
            start_line: 1,
            end_line: 1,
            text: "chunk".to_string(),
        }];

        let mut index =
            SemanticIndex::from_chunks(Path::new("docs"), Path::new("model.onnx"), chunks).unwrap();
        index.chunks[0].embedding = vec![0.6, 0.8];
        index.set_embedding_dim_from_chunks().unwrap();

        assert_eq!(index.embedding_dim, 2);
        assert!(index.is_searchable());
    }
}
