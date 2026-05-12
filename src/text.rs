use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use walkdir::{DirEntry, WalkDir};

const TEXT_EXTENSIONS: &[&str] = &["txt", "md", "markdown"];
const SKIPPED_DIRS: &[&str] = &[".git", "target", "node_modules"];

#[derive(Debug, Clone)]
pub struct TextChunk {
    pub path: PathBuf,
    pub start_line: usize,
    pub end_line: usize,
    pub text: String,
}

#[derive(Debug, Default)]
pub struct DiscoveryReport {
    pub chunks: Vec<TextChunk>,
    pub files_seen: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
}

pub fn discover_chunks(
    root: &Path,
    chunk_lines: usize,
    overlap_lines: usize,
) -> Result<DiscoveryReport> {
    validate_chunk_config(chunk_lines, overlap_lines)?;

    if !root.exists() {
        anyhow::bail!("index path does not exist: {}", root.display());
    }

    let mut report = DiscoveryReport::default();

    let walker = WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|entry| should_descend_into(entry, root));

    for entry in walker {
        let entry = entry.with_context(|| format!("failed to walk under {}", root.display()))?;
        let path = entry.path();

        if !entry.file_type().is_file() {
            continue;
        }

        report.files_seen += 1;

        if !is_supported_text_path(path) {
            report.files_skipped += 1;
            continue;
        }

        match read_text_file(path) {
            Ok(contents) => {
                let chunks = chunk_text(path, &contents, chunk_lines, overlap_lines);
                if chunks.is_empty() {
                    report.files_skipped += 1;
                } else {
                    report.files_indexed += 1;
                    report.chunks.extend(chunks);
                }
            }
            Err(err) => {
                report.files_skipped += 1;
                eprintln!("warning: skipping {}: {err:#}", path.display());
            }
        }
    }

    Ok(report)
}

fn validate_chunk_config(chunk_lines: usize, overlap_lines: usize) -> Result<()> {
    if chunk_lines == 0 {
        anyhow::bail!("--chunk-lines must be greater than 0");
    }

    if overlap_lines >= chunk_lines {
        anyhow::bail!("--overlap-lines must be smaller than --chunk-lines");
    }

    Ok(())
}

fn should_descend_into(entry: &DirEntry, root: &Path) -> bool {
    if !entry.file_type().is_dir() {
        return true;
    }

    let path = entry.path();
    if path == root {
        return true;
    }

    let Some(name) = path.file_name().and_then(OsStr::to_str) else {
        return true;
    };

    if SKIPPED_DIRS.contains(&name) {
        return false;
    }

    !name.starts_with('.')
}

fn is_supported_text_path(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .map(|ext| TEXT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn read_text_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;

    if bytes.contains(&0) {
        anyhow::bail!("file appears to be binary");
    }

    let text = String::from_utf8(bytes).context("file is not valid UTF-8")?;
    Ok(normalize_text(&text))
}

fn normalize_text(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn chunk_text(
    path: &Path,
    contents: &str,
    chunk_lines: usize,
    overlap_lines: usize,
) -> Vec<TextChunk> {
    let lines: Vec<&str> = contents.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    let step = chunk_lines - overlap_lines;
    let mut chunks = Vec::new();
    let mut start = 0usize;

    while start < lines.len() {
        let end_exclusive = usize::min(start + chunk_lines, lines.len());
        let chunk_text = lines[start..end_exclusive].join("\n");

        if !chunk_text.trim().is_empty() {
            chunks.push(TextChunk {
                path: path.to_path_buf(),
                start_line: start + 1,
                end_line: end_exclusive,
                text: chunk_text,
            });
        }

        if end_exclusive == lines.len() {
            break;
        }

        start += step;
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_with_overlap_and_line_ranges() {
        let contents = "one\ntwo\nthree\nfour\nfive";
        let chunks = chunk_text(Path::new("sample.md"), contents, 3, 1);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].start_line, 1);
        assert_eq!(chunks[0].end_line, 3);
        assert_eq!(chunks[0].text, "one\ntwo\nthree");
        assert_eq!(chunks[1].start_line, 3);
        assert_eq!(chunks[1].end_line, 5);
        assert_eq!(chunks[1].text, "three\nfour\nfive");
    }

    #[test]
    fn validates_overlap_smaller_than_chunk_size() {
        assert!(validate_chunk_config(10, 9).is_ok());
        assert!(validate_chunk_config(10, 10).is_err());
    }
}
