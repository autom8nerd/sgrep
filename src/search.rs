use crate::index::{IndexedChunk, SemanticIndex};

#[derive(Debug, Clone)]
pub struct SearchResult<'a> {
    pub score: f32,
    pub chunk: &'a IndexedChunk,
}

pub fn search_index<'a>(
    index: &'a SemanticIndex,
    query_embedding: &[f32],
    top_k: usize,
) -> Vec<SearchResult<'a>> {
    if top_k == 0 || query_embedding.is_empty() || query_embedding.len() != index.embedding_dim {
        return Vec::new();
    }

    let mut results = index
        .chunks
        .iter()
        .filter(|chunk| chunk.embedding.len() == query_embedding.len())
        .map(|chunk| SearchResult {
            score: dot(query_embedding, &chunk.embedding),
            chunk,
        })
        .collect::<Vec<_>>();

    results.sort_by(|left, right| {
        right
            .score
            .partial_cmp(&left.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    results.truncate(top_k);
    results
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right.iter()).map(|(l, r)| l * r).sum()
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use crate::index::SemanticIndex;
    use crate::text::TextChunk;

    use super::*;

    #[test]
    fn ranks_by_cosine_for_normalized_vectors() {
        let chunks = vec![
            TextChunk {
                path: PathBuf::from("a.md"),
                start_line: 1,
                end_line: 1,
                text: "alpha".to_string(),
            },
            TextChunk {
                path: PathBuf::from("b.md"),
                start_line: 1,
                end_line: 1,
                text: "beta".to_string(),
            },
        ];

        let mut index =
            SemanticIndex::from_chunks(Path::new("."), Path::new("model.onnx"), chunks).unwrap();
        index.chunks[0].embedding = vec![1.0, 0.0];
        index.chunks[1].embedding = vec![0.0, 1.0];
        index.set_embedding_dim_from_chunks().unwrap();

        let results = search_index(&index, &[0.8, 0.2], 1);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].chunk.path, PathBuf::from("a.md"));
    }
}
