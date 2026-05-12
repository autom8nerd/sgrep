use std::path::Path;

use anyhow::{Context, Result};
use ndarray::{Array2, ArrayViewD, Ix2, Ix3};
use ort::inputs;
use ort::session::Session;
use ort::value::Tensor;
use tokenizers::Tokenizer;

pub struct Embedder {
    session: Session,
    tokenizer: Tokenizer,
    max_seq_len: usize,
}

impl Embedder {
    pub fn load(model_path: &Path, tokenizer_path: &Path, max_seq_len: usize) -> Result<Self> {
        if max_seq_len < 2 {
            anyhow::bail!("--max-seq-len must be at least 2");
        }

        if !model_path.exists() {
            anyhow::bail!(
                "ONNX model file not found: {}\n\nPass --model <path> or place model.onnx in models/all-MiniLM-L6-v2/.",
                model_path.display()
            );
        }

        if !tokenizer_path.exists() {
            anyhow::bail!(
                "tokenizer file not found: {}\n\nPass --tokenizer <path> or place tokenizer.json in models/all-MiniLM-L6-v2/.",
                tokenizer_path.display()
            );
        }

        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|err| {
            anyhow::anyhow!(
                "failed to load tokenizer {}: {err}",
                tokenizer_path.display()
            )
        })?;

        let session = Session::builder()
            .context("failed to create ONNX Runtime session builder")?
            .commit_from_file(model_path)
            .with_context(|| format!("failed to load ONNX model from {}", model_path.display()))?;

        Ok(Self {
            session,
            tokenizer,
            max_seq_len,
        })
    }

    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|err| anyhow::anyhow!("failed to tokenize text: {err}"))?;

        let mut input_ids: Vec<i64> = encoding
            .get_ids()
            .iter()
            .take(self.max_seq_len)
            .map(|id| i64::from(*id))
            .collect();
        let mut attention_mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .take(self.max_seq_len)
            .map(|mask| i64::from(*mask))
            .collect();
        let mut token_type_ids: Vec<i64> = encoding
            .get_type_ids()
            .iter()
            .take(self.max_seq_len)
            .map(|id| i64::from(*id))
            .collect();

        if input_ids.is_empty() {
            anyhow::bail!("cannot embed empty token sequence");
        }

        let seq_len = input_ids.len();
        attention_mask.resize(seq_len, 1);
        token_type_ids.resize(seq_len, 0);

        let input_ids = Array2::from_shape_vec((1, seq_len), std::mem::take(&mut input_ids))
            .context("failed to build input_ids tensor")?;
        let attention_mask_values = attention_mask.clone();
        let attention_mask = Array2::from_shape_vec((1, seq_len), attention_mask)
            .context("failed to build attention_mask tensor")?;
        let token_type_ids = Array2::from_shape_vec((1, seq_len), token_type_ids)
            .context("failed to build token_type_ids tensor")?;

        let input_ids = Tensor::from_array(input_ids)?;
        let attention_mask_tensor = Tensor::from_array(attention_mask)?;
        let token_type_ids = Tensor::from_array(token_type_ids)?;

        let outputs = self.session.run(inputs! {
            "input_ids" => input_ids,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids,
        })?;

        let (shape, values) = outputs[0].try_extract_tensor::<f32>()?;
        let output = ArrayViewD::from_shape(shape.to_ixdyn(), values)
            .context("failed to view model output as ndarray")?;

        let embedding = match output.ndim() {
            2 => {
                let pooled = output
                    .into_dimensionality::<Ix2>()
                    .context("model output is not a valid 2D sentence embedding")?;
                pooled.row(0).to_vec()
            }
            3 => {
                let hidden = output
                    .into_dimensionality::<Ix3>()
                    .context("model output is not a valid 3D hidden-state tensor")?;
                mean_pool_hidden_state(hidden, &attention_mask_values)
            }
            ndim => anyhow::bail!(
                "unsupported model output rank {ndim}; expected [batch, dim] or [batch, seq, dim]"
            ),
        };

        normalize_l2(embedding)
    }
}

fn mean_pool_hidden_state(
    hidden: ndarray::ArrayView3<'_, f32>,
    attention_mask: &[i64],
) -> Vec<f32> {
    let shape = hidden.shape();
    let seq_len = shape[1];
    let hidden_dim = shape[2];
    let mut pooled = vec![0.0f32; hidden_dim];
    let mut mask_sum = 0.0f32;

    for token_idx in 0..seq_len {
        let mask = attention_mask.get(token_idx).copied().unwrap_or(0) as f32;
        if mask == 0.0 {
            continue;
        }

        mask_sum += mask;
        for dim in 0..hidden_dim {
            pooled[dim] += hidden[[0, token_idx, dim]] * mask;
        }
    }

    let divisor = mask_sum.max(1e-9);
    for value in &mut pooled {
        *value /= divisor;
    }

    pooled
}

fn normalize_l2(mut embedding: Vec<f32>) -> Result<Vec<f32>> {
    if embedding.is_empty() {
        anyhow::bail!("model produced an empty embedding");
    }

    let norm = embedding
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();

    if !norm.is_finite() || norm <= 1e-9 {
        anyhow::bail!("model produced an invalid zero/NaN embedding");
    }

    for value in &mut embedding {
        *value /= norm;
    }

    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalization_produces_unit_vector() {
        let embedding = normalize_l2(vec![3.0, 4.0]).unwrap();
        let norm = embedding
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn mean_pool_respects_attention_mask() {
        let hidden =
            ndarray::Array3::from_shape_vec((1, 3, 2), vec![1.0, 2.0, 3.0, 4.0, 9.0, 9.0]).unwrap();
        let pooled = mean_pool_hidden_state(hidden.view(), &[1, 1, 0]);
        assert_eq!(pooled, vec![2.0, 3.0]);
    }
}
