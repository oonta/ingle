use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama::ModelWeights;

use crate::generate::{Model, ModelError, TokenRow};
use crate::load::{ModelCard, StartupError, card_from, classify_gguf_error, read_gguf};
use crate::scheduler::{BatchModel, BatchRow};
use std::path::Path;

/// One resident llama model. Its cache is the single sequence `generate` scores.
pub struct LlamaModel {
    weights: ModelWeights,
    device: Device,
}

impl Model for LlamaModel {
    fn forward(&mut self, batch: &[TokenRow]) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut rows = Vec::with_capacity(batch.len());
        for row in batch {
            let input = Tensor::new(&[row.token_id], &self.device)
                .and_then(|tensor| tensor.unsqueeze(0))
                .map_err(|_| ModelError)?;
            let position = usize::try_from(row.position).map_err(|_| ModelError)?;
            let logits = self
                .weights
                .forward(&input, position)
                .map_err(|_| ModelError)?;
            rows.push(logit_row(logits).map_err(|_| ModelError)?);
        }
        Ok(rows)
    }
}

/// Load weights and the card from one file. `max_context` caps the working context.
pub fn load_llama(path: &Path, max_context: u32) -> Result<(ModelCard, LlamaModel), StartupError> {
    let (mut file, content) = read_gguf(path)?;
    let card = card_from(path, max_context, &content)?;
    let device = Device::Cpu;
    let weights = ModelWeights::from_gguf(content, &mut file, &device)
        .map_err(|error| classify_gguf_error(path, &error))?;
    Ok((card, LlamaModel { weights, device }))
}

impl BatchModel for LlamaModel {
    fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
        let rows: Vec<TokenRow> = batch
            .iter()
            .map(|row| TokenRow {
                token_id: row.token_id,
                position: row.position,
            })
            .collect();
        Model::forward(self, &rows)
    }
}

fn logit_row(mut logits: Tensor) -> candle_core::Result<Vec<f32>> {
    while logits.rank() > 1 {
        logits = logits.squeeze(0)?;
    }
    logits.to_vec1()
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::load_llama;
    use crate::paged::load_paged;
    use crate::sample::greedy_token;
    use crate::scheduler::{BatchModel, BatchRow};

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")
    }

    fn row(seq: u64, token_id: u32, position: u32, slot: u32, history: Vec<u32>) -> BatchRow {
        BatchRow {
            seq,
            token_id,
            position,
            slot,
            history,
        }
    }

    fn winner(model: &mut crate::paged::PagedLlama, row: BatchRow) -> u32 {
        let logits = BatchModel::forward(model, &[row]).expect("forward");
        greedy_token(&logits[0]).expect("token")
    }

    #[test]
    fn two_sequences_keep_their_own_kv() {
        let path = fixture();
        assert!(path.is_file(), "fixture GGUF is missing");
        let (_card, mut solo) = load_paged(&path, 4096, 4).expect("load");
        let first = winner(&mut solo, row(1, 1, 0, 0, vec![0]));
        let solo_next = winner(&mut solo, row(1, first, 1, 1, vec![0, 1]));

        let (_card, mut mixed) = load_paged(&path, 4096, 4).expect("load");
        let a0 = winner(&mut mixed, row(1, 1, 0, 0, vec![0]));
        let _b0 = winner(&mut mixed, row(2, 2, 0, 16, vec![16]));
        let mixed_next = winner(&mut mixed, row(1, a0, 1, 1, vec![0, 1]));
        assert_eq!(a0, first);
        assert_eq!(mixed_next, solo_next);
    }

    #[test]
    fn paged_forward_matches_the_candle_cache_on_one_sequence() {
        let path = fixture();
        assert!(path.is_file(), "fixture GGUF is missing");
        let (_card, mut candle) = load_llama(&path, 4096).expect("candle");
        let (_card, mut paged) = load_paged(&path, 4096, 4).expect("paged");
        let candle_first = {
            let logits = crate::generate::Model::forward(
                &mut candle,
                &[crate::generate::TokenRow {
                    token_id: 1,
                    position: 0,
                }],
            )
            .expect("candle");
            greedy_token(&logits[0]).expect("token")
        };
        let paged_first = winner(&mut paged, row(1, 1, 0, 0, vec![0]));
        assert_eq!(paged_first, candle_first);
        let candle_next = {
            let logits = crate::generate::Model::forward(
                &mut candle,
                &[crate::generate::TokenRow {
                    token_id: candle_first,
                    position: 1,
                }],
            )
            .expect("candle");
            greedy_token(&logits[0]).expect("token")
        };
        let paged_next = winner(&mut paged, row(1, paged_first, 1, 1, vec![0, 1]));
        assert_eq!(paged_next, candle_next);
    }
}
