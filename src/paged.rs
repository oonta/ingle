use std::path::Path;

use candle_core::quantized::QMatMul;
use candle_core::quantized::gguf_file::Content;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Embedding, Module};
use candle_transformers::quantized_nn::RmsNorm;
use candle_transformers::utils::repeat_kv;

use crate::generate::ModelError;
use crate::kv::KvStore;
use crate::load::{ModelCard, StartupError, card_from, classify_gguf_error, read_gguf};
use crate::scheduler::{BatchModel, BatchRow};

const MAX_SEQ_LEN: usize = 4096;

/// Llama weights that write attention KV into a fixed pool.
pub struct PagedLlama {
    tok_embeddings: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    output: QMatMul,
    store: KvStore,
    device: Device,
}

struct Layer {
    attention_wq: QMatMul,
    attention_wk: QMatMul,
    attention_wv: QMatMul,
    attention_wo: QMatMul,
    attention_norm: RmsNorm,
    feed_forward_w1: QMatMul,
    feed_forward_w2: QMatMul,
    feed_forward_w3: QMatMul,
    ffn_norm: RmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    cos: Tensor,
    sin: Tensor,
}

/// Load weights and a KV pool of `pool_blocks`. `max_context` caps the working context.
pub fn load_paged(
    path: &Path,
    max_context: u32,
    pool_blocks: usize,
) -> Result<(ModelCard, PagedLlama), StartupError> {
    let (mut file, content) = read_gguf(path)?;
    let card = card_from(path, max_context, &content)?;
    let model = PagedLlama::from_gguf(path, content, &mut file, pool_blocks)?;
    Ok((card, model))
}

impl PagedLlama {
    fn from_gguf(
        path: &Path,
        ct: Content,
        reader: &mut std::fs::File,
        pool_blocks: usize,
    ) -> Result<Self, StartupError> {
        let device = Device::Cpu;
        let fail = || StartupError::Read {
            path: path.to_path_buf(),
        };
        let md_u32 = |key: &'static str| {
            ct.metadata
                .get(key)
                .and_then(|value| value.to_u32().ok())
                .ok_or(StartupError::MissingKey {
                    path: path.to_path_buf(),
                    key,
                })
        };
        let n_expert = ct
            .metadata
            .get("llama.expert_count")
            .and_then(|value| value.to_u32().ok())
            .unwrap_or(0);
        if n_expert > 1 {
            return Err(fail());
        }
        let head_count = md_u32("llama.attention.head_count")? as usize;
        let head_count_kv = md_u32("llama.attention.head_count_kv")? as usize;
        let block_count = md_u32("llama.block_count")? as usize;
        let embedding_length = md_u32("llama.embedding_length")? as usize;
        let rope_dim = md_u32("llama.rope.dimension_count")? as usize;
        let rms_eps = ct
            .metadata
            .get("llama.attention.layer_norm_rms_epsilon")
            .and_then(|value| value.to_f32().ok())
            .ok_or(StartupError::MissingKey {
                path: path.to_path_buf(),
                key: "llama.attention.layer_norm_rms_epsilon",
            })? as f64;
        let rope_freq_base = ct
            .metadata
            .get("llama.rope.freq_base")
            .and_then(|value| value.to_f32().ok())
            .unwrap_or(10000f32);
        let head_dim = ct
            .metadata
            .get("llama.attention.key_length")
            .and_then(|value| value.to_u32().ok())
            .map(|value| value as usize)
            .unwrap_or(embedding_length / head_count);
        let (cos, sin) = rope_table(rope_dim, rope_freq_base, &device).map_err(|_| fail())?;
        let tok_embeddings_q = ct
            .tensor(reader, "token_embd.weight", &device)
            .map_err(|error| classify_gguf_error(path, &error))?;
        let tok_embeddings = Embedding::new(
            tok_embeddings_q.dequantize(&device).map_err(|_| fail())?,
            embedding_length,
        );
        let norm = RmsNorm::from_qtensor(
            ct.tensor(reader, "output_norm.weight", &device)
                .map_err(|error| classify_gguf_error(path, &error))?,
            rms_eps,
        )
        .map_err(|_| fail())?;
        let output = match ct.tensor(reader, "output.weight", &device) {
            Ok(tensor) => tensor,
            Err(_) => tok_embeddings_q,
        };
        let output = QMatMul::from_qtensor(output).map_err(|_| fail())?;
        let mut layers = Vec::with_capacity(block_count);
        for layer_idx in 0..block_count {
            let prefix = format!("blk.{layer_idx}");
            let tensor = |reader: &mut std::fs::File, name: String| {
                ct.tensor(reader, &name, &device)
                    .map_err(|error| classify_gguf_error(path, &error))
            };
            layers.push(Layer {
                attention_wq: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.attn_q.weight"),
                )?)
                .map_err(|_| fail())?,
                attention_wk: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.attn_k.weight"),
                )?)
                .map_err(|_| fail())?,
                attention_wv: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.attn_v.weight"),
                )?)
                .map_err(|_| fail())?,
                attention_wo: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.attn_output.weight"),
                )?)
                .map_err(|_| fail())?,
                attention_norm: RmsNorm::from_qtensor(
                    tensor(reader, format!("{prefix}.attn_norm.weight"))?,
                    rms_eps,
                )
                .map_err(|_| fail())?,
                feed_forward_w1: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.ffn_gate.weight"),
                )?)
                .map_err(|_| fail())?,
                feed_forward_w2: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.ffn_down.weight"),
                )?)
                .map_err(|_| fail())?,
                feed_forward_w3: QMatMul::from_qtensor(tensor(
                    reader,
                    format!("{prefix}.ffn_up.weight"),
                )?)
                .map_err(|_| fail())?,
                ffn_norm: RmsNorm::from_qtensor(
                    tensor(reader, format!("{prefix}.ffn_norm.weight"))?,
                    rms_eps,
                )
                .map_err(|_| fail())?,
                n_head: head_count,
                n_kv_head: head_count_kv,
                head_dim,
                cos: cos.clone(),
                sin: sin.clone(),
            });
        }
        let store = KvStore::new(pool_blocks, block_count, head_count_kv, head_dim, &device)
            .ok_or(if pool_blocks == 0 {
                StartupError::KvPoolEmpty
            } else {
                StartupError::KvPoolAlloc
            })?;
        Ok(Self {
            tok_embeddings,
            layers,
            norm,
            output,
            store,
            device,
        })
    }

    fn score(&mut self, row: &BatchRow) -> Result<Vec<f32>, ModelError> {
        let input = Tensor::new(&[row.token_id], &self.device)
            .and_then(|tensor| tensor.unsqueeze(0))
            .map_err(|_| ModelError)?;
        let position = usize::try_from(row.position).map_err(|_| ModelError)?;
        let slot = usize::try_from(row.slot).map_err(|_| ModelError)?;
        let mut hidden = self
            .tok_embeddings
            .forward(&input)
            .map_err(|_| ModelError)?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let residual = hidden.clone();
            let normed = layer
                .attention_norm
                .forward(&hidden)
                .map_err(|_| ModelError)?;
            let attn = layer
                .attend(
                    &normed,
                    position,
                    slot,
                    &row.history,
                    layer_idx,
                    &self.store,
                )
                .map_err(|_| ModelError)?;
            hidden = (attn + residual).map_err(|_| ModelError)?;
            let residual = hidden.clone();
            let normed = layer.ffn_norm.forward(&hidden).map_err(|_| ModelError)?;
            let gate = layer
                .feed_forward_w1
                .forward(&normed)
                .map_err(|_| ModelError)?;
            let up = layer
                .feed_forward_w3
                .forward(&normed)
                .map_err(|_| ModelError)?;
            let gated = (candle_nn::ops::silu(&gate).map_err(|_| ModelError)? * up)
                .map_err(|_| ModelError)?;
            let mlp = layer
                .feed_forward_w2
                .forward(&gated)
                .map_err(|_| ModelError)?;
            hidden = (mlp + residual).map_err(|_| ModelError)?;
        }
        let hidden = self.norm.forward(&hidden).map_err(|_| ModelError)?;
        let hidden = hidden.i((.., 0, ..)).map_err(|_| ModelError)?;
        let logits = self.output.forward(&hidden).map_err(|_| ModelError)?;
        logit_row(logits).map_err(|_| ModelError)
    }
}

impl Layer {
    fn attend(
        &self,
        x: &Tensor,
        position: usize,
        slot: usize,
        history: &[u32],
        layer_idx: usize,
        store: &KvStore,
    ) -> candle_core::Result<Tensor> {
        let (b_sz, seq_len, n_embd) = x.dims3()?;
        let q = self.attention_wq.forward(x)?;
        let k = self.attention_wk.forward(x)?;
        let v = self.attention_wv.forward(x)?;
        let q = q
            .reshape((b_sz, seq_len, self.n_head, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = rope(&q, &self.cos, &self.sin, position)?;
        let k = rope(&k, &self.cos, &self.sin, position)?;
        let k_store = k.i((0, .., 0, ..))?;
        let v_store = v.i((0, .., 0, ..))?;
        store.write(layer_idx, slot, &k_store, &v_store)?;
        let (keys, values) = store.read(layer_idx, history)?;
        let keys = keys
            .to_dtype(DType::F32)?
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?;
        let values = values
            .to_dtype(DType::F32)?
            .transpose(0, 1)?
            .unsqueeze(0)?
            .contiguous()?;
        let keys = repeat_kv(keys, self.n_head / self.n_kv_head)?;
        let values = repeat_kv(values, self.n_head / self.n_kv_head)?;
        let att = (q.matmul(&keys.t()?)? / (self.head_dim as f64).sqrt())?;
        let att = candle_nn::ops::softmax_last_dim(&att)?;
        let y = att.matmul(&values.contiguous()?)?;
        let y = y.transpose(1, 2)?.reshape((b_sz, seq_len, n_embd))?;
        self.attention_wo.forward(&y)
    }
}

impl BatchModel for PagedLlama {
    fn forward(&mut self, batch: &[BatchRow]) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut rows = Vec::with_capacity(batch.len());
        for row in batch {
            rows.push(self.score(row)?);
        }
        Ok(rows)
    }
}

fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, index_pos: usize) -> candle_core::Result<Tensor> {
    let (_b_sz, _n_head, seq_len, _n_embd) = x.dims4()?;
    let cos = cos.narrow(0, index_pos, seq_len)?;
    let sin = sin.narrow(0, index_pos, seq_len)?;
    candle_nn::rotary_emb::rope_i(&x.contiguous()?, &cos, &sin)
}

fn rope_table(
    head_dim: usize,
    freq_base: f32,
    device: &Device,
) -> candle_core::Result<(Tensor, Tensor)> {
    let theta: Vec<_> = (0..head_dim)
        .step_by(2)
        .map(|i| 1f32 / freq_base.powf(i as f32 / head_dim as f32))
        .collect();
    let theta = Tensor::new(theta.as_slice(), device)?;
    let idx_theta = Tensor::arange(0, MAX_SEQ_LEN as u32, device)?
        .to_dtype(DType::F32)?
        .reshape((MAX_SEQ_LEN, 1))?
        .matmul(&theta.reshape((1, theta.elem_count()))?)?;
    Ok((idx_theta.cos()?, idx_theta.sin()?))
}

fn logit_row(mut logits: Tensor) -> candle_core::Result<Vec<f32>> {
    while logits.rank() > 1 {
        logits = logits.squeeze(0)?;
    }
    logits.to_vec1()
}
