//! Full Glev decision-model forward (ModernBERT encoder + standard transformer head + scorer),
//! reading the INT8 pack. Tokenization is the caller's job: the forward takes token ids and the
//! option-marker positions, matching the canister's client-tokenized update path.

use crate::kernels::{axpy, dot_f32, gelu, gemv_f32_blocked, layer_norm, quantize_row};
use crate::pack::Pack;

use crate::tiled_gemv::PackedDense;

#[derive(Clone, Debug, serde::Deserialize)]
pub struct ModelConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub layer_types: Vec<String>,
    pub hidden_eps: f32,
    pub head_layers: usize,
    pub head_ffn: usize,
    pub rope_theta: f32,
    pub vocab: usize,
    /// Ordered BIO tag names (index = tag id); empty for packs without a slot head.
    #[serde(default)]
    pub slot_tag_names: Vec<String>,
    /// Ordered routing options (index = probability index); empty for packs without routing.
    #[serde(default)]
    pub route_options: Vec<String>,
    /// `<bos>` token id used to build each routing prompt window.
    #[serde(default = "default_bos_token_id")]
    pub bos_token_id: u32,
    /// `<mask>` token id appended as the option markers.
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    /// Question tokens per window; 0 disables chunking (one window for the whole question).
    #[serde(default)]
    pub window_tokens: usize,
    /// Stride between windows; smaller than `window_tokens` overlaps them so spans crossing a
    /// boundary are seen whole by a neighbouring window. 0 means no overlap.
    #[serde(default)]
    pub window_stride: usize,
    /// Questions at or below this length use one window (the short-question fast path); 0 disables
    /// the fast path.
    #[serde(default)]
    pub short_window_tokens: usize,
    /// When the best slot tag is `O` and the runner-up tag has at least this probability, use the
    /// runner-up (recovers entities that sit just under the argmax). 0 disables the fallback.
    #[serde(default)]
    pub slot_top2_threshold: f32,
}

fn default_bos_token_id() -> u32 {
    2
}

fn default_mask_token_id() -> u32 {
    4
}

pub struct Embed4 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

pub struct DenseI8 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

pub struct DenseF32 {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct EncoderLayer {
    pub attn_norm: Vec<f32>,
    pub mlp_norm: Vec<f32>,
    pub wqkv: DenseI8,
    pub wo: DenseI8,
    pub wi: DenseI8,
    pub wo_mlp: DenseI8,
    pub sliding: bool,
}

pub struct HeadLayer {
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub in_proj: DenseI8,
    pub in_proj_bias: Vec<f32>,
    pub out_proj: DenseI8,
    pub out_proj_bias: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub lin1: DenseI8,
    pub lin1_bias: Vec<f32>,
    pub lin2: DenseI8,
    pub lin2_bias: Vec<f32>,
}

pub struct SlotHead {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
}

pub struct Model {
    pub cfg: ModelConfig,
    pub emb: DenseI8,
    /// INT4 embedding table (pruned vocabulary); empty when the pack uses the full INT8 table.
    pub emb4: Option<Embed4>,
    /// F32 embedding rows (pruned vocabulary), when the pack keeps embeddings unquantized.
    pub emb_f32: Option<Vec<f32>>,
    /// Sorted kept token ids; lookup is `1 + binary_search`, UNK row 0.
    pub vocab_keep: Vec<u32>,
    pub emb_norm: Vec<f32>,
    pub layers: Vec<EncoderLayer>,
    pub final_norm: Vec<f32>,
    pub type_emb: Vec<f32>,
    pub head: Vec<HeadLayer>,
    pub scorer_norm_w: Vec<f32>,
    pub scorer_norm_b: Vec<f32>,
    pub scorer1: DenseF32,
    pub scorer2: DenseF32,
    /// Optional token-classification head: (weight [tags, hidden], bias [tags]).
    pub slot_head: Option<SlotHead>,
    /// Per-layer packed projections: [wqkv, wo, wi, wo_mlp].
    packed_layers: Vec<[PackedDense; 4]>,
    /// Per-head-layer packed projections: [in_proj, out_proj, lin1, lin2].
    packed_head: Vec<[PackedDense; 4]>,
}

fn tensor_i8(pack: &Pack, name: &str) -> Result<DenseI8, String> {
    let tensor = pack
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?;
    let shape = &tensor.shape;
    if shape.len() != 2 {
        return Err(format!("{name}: expected 2-D INT8"));
    }
    let (data, scales) = tensor.i8().ok_or_else(|| format!("{name}: not INT8"))?;
    Ok(DenseI8 {
        rows: shape[0],
        cols: shape[1],
        data: data.to_vec(),
        scales: scales.to_vec(),
    })
}

fn tensor_f32(pack: &Pack, name: &str) -> Result<Vec<f32>, String> {
    let tensor = pack
        .tensors
        .get(name)
        .ok_or_else(|| format!("missing {name}"))?;
    tensor
        .f32()
        .map(|values| values.to_vec())
        .ok_or_else(|| format!("{name}: not F32"))
}

fn tensor_dense_f32(pack: &Pack, prefix: &str) -> Result<DenseF32, String> {
    tensor_dense_f32_names(pack, &format!("{prefix}.weight"), &format!("{prefix}.bias"))
}

fn tensor_dense_f32_names(
    pack: &Pack,
    weight_name: &str,
    bias_name: &str,
) -> Result<DenseF32, String> {
    let weight_name = weight_name.to_string();
    let bias_name = bias_name.to_string();
    let tensor = pack
        .tensors
        .get(&weight_name)
        .ok_or_else(|| format!("missing {weight_name}"))?;
    let shape = tensor.shape.clone();
    let data = tensor_f32(pack, &weight_name)?;
    let bias = tensor_f32(pack, &bias_name)?;
    if shape.len() != 2 {
        return Err(format!("{weight_name}: expected 2-D"));
    }
    Ok(DenseF32 {
        rows: shape[0],
        cols: shape[1],
        data,
        bias,
    })
}

#[cfg(feature = "canbench")]
struct Rng(u64);

#[cfg(feature = "canbench")]
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[cfg(feature = "canbench")]
fn synth_dense_i8(rng: &mut Rng, rows: usize, cols: usize) -> DenseI8 {
    let mut data = vec![0i8; rows * cols];
    let mut scales = vec![0f32; rows];
    for row in 0..rows {
        scales[row] = 0.01 + (rng.next() % 100) as f32 / 10_000.0;
        for col in 0..cols {
            data[row * cols + col] = ((rng.next() % 251) as i32 - 125) as i8;
        }
    }
    DenseI8 {
        rows,
        cols,
        data,
        scales,
    }
}

#[cfg(feature = "canbench")]
fn synth_dense_f32(rng: &mut Rng, rows: usize, cols: usize) -> DenseF32 {
    let mut data = vec![0f32; rows * cols];
    for value in data.iter_mut() {
        *value = ((rng.next() % 2001) as f32 - 1000.0) / 500_000.0;
    }
    DenseF32 {
        rows,
        cols,
        data,
        bias: vec![0.0; rows],
    }
}

#[cfg(feature = "canbench")]
fn synth_encoder_layer(rng: &mut Rng, hidden: usize, ffn: usize) -> EncoderLayer {
    EncoderLayer {
        attn_norm: vec![1.0; hidden],
        mlp_norm: vec![1.0; hidden],
        wqkv: synth_dense_i8(rng, 3 * hidden, hidden),
        wo: synth_dense_i8(rng, hidden, hidden),
        wi: synth_dense_i8(rng, 2 * ffn, hidden),
        wo_mlp: synth_dense_i8(rng, hidden, ffn),
        sliding: false,
    }
}

#[cfg(feature = "canbench")]
fn synth_head_layer(rng: &mut Rng, hidden: usize, head_ffn: usize) -> HeadLayer {
    HeadLayer {
        norm1_w: vec![1.0; hidden],
        norm1_b: vec![0.0; hidden],
        in_proj: synth_dense_i8(rng, 3 * hidden, hidden),
        in_proj_bias: vec![0.0; 3 * hidden],
        out_proj: synth_dense_i8(rng, hidden, hidden),
        out_proj_bias: vec![0.0; hidden],
        norm2_w: vec![1.0; hidden],
        norm2_b: vec![0.0; hidden],
        lin1: synth_dense_i8(rng, head_ffn, hidden),
        lin1_bias: vec![0.0; head_ffn],
        lin2: synth_dense_i8(rng, hidden, head_ffn),
        lin2_bias: vec![0.0; hidden],
    }
}

#[cfg(feature = "canbench")]
impl Model {
    /// Deterministic synthetic weights with the real shapes, for full-model instruction
    /// measurement. Values only affect softmax branch costs, not the projection/attention
    /// instruction count, so the synthetic path measures the same work as the INT8 pack.
    pub fn synthetic(cfg: ModelConfig) -> Self {
        let hidden = cfg.hidden;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let layers: Vec<EncoderLayer> = (0..cfg.layers)
            .map(|_| synth_encoder_layer(&mut rng, hidden, cfg.ffn))
            .collect();
        let packed_layers = layers
            .iter()
            .map(|layer| {
                [
                    PackedDense::new(
                        &layer.wqkv.data,
                        &layer.wqkv.scales,
                        layer.wqkv.rows,
                        layer.wqkv.cols,
                    ),
                    PackedDense::new(
                        &layer.wo.data,
                        &layer.wo.scales,
                        layer.wo.rows,
                        layer.wo.cols,
                    ),
                    PackedDense::new(
                        &layer.wi.data,
                        &layer.wi.scales,
                        layer.wi.rows,
                        layer.wi.cols,
                    ),
                    PackedDense::new(
                        &layer.wo_mlp.data,
                        &layer.wo_mlp.scales,
                        layer.wo_mlp.rows,
                        layer.wo_mlp.cols,
                    ),
                ]
            })
            .collect();
        let head: Vec<HeadLayer> = (0..cfg.head_layers)
            .map(|_| synth_head_layer(&mut rng, hidden, cfg.head_ffn))
            .collect();
        let packed_head = packed_head_from(&head);
        Self {
            packed_layers,
            packed_head,
            emb: synth_dense_i8(&mut rng, cfg.vocab, hidden),
            emb4: None,
            emb_f32: None,
            vocab_keep: Vec::new(),
            emb_norm: vec![1.0; hidden],
            layers,
            final_norm: vec![1.0; hidden],
            type_emb: vec![0.0; 3 * hidden],
            head,
            scorer_norm_w: vec![1.0; hidden],
            scorer_norm_b: vec![0.0; hidden],
            scorer1: synth_dense_f32(&mut rng, hidden, hidden),
            scorer2: synth_dense_f32(&mut rng, 1, hidden),
            slot_head: None,
            cfg,
        }
    }
}

fn packed_head_from(head: &[HeadLayer]) -> Vec<[PackedDense; 4]> {
    head.iter()
        .map(|layer| {
            [
                PackedDense::new(
                    &layer.in_proj.data,
                    &layer.in_proj.scales,
                    layer.in_proj.rows,
                    layer.in_proj.cols,
                ),
                PackedDense::new(
                    &layer.out_proj.data,
                    &layer.out_proj.scales,
                    layer.out_proj.rows,
                    layer.out_proj.cols,
                ),
                PackedDense::new(
                    &layer.lin1.data,
                    &layer.lin1.scales,
                    layer.lin1.rows,
                    layer.lin1.cols,
                ),
                PackedDense::new(
                    &layer.lin2.data,
                    &layer.lin2.scales,
                    layer.lin2.rows,
                    layer.lin2.cols,
                ),
            ]
        })
        .collect()
}

impl Model {
    pub fn from_pack(pack: &Pack) -> Result<Self, String> {
        let cfg: ModelConfig =
            serde_json::from_slice(pack.config_bytes()?).map_err(|e| format!("config: {e}"))?;
        let mut layers = Vec::with_capacity(cfg.layers);
        for index in 0..cfg.layers {
            let base = format!("encoder.layers.{index}");
            // ModernBERT layer 0 uses nn.Identity for the pre-attention norm (no tensor).
            let attn_norm = if index == 0 {
                Vec::new()
            } else {
                tensor_f32(pack, &format!("{base}.attn_norm.weight"))?
            };
            layers.push(EncoderLayer {
                attn_norm,
                mlp_norm: tensor_f32(pack, &format!("{base}.mlp_norm.weight"))?,
                wqkv: tensor_i8(pack, &format!("{base}.attn.Wqkv.weight"))?,
                wo: tensor_i8(pack, &format!("{base}.attn.Wo.weight"))?,
                wi: tensor_i8(pack, &format!("{base}.mlp.Wi.weight"))?,
                wo_mlp: tensor_i8(pack, &format!("{base}.mlp.Wo.weight"))?,
                sliding: cfg
                    .layer_types
                    .get(index)
                    .map(|kind| kind == "sliding_attention")
                    .unwrap_or(false),
            });
        }
        let packed_layers = layers
            .iter()
            .map(|layer| {
                [
                    PackedDense::new(
                        &layer.wqkv.data,
                        &layer.wqkv.scales,
                        layer.wqkv.rows,
                        layer.wqkv.cols,
                    ),
                    PackedDense::new(
                        &layer.wo.data,
                        &layer.wo.scales,
                        layer.wo.rows,
                        layer.wo.cols,
                    ),
                    PackedDense::new(
                        &layer.wi.data,
                        &layer.wi.scales,
                        layer.wi.rows,
                        layer.wi.cols,
                    ),
                    PackedDense::new(
                        &layer.wo_mlp.data,
                        &layer.wo_mlp.scales,
                        layer.wo_mlp.rows,
                        layer.wo_mlp.cols,
                    ),
                ]
            })
            .collect();
        let head = (0..cfg.head_layers)
            .map(|index| {
                let base = format!("head.layers.{index}");
                Ok(HeadLayer {
                    norm1_w: tensor_f32(pack, &format!("{base}.norm1.weight"))?,
                    norm1_b: tensor_f32(pack, &format!("{base}.norm1.bias"))?,
                    in_proj: tensor_i8(pack, &format!("{base}.self_attn.in_proj_weight"))?,
                    in_proj_bias: tensor_f32(pack, &format!("{base}.self_attn.in_proj_bias"))?,
                    out_proj: tensor_i8(pack, &format!("{base}.self_attn.out_proj.weight"))?,
                    out_proj_bias: tensor_f32(pack, &format!("{base}.self_attn.out_proj.bias"))?,
                    norm2_w: tensor_f32(pack, &format!("{base}.norm2.weight"))?,
                    norm2_b: tensor_f32(pack, &format!("{base}.norm2.bias"))?,
                    lin1: tensor_i8(pack, &format!("{base}.linear1.weight"))?,
                    lin1_bias: tensor_f32(pack, &format!("{base}.linear1.bias"))?,
                    lin2: tensor_i8(pack, &format!("{base}.linear2.weight"))?,
                    lin2_bias: tensor_f32(pack, &format!("{base}.linear2.bias"))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let packed_head = packed_head_from(&head);
        let emb_tensor = pack
            .tensors
            .get("encoder.embeddings.tok_embeddings.weight")
            .ok_or_else(|| "missing embedding".to_string())?;
        let vocab_keep: Vec<u32> = pack
            .tensors
            .get("__vocab__")
            .map(|vocab| {
                vocab
                    .bytes()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| u32::from_le_bytes(*chunk))
                    .collect()
            })
            .unwrap_or_default();
        let (emb, emb4, emb_f32) = if emb_tensor.dtype == 0 {
            (
                DenseI8 {
                    rows: 0,
                    cols: 0,
                    data: Vec::new(),
                    scales: Vec::new(),
                },
                None,
                Some(
                    emb_tensor
                        .f32()
                        .ok_or_else(|| "embedding dtype is not F32".to_string())?
                        .to_vec(),
                ),
            )
        } else if let Some((data, scales)) = emb_tensor.int4() {
            (
                DenseI8 {
                    rows: 0,
                    cols: 0,
                    data: Vec::new(),
                    scales: Vec::new(),
                },
                Some(Embed4 {
                    rows: emb_tensor.shape[0],
                    cols: emb_tensor.shape[1],
                    data: data.to_vec(),
                    scales: scales.to_vec(),
                }),
                None,
            )
        } else {
            (
                tensor_i8(pack, "encoder.embeddings.tok_embeddings.weight")?,
                None,
                None,
            )
        };
        let slot_head = match pack.tensors.get("slot_head.weight") {
            Some(tensor) => {
                let weight = tensor
                    .f32()
                    .ok_or_else(|| "slot_head.weight: not F32".to_string())?
                    .to_vec();
                Some(SlotHead {
                    weight,
                    bias: tensor_f32(pack, "slot_head.bias")?,
                    rows: tensor.shape[0],
                    cols: tensor.shape[1],
                })
            }
            None => None,
        };
        Ok(Self {
            packed_layers,
            packed_head,
            emb,
            emb4,
            emb_f32,
            vocab_keep,
            emb_norm: tensor_f32(pack, "encoder.embeddings.norm.weight")?,
            final_norm: tensor_f32(pack, "encoder.final_norm.weight")?,
            type_emb: tensor_f32(pack, "type_emb.weight")?,
            scorer_norm_w: tensor_f32(pack, "scorer.0.weight")?,
            scorer_norm_b: tensor_f32(pack, "scorer.0.bias")?,
            scorer1: tensor_dense_f32(pack, "scorer.1")?,
            scorer2: tensor_dense_f32(pack, "scorer.3")?,
            slot_head,
            cfg,
            layers,
            head,
        })
    }

    pub fn hidden(&self) -> usize {
        self.cfg.hidden
    }

    pub fn slot_tag_names(&self) -> &[String] {
        &self.cfg.slot_tag_names
    }

    pub fn route_options(&self) -> &[String] {
        &self.cfg.route_options
    }

    /// Forward a whole question, splitting it into prompt windows and taking the element-wise
    /// maximum of the window routing probabilities (chunked long-question contract).
    pub fn forward_question(
        &self,
        question_ids: &[u32],
    ) -> (Vec<f32>, Option<Vec<u8>>, Option<Vec<f32>>) {
        let single_window =
            self.cfg.short_window_tokens > 0 && question_ids.len() <= self.cfg.short_window_tokens;
        let window = if single_window || self.cfg.window_tokens == 0 {
            question_ids.len().max(1)
        } else {
            self.cfg.window_tokens
        };
        let marker_count = if self.cfg.route_options.is_empty() {
            6
        } else {
            self.cfg.route_options.len()
        };
        let none_index = self
            .cfg
            .route_options
            .iter()
            .position(|option| option == "none-of-these");
        let mut none_sum = 0.0f32;
        let mut window_count = 0usize;
        let mut probabilities: Option<Vec<f32>> = None;
        let mut tags: Option<Vec<u8>> = self
            .slot_head
            .as_ref()
            .map(|_| vec![0u8; question_ids.len()]);
        let mut scores: Option<Vec<f32>> = self
            .slot_head
            .as_ref()
            .map(|_| vec![0.0f32; question_ids.len()]);
        let stride = if self.cfg.window_stride == 0 {
            window
        } else {
            self.cfg.window_stride.min(window).max(1)
        };
        let mut best_distance: Vec<usize> = vec![0; question_ids.len()];
        let mut start = 0usize;
        loop {
            let end = (start + window).min(question_ids.len());
            let mut prompt = Vec::with_capacity(end - start + 7);
            prompt.push(self.cfg.bos_token_id);
            prompt.extend_from_slice(&question_ids[start..end]);
            prompt.extend(std::iter::repeat_n(self.cfg.mask_token_id, marker_count));
            let markers: Vec<usize> = (prompt.len() - marker_count..prompt.len()).collect();
            let (window_probabilities, window_tags, window_scores) =
                self.forward_with_slots(&prompt, &markers);
            if let Some(index) = none_index {
                none_sum += window_probabilities[index];
                window_count += 1;
            }
            match &mut probabilities {
                Some(current) => {
                    for (slot, value) in current.iter_mut().zip(&window_probabilities) {
                        *slot = slot.max(*value);
                    }
                }
                None => probabilities = Some(window_probabilities),
            }
            if let (Some(tags), Some(window_tags)) = (&mut tags, window_tags) {
                let length = end - start;
                for offset in 0..length {
                    // Prefer the tag from the window where this token is farthest from an edge;
                    // overlapping windows then cover spans that sit on a 32-token boundary.
                    let distance = offset.min(length - 1 - offset);
                    if distance >= best_distance[start + offset] {
                        best_distance[start + offset] = distance;
                        tags[start + offset] = window_tags[1 + offset];
                        if let (Some(scores), Some(window_scores)) = (&mut scores, &window_scores) {
                            scores[start + offset] = window_scores[1 + offset];
                        }
                    }
                }
            }
            if end >= question_ids.len() {
                break;
            }
            start += stride;
        }
        let mut probabilities = probabilities.unwrap_or_default();
        if let (Some(index), true) = (none_index, window_count > 1) {
            // Filler-only windows should not make the question look out of scope: keep the
            // per-class maximum for the routable options but average the abstain option.
            probabilities[index] = none_sum / window_count as f32;
            let total: f32 = probabilities.iter().sum();
            if total > 0.0 {
                for value in &mut probabilities {
                    *value /= total;
                }
            }
        }
        (probabilities, tags, scores)
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let hidden = self.cfg.hidden;
        let mut out = vec![0.0f32; ids.len() * hidden];
        for (token, id) in ids.iter().enumerate() {
            let row = if self.vocab_keep.is_empty() {
                *id as usize
            } else {
                match self.vocab_keep.binary_search(id) {
                    Ok(index) => index + 1,
                    Err(_) => 0,
                }
            };
            if let Some(data) = &self.emb_f32 {
                let base = row * hidden;
                out[token * hidden..(token + 1) * hidden]
                    .copy_from_slice(&data[base..base + hidden]);
            } else if let Some(emb4) = &self.emb4 {
                let row_bytes = hidden / 2;
                let base = row * row_bytes;
                let scale = emb4.scales[row];
                for dim in 0..hidden {
                    let byte = emb4.data[base + dim / 2];
                    let nibble = if dim % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let value = if nibble >= 8 {
                        nibble as i8 - 16
                    } else {
                        nibble as i8
                    };
                    out[token * hidden + dim] = value as f32 * scale;
                }
            } else {
                let scale = self.emb.scales[row];
                let base = row * hidden;
                for dim in 0..hidden {
                    out[token * hidden + dim] = self.emb.data[base + dim] as f32 * scale;
                }
            }
            let mut normed = vec![0.0f32; hidden];
            normed.copy_from_slice(&out[token * hidden..(token + 1) * hidden]);
            layer_norm(&mut normed, &self.emb_norm, self.cfg.hidden_eps);
            out[token * hidden..(token + 1) * hidden].copy_from_slice(&normed);
        }
        out
    }

    fn dense_f32(&self, dense: &DenseF32, x: &[f32], out: &mut [f32]) {
        gemv_f32_blocked(&dense.data, dense.rows, dense.cols, x, out);
        for (value, bias) in out.iter_mut().zip(&dense.bias) {
            *value += bias;
        }
    }

    pub fn forward(&self, ids: &[u32], markers: &[usize]) -> Vec<f32> {
        self.forward_with_slots(ids, markers).0
    }

    /// One forward pass returning the routing probabilities and, when the pack carries a slot
    /// head, the per-token BIO tag ids.
    pub fn forward_with_slots(
        &self,
        ids: &[u32],
        markers: &[usize],
    ) -> (Vec<f32>, Option<Vec<u8>>, Option<Vec<f32>>) {
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let seq = ids.len();
        let mut x = self.embed(ids);
        sig("embed", &x);
        let mut cos = vec![0.0f32; seq * (cfg.head_dim / 2)];
        let mut sin = vec![0.0f32; seq * (cfg.head_dim / 2)];
        for token in 0..seq {
            for pair in 0..cfg.head_dim / 2 {
                let theta = 1.0 / cfg.rope_theta.powf((2 * pair) as f32 / cfg.head_dim as f32);
                let angle = token as f32 * theta;
                cos[token * (cfg.head_dim / 2) + pair] = angle.cos();
                sin[token * (cfg.head_dim / 2) + pair] = angle.sin();
            }
        }
        let window = 65usize;
        for (index, layer) in self.layers.iter().enumerate() {
            x = self.encoder_layer(
                layer,
                &self.packed_layers[index],
                x,
                seq,
                &cos,
                &sin,
                window,
            );
            sig(&format!("enc{index}"), &x);
        }
        for token in 0..seq {
            for dim in 0..hidden {
                x[token * hidden + dim] += self.type_emb[dim]; // qtype 0 for choice questions
            }
        }
        sig("type_emb", &x);
        let (tags, tag_scores) = match self.slot_head.as_ref() {
            Some(head) => {
                let mut tags = vec![0u8; seq];
                let mut confidences = vec![0.0f32; seq];
                let threshold = self.cfg.slot_top2_threshold;
                for token in 0..seq {
                    let row = &x[token * hidden..(token + 1) * hidden];
                    let mut scores = Vec::with_capacity(head.rows);
                    for tag in 0..head.rows {
                        let weights = &head.weight[tag * head.cols..(tag + 1) * head.cols];
                        let score: f32 = weights
                            .iter()
                            .zip(row.iter())
                            .map(|(weight, value)| weight * value)
                            .sum::<f32>()
                            + head.bias[tag];
                        scores.push(score);
                    }
                    let mut best = 0usize;
                    let mut second = 0usize;
                    let mut best_score = f32::NEG_INFINITY;
                    let mut second_score = f32::NEG_INFINITY;
                    for (tag, score) in scores.iter().enumerate() {
                        if *score > best_score {
                            second_score = best_score;
                            second = best;
                            best_score = *score;
                            best = tag;
                        } else if *score > second_score {
                            second_score = *score;
                            second = tag;
                        }
                    }
                    let total: f32 = scores.iter().map(|score| (score - best_score).exp()).sum();
                    let best_probability = 1.0 / total;
                    let second_probability = (second_score - best_score).exp() / total;
                    let mut confidence = best_probability;
                    if threshold > 0.0
                        && best == 0
                        && second != 0
                        && second_probability >= threshold
                    {
                        best = second;
                        confidence = second_probability;
                    }
                    tags[token] = best as u8;
                    confidences[token] = confidence;
                }
                (Some(tags), Some(confidences))
            }
            None => (None, None),
        };
        for (index, layer) in self.head.iter().enumerate() {
            x = self.head_layer(layer, &self.packed_head[index], x, seq);
            sig(&format!("head{index}"), &x);
        }
        let logits = self.scorer(x, markers);
        sig("logits", &logits);
        (logits, tags, tag_scores)
    }

    #[allow(clippy::too_many_arguments)]
    fn encoder_layer(
        &self,
        layer: &EncoderLayer,
        packed: &[PackedDense; 4],
        mut x: Vec<f32>,
        seq: usize,
        cos: &[f32],
        sin: &[f32],
        window: usize,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let head_dim = cfg.head_dim;
        let heads = cfg.heads;
        let mut normed = vec![0.0f32; hidden];
        let mut q = vec![0.0f32; seq * hidden];
        let mut k = vec![0.0f32; seq * hidden];
        let mut v = vec![0.0f32; seq * hidden];
        let mut x4 = vec![0i8; 4 * hidden];
        let mut x4_scales = vec![1f32; 4];
        let mut qkv4 = vec![0.0f32; 4 * 3 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    normed.copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
                    if !layer.attn_norm.is_empty() {
                        layer_norm(&mut normed, &layer.attn_norm, cfg.hidden_eps);
                    }
                    x4_scales[lane] =
                        quantize_row(&normed, &mut x4[lane * hidden..(lane + 1) * hidden]);
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[0].gemv4(&x4, &x4_scales, &mut qkv4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    let base = lane * 3 * hidden;
                    q[token * hidden..(token + 1) * hidden]
                        .copy_from_slice(&qkv4[base..base + hidden]);
                    k[token * hidden..(token + 1) * hidden]
                        .copy_from_slice(&qkv4[base + hidden..base + 2 * hidden]);
                    v[token * hidden..(token + 1) * hidden]
                        .copy_from_slice(&qkv4[base + 2 * hidden..base + 3 * hidden]);
                }
            }
        }
        apply_rope(&mut q, seq, heads, head_dim, cos, sin);
        apply_rope(&mut k, seq, heads, head_dim, cos, sin);
        // Head-major attention.
        let mut qh = vec![0.0f32; heads * seq * head_dim];
        let mut kh = vec![0.0f32; heads * seq * head_dim];
        let mut vh = vec![0.0f32; heads * seq * head_dim];
        for head in 0..heads {
            for token in 0..seq {
                let src = token * hidden + head * head_dim;
                let dst = (head * seq + token) * head_dim;
                qh[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
                kh[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
                vh[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
            }
        }
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attn = vec![0.0f32; seq * hidden];
        let mut scores = vec![0.0f32; seq];
        let mut out_row = vec![0.0f32; head_dim];
        for head in 0..heads {
            let base = head * seq * head_dim;
            for query in 0..seq {
                let q_row = &qh[base + query * head_dim..base + (query + 1) * head_dim];
                let lo = if layer.sliding {
                    query.saturating_sub(window)
                } else {
                    0
                };
                let hi = if layer.sliding {
                    (query + window + 1).min(seq)
                } else {
                    seq
                };
                for key in lo..hi {
                    let k_row = &kh[base + key * head_dim..base + (key + 1) * head_dim];
                    scores[key - lo] = dot_f32(q_row, k_row) * scale;
                }
                softmax(&mut scores[..hi - lo]);
                out_row.fill(0.0);
                for key in lo..hi {
                    let v_row = &vh[base + key * head_dim..base + (key + 1) * head_dim];
                    axpy(scores[key - lo], v_row, &mut out_row);
                }
                let dst = query * hidden + head * head_dim;
                attn[dst..dst + head_dim].copy_from_slice(&out_row);
            }
        }
        let mut proj4 = vec![0.0f32; 4 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    x4_scales[lane] = quantize_row(
                        &attn[token * hidden..(token + 1) * hidden],
                        &mut x4[lane * hidden..(lane + 1) * hidden],
                    );
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[1].gemv4(&x4, &x4_scales, &mut proj4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    for dim in 0..hidden {
                        x[token * hidden + dim] += proj4[lane * hidden + dim];
                    }
                }
            }
        }
        // MLP with GLU.
        let ffn = cfg.ffn;
        let mut x4 = vec![0i8; 4 * hidden];
        let mut x4_scales = vec![1f32; 4];
        let mut up4 = vec![0.0f32; 4 * 2 * ffn];
        let mut ffn4 = vec![0i8; 4 * ffn];
        let mut ffn4_scales = vec![1f32; 4];
        let mut down4 = vec![0.0f32; 4 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    normed.copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
                    layer_norm(&mut normed, &layer.mlp_norm, cfg.hidden_eps);
                    x4_scales[lane] =
                        quantize_row(&normed, &mut x4[lane * hidden..(lane + 1) * hidden]);
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[2].gemv4(&x4, &x4_scales, &mut up4);
            for lane in 0..4 {
                let base = lane * 2 * ffn;
                let mut gate = vec![0.0f32; ffn];
                for index in 0..ffn {
                    gate[index] = gelu(up4[base + index]) * up4[base + ffn + index];
                }
                ffn4_scales[lane] = quantize_row(&gate, &mut ffn4[lane * ffn..(lane + 1) * ffn]);
            }
            packed[3].gemv4(&ffn4, &ffn4_scales, &mut down4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    for dim in 0..hidden {
                        x[token * hidden + dim] += down4[lane * hidden + dim];
                    }
                }
            }
        }
        // Final encoder norm is applied after all layers.
        if std::ptr::eq(layer, self.layers.last().unwrap()) {
            for token in 0..seq {
                let mut row = x[token * hidden..(token + 1) * hidden].to_vec();
                layer_norm(&mut row, &self.final_norm, cfg.hidden_eps);
                x[token * hidden..(token + 1) * hidden].copy_from_slice(&row);
            }
        }
        x
    }

    fn head_layer(
        &self,
        layer: &HeadLayer,
        packed: &[PackedDense; 4],
        mut x: Vec<f32>,
        seq: usize,
    ) -> Vec<f32> {
        let hidden = self.cfg.hidden;
        let heads = self.cfg.heads;
        let head_dim = self.cfg.head_dim;
        // norm1 + attention + residual
        let mut normed = vec![0.0f32; seq * hidden];
        for token in 0..seq {
            normed[token * hidden..(token + 1) * hidden]
                .copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
            let row = &mut normed[token * hidden..(token + 1) * hidden];
            layernorm_affine(row, &layer.norm1_w, &layer.norm1_b, 1e-5);
        }
        let mut q = vec![0.0f32; seq * hidden];
        let mut k = vec![0.0f32; seq * hidden];
        let mut v = vec![0.0f32; seq * hidden];
        let mut x4 = vec![0i8; 4 * hidden];
        let mut x4_scales = vec![1f32; 4];
        let mut qkv4 = vec![0.0f32; 4 * 3 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    x4_scales[lane] = quantize_row(
                        &normed[token * hidden..(token + 1) * hidden],
                        &mut x4[lane * hidden..(lane + 1) * hidden],
                    );
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[0].gemv4(&x4, &x4_scales, &mut qkv4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    let base = lane * 3 * hidden;
                    for dim in 0..hidden {
                        let bias = &layer.in_proj_bias;
                        q[token * hidden + dim] = qkv4[base + dim] + bias[dim];
                        k[token * hidden + dim] = qkv4[base + hidden + dim] + bias[hidden + dim];
                        v[token * hidden + dim] =
                            qkv4[base + 2 * hidden + dim] + bias[2 * hidden + dim];
                    }
                }
            }
        }
        let mut out = vec![0.0f32; seq * hidden];
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; seq];
        let mut out_row = vec![0.0f32; head_dim];
        for head in 0..heads {
            for query in 0..seq {
                let q_row =
                    &q[query * hidden + head * head_dim..query * hidden + (head + 1) * head_dim];
                for key in 0..seq {
                    let k_row =
                        &k[key * hidden + head * head_dim..key * hidden + (head + 1) * head_dim];
                    scores[key] = dot_f32(q_row, k_row) * scale;
                }
                softmax(&mut scores);
                out_row.fill(0.0);
                for key in 0..seq {
                    let v_row =
                        &v[key * hidden + head * head_dim..key * hidden + (head + 1) * head_dim];
                    axpy(scores[key], v_row, &mut out_row);
                }
                let dst = query * hidden + head * head_dim;
                out[dst..dst + head_dim].copy_from_slice(&out_row);
            }
        }
        let mut proj4 = vec![0.0f32; 4 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    x4_scales[lane] = quantize_row(
                        &out[token * hidden..(token + 1) * hidden],
                        &mut x4[lane * hidden..(lane + 1) * hidden],
                    );
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[1].gemv4(&x4, &x4_scales, &mut proj4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    for dim in 0..hidden {
                        x[token * hidden + dim] +=
                            proj4[lane * hidden + dim] + layer.out_proj_bias[dim];
                    }
                }
            }
        }
        // norm2 + relu FFN + residual
        let head_ffn = self.cfg.head_ffn;
        let mut normed2 = vec![0.0f32; hidden];
        let mut up4 = vec![0.0f32; 4 * head_ffn];
        let mut ffn4 = vec![0i8; 4 * head_ffn];
        let mut ffn4_scales = vec![1f32; 4];
        let mut down4 = vec![0.0f32; 4 * hidden];
        for tile in (0..seq).step_by(4) {
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    normed2.copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
                    layernorm_affine(&mut normed2, &layer.norm2_w, &layer.norm2_b, 1e-5);
                    x4_scales[lane] =
                        quantize_row(&normed2, &mut x4[lane * hidden..(lane + 1) * hidden]);
                } else {
                    x4[lane * hidden..(lane + 1) * hidden].fill(0);
                    x4_scales[lane] = 1.0;
                }
            }
            packed[2].gemv4(&x4, &x4_scales, &mut up4);
            for lane in 0..4 {
                let base = lane * head_ffn;
                for index in 0..head_ffn {
                    let value = up4[base + index] + layer.lin1_bias[index];
                    up4[base + index] = value.max(0.0);
                }
                ffn4_scales[lane] = quantize_row(
                    &up4[base..base + head_ffn],
                    &mut ffn4[lane * head_ffn..(lane + 1) * head_ffn],
                );
            }
            packed[3].gemv4(&ffn4, &ffn4_scales, &mut down4);
            for lane in 0..4 {
                let token = tile + lane;
                if token < seq {
                    for dim in 0..hidden {
                        x[token * hidden + dim] +=
                            down4[lane * hidden + dim] + layer.lin2_bias[dim];
                    }
                }
            }
        }
        x
    }

    fn scorer(&self, x: Vec<f32>, markers: &[usize]) -> Vec<f32> {
        let hidden = self.cfg.hidden;
        let mut logits = Vec::with_capacity(markers.len());
        let mut proj = vec![0.0f32; hidden];
        let mut out = vec![0.0f32; 1];
        for &marker in markers {
            let row = &mut x[marker * hidden..(marker + 1) * hidden].to_vec();
            layernorm_affine(row, &self.scorer_norm_w, &self.scorer_norm_b, 1e-5);
            self.dense_f32(&self.scorer1, row, &mut proj);
            for value in proj.iter_mut() {
                *value = gelu(*value);
            }
            self.dense_f32(&self.scorer2, &proj, &mut out);
            logits.push(out[0]);
        }
        softmax(&mut logits);
        logits
    }
}

fn apply_rope(
    values: &mut [f32],
    seq: usize,
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for token in 0..seq {
        for head in 0..heads {
            let base = token * heads * head_dim + head * head_dim;
            for pair in 0..half {
                let c = cos[token * half + pair];
                let s = sin[token * half + pair];
                let first = values[base + pair];
                let second = values[base + pair + half];
                values[base + pair] = first * c - second * s;
                values[base + pair + half] = first * s + second * c;
            }
        }
    }
}

fn layernorm_affine(row: &mut [f32], weight: &[f32], bias: &[f32], eps: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (variance + eps).sqrt();
    for ((value, weight), bias) in row.iter_mut().zip(weight).zip(bias) {
        *value = (*value - mean) * inv * weight + bias;
    }
}

fn softmax(row: &mut [f32]) {
    let max = row
        .iter()
        .fold(f32::NEG_INFINITY, |acc, value| acc.max(*value));
    let mut sum = 0.0;
    for value in row.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    for value in row.iter_mut() {
        *value /= sum;
    }
}

fn sig(label: &str, values: &[f32]) {
    if std::env::var("LAYA_DEBUG").is_err() {
        return;
    }
    let first: Vec<f32> = values.iter().take(8).cloned().collect();
    let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    eprintln!("SIG {label} first={first:?} mean={mean:.6} norm={norm:.6}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numeric parity check against the PyTorch reference. Enabled only when the generated pack
    /// and reference file are present (they are large build artifacts, not repo fixtures):
    /// `GLEV_PACK=... GLEV_REF=... cargo test -p glev-infer forward_matches_reference -- --nocapture`
    #[test]
    fn forward_matches_reference() {
        let Some(pack_path) = std::env::var("GLEV_PACK").ok() else {
            return;
        };
        let Some(reference_path) = std::env::var("GLEV_REF").ok() else {
            return;
        };
        let bytes = std::fs::read(&pack_path).expect("read pack");
        let pack = Pack::parse(&bytes).expect("parse pack");
        let model = Model::from_pack(&pack).expect("build model");
        drop(pack);
        let references: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(&reference_path).expect("read reference"))
                .expect("parse reference");
        let mut worst = 0.0f32;
        for reference in &references {
            let ids: Vec<u32> = reference["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as u32)
                .collect();
            let markers: Vec<usize> = reference["markers"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_u64().unwrap() as usize)
                .collect();
            let expected: Vec<f32> = reference["probs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap() as f32)
                .collect();
            let got = model.forward(&ids, &markers);
            let diff = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            worst = worst.max(diff);
            let argmax_got = got
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let argmax_expected = expected
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            eprintln!("argmax expected {argmax_expected} got {argmax_got}; max|diff| {diff:.4}");
            assert_eq!(
                argmax_expected, argmax_got,
                "forward picks a different option"
            );
        }
        eprintln!("worst max|diff| = {worst:.4}");
        // Per-row activation INT8 drifts more than the weight-only simulation; near-tie
        // questions amplify it. Argmax must still match exactly.
        assert!(
            worst < 0.3,
            "forward diverges from the PyTorch reference: {worst}"
        );
    }
}
