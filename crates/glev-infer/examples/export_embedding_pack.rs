//! Export a Hugging Face ModernBERT embedding model (bekko-embedding-v1) or cross-encoder
//! (hs-rerank-1) to a glev weight pack.
//!
//! ```text
//! cargo run --release -p glev-infer --example export_embedding_pack -- \
//!     MODEL_DIR OUT.pack [--table int8|int4|f32] [--layers int8|f32] [--late DIR]
//!     [--image OUT.glevemb1]
//! ```
//!
//! `--image PATH` also writes the `GLEVEMB1` image a deployment publishes (`glev_infer::assets`):
//! `MODEL_DIR/tokenizer.json` and the pack behind one header. Gleaph's operator publishes it with
//! `gleaph-operator release embedding-model`.
//!
//! `--late DIR` adds the late-interaction head and codebook for `RERANK` (`glev_infer::late`):
//! `DIR/quant.json` (`dims`, `centroids`, `bits`, `cap`, `hidden`, `cutoffs`, `weights`),
//! `DIR/head.f32` (`hidden x dims`) and `DIR/centroids.f32` (`centroids x dims`), raw
//! little-endian `f32`, as `experiments/decision_rag/late-v1/` holds them.
//!
//! `MODEL_DIR` holds `config.json` and `model.safetensors` (BF16, F16 or F32; tensor names with or
//! without the `model.` prefix). The encoder is exported: token table, embedding norm, the layers and
//! the final norm; and of a model with a classifier, which makes a ranking pack
//! (`glev_infer::ranking`), its head in F32. Projections are per-row symmetric INT8 by default; norms stay F32.
//! The token table defaults to per-row INT8; `int4` packs two signed nibbles per byte. A
//! `OUT.manifest.json` beside the pack records the config, per-tensor sizes and the sha256.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use glev_infer::kernels::row_scales;
use glev_kernels_pack::{DTYPE_F32, DTYPE_INT8, Tensor, build};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const DTYPE_INT4: u8 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Precision {
    F32,
    Int8,
    Int4,
}

fn parse_precision(value: &str) -> Result<Precision, String> {
    match value {
        "f32" => Ok(Precision::F32),
        "int8" => Ok(Precision::Int8),
        "int4" => Ok(Precision::Int4),
        other => Err(format!("unknown precision {other}")),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        (0, _) => {
            // Subnormal: value = mantissa * 2^-24.
            let value = mantissa as f32 * 2f32.powi(-24);
            return if sign == 0 { value } else { -value };
        }
        (0x1f, _) => 0x7f80_0000 | (mantissa << 13),
        _ => ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// Reads every tensor of a safetensors file as F32, keyed by name without a `model.` prefix.
/// Tensor name -> (shape, F32 values).
type Tensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn read_safetensors(path: &Path) -> Result<Tensors, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let header_len = u64::from_le_bytes(
        bytes
            .get(..8)
            .ok_or("short safetensors file")?
            .try_into()
            .map_err(|_| "short safetensors file")?,
    ) as usize;
    let header: BTreeMap<String, Value> = serde_json::from_slice(
        bytes
            .get(8..8 + header_len)
            .ok_or("truncated safetensors header")?,
    )
    .map_err(|error| format!("safetensors header: {error}"))?;
    let data = &bytes[8 + header_len..];
    let mut tensors = BTreeMap::new();
    for (name, info) in header {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info["dtype"].as_str().ok_or("tensor without dtype")?;
        let shape: Vec<usize> = info["shape"]
            .as_array()
            .ok_or("tensor without shape")?
            .iter()
            .map(|dim| dim.as_u64().map(|dim| dim as usize).ok_or("bad dim"))
            .collect::<Result<_, _>>()?;
        let offsets = info["data_offsets"].as_array().ok_or("no offsets")?;
        let start = offsets[0].as_u64().ok_or("bad offset")? as usize;
        let end = offsets[1].as_u64().ok_or("bad offset")? as usize;
        let raw = data.get(start..end).ok_or("tensor out of bounds")?;
        let values: Vec<f32> = match dtype {
            "BF16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|pair| f16_to_f32(u16::from_le_bytes(*pair)))
                .collect(),
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|quad| f32::from_le_bytes(*quad))
                .collect(),
            other => return Err(format!("{name}: unsupported dtype {other}")),
        };
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("{name}: payload does not match its shape"));
        }
        let name = name.strip_prefix("model.").unwrap_or(&name).to_string();
        tensors.insert(name, (shape, values));
    }
    Ok(tensors)
}

fn f32_tensor(shape: Vec<usize>, values: &[f32]) -> Tensor {
    Tensor {
        dtype: DTYPE_F32,
        shape,
        data: values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        scales: Vec::new(),
    }
}

fn int8_tensor(rows: usize, cols: usize, values: &[f32]) -> Tensor {
    let (quantized, scales) = row_scales(values, rows, cols);
    Tensor {
        dtype: DTYPE_INT8,
        shape: vec![rows, cols],
        data: quantized.iter().map(|value| *value as u8).collect(),
        scales,
    }
}

/// Per-row symmetric INT4 (`max_abs / 7`), two's-complement nibbles, low nibble first.
fn int4_tensor(rows: usize, cols: usize, values: &[f32]) -> Tensor {
    let mut data = Vec::with_capacity(rows * cols / 2);
    let mut scales = Vec::with_capacity(rows);
    for row in values.chunks_exact(cols) {
        let max_abs = row.iter().fold(0f32, |acc, value| acc.max(value.abs()));
        let scale = (max_abs / 7.0).max(1e-8);
        scales.push(scale);
        for pair in row.as_chunks::<2>().0 {
            let low = (pair[0] / scale).round().clamp(-8.0, 7.0) as i8 as u8 & 0x0f;
            let high = (pair[1] / scale).round().clamp(-8.0, 7.0) as i8 as u8 & 0x0f;
            data.push(low | (high << 4));
        }
    }
    Tensor {
        dtype: DTYPE_INT4,
        shape: vec![rows, cols],
        data,
        scales,
    }
}

fn quantized(precision: Precision, shape: Vec<usize>, values: &[f32]) -> Result<Tensor, String> {
    let [rows, cols] = shape[..] else {
        return Err(format!("expected a 2-D tensor, found {shape:?}"));
    };
    Ok(match precision {
        Precision::F32 => f32_tensor(shape, values),
        Precision::Int8 => int8_tensor(rows, cols, values),
        Precision::Int4 => int4_tensor(rows, cols, values),
    })
}

fn config_from_hf(hf: &Value) -> Result<Value, String> {
    let get = |key: &str| hf[key].as_u64().ok_or(format!("config.json: no {key}"));
    for flag in ["attention_bias", "mlp_bias", "norm_bias"] {
        if hf[flag].as_bool() == Some(true) {
            return Err(format!("{flag} = true is not supported"));
        }
    }
    let hidden = get("hidden_size")?;
    let heads = get("num_attention_heads")?;
    let layers = get("num_hidden_layers")?;
    let layer_types: Vec<String> = match hf["layer_types"].as_array() {
        Some(types) => types
            .iter()
            .map(|kind| kind.as_str().map(str::to_string).ok_or("bad layer type"))
            .collect::<Result<_, _>>()?,
        None => {
            // Transformers' rule: a layer is global when its index is a multiple of the period.
            let every = hf["global_attn_every_n_layers"].as_u64().unwrap_or(3);
            (0..layers)
                .map(|index| {
                    if index % every == 0 {
                        "full_attention".to_string()
                    } else {
                        "sliding_attention".to_string()
                    }
                })
                .collect()
        }
    };
    // Transformers 5 writes the thetas under `rope_parameters`, by layer type.
    let theta = |key: &str, layers: &str, fallback: f64| {
        hf["rope_parameters"][layers]["rope_theta"]
            .as_f64()
            .or_else(|| hf[key].as_f64())
            .unwrap_or(fallback)
    };
    let global = theta("global_rope_theta", "full_attention", 160_000.0);
    Ok(json!({
        "kind": "embedding",
        "hidden": hidden,
        "ffn": get("intermediate_size")?,
        "heads": heads,
        "head_dim": hidden / heads,
        "layers": layers,
        "layer_types": layer_types,
        "norm_eps": hf["norm_eps"].as_f64().unwrap_or(1e-5),
        "global_rope_theta": global,
        "local_rope_theta": theta("local_rope_theta", "sliding_attention", global),
        // Transformers' ModernBERT SDPA mask: |q - k| <= local_attention // 2.
        "sliding_window": hf["local_attention"].as_u64().unwrap_or(128) / 2,
        "activation": hf["hidden_activation"].as_str().unwrap_or("gelu"),
        "vocab": get("vocab_size")?,
        "max_tokens": get("max_position_embeddings")?,
        "bos_token_id": get("bos_token_id")?,
        "eos_token_id": get("eos_token_id")?,
        "pad_token_id": get("pad_token_id")?,
    }))
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: export_embedding_pack MODEL_DIR OUT.pack [--table int8|int4|f32] [--layers int8|f32] [--late DIR] [--image OUT.glevemb1]";
    let model_dir = PathBuf::from(args.next().ok_or(usage)?);
    let out = PathBuf::from(args.next().ok_or(usage)?);
    let mut table_precision = Precision::Int8;
    let mut layer_precision = Precision::Int8;
    let mut late_dir: Option<PathBuf> = None;
    let mut image_out: Option<PathBuf> = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(usage)?;
        match flag.as_str() {
            "--table" => table_precision = parse_precision(&value)?,
            "--layers" => layer_precision = parse_precision(&value)?,
            "--late" => late_dir = Some(PathBuf::from(value)),
            "--image" => image_out = Some(PathBuf::from(value)),
            _ => return Err(usage.into()),
        }
    }
    if layer_precision == Precision::Int4 {
        return Err("layers support int8 or f32".into());
    }
    let hf: Value = serde_json::from_slice(
        &std::fs::read(model_dir.join("config.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let mut config = config_from_hf(&hf)?;
    let mut tensors = read_safetensors(&model_dir.join("model.safetensors"))?;
    let mut packed = Vec::new();
    let take = |tensors: &mut Tensors, name: &str| {
        tensors
            .remove(name)
            .ok_or_else(|| format!("model has no {name}"))
    };
    let (shape, values) = take(&mut tensors, "embeddings.tok_embeddings.weight")?;
    packed.push((
        "encoder.embeddings.tok_embeddings.weight".to_string(),
        quantized(table_precision, shape, &values)?,
    ));
    for name in ["embeddings.norm.weight", "final_norm.weight"] {
        let (shape, values) = take(&mut tensors, name)?;
        packed.push((format!("encoder.{name}"), f32_tensor(shape, &values)));
    }
    let layers = config["layers"].as_u64().unwrap_or(0);
    for index in 0..layers {
        for part in ["attn_norm", "mlp_norm"] {
            let name = format!("layers.{index}.{part}.weight");
            if index == 0 && part == "attn_norm" {
                continue; // nn.Identity in ModernBERT layer 0
            }
            let (shape, values) = take(&mut tensors, &name)?;
            packed.push((format!("encoder.{name}"), f32_tensor(shape, &values)));
        }
        for part in ["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo"] {
            let name = format!("layers.{index}.{part}.weight");
            let (shape, values) = take(&mut tensors, &name)?;
            packed.push((
                format!("encoder.{name}"),
                quantized(layer_precision, shape, &values)?,
            ));
        }
    }
    if tensors.contains_key("classifier.weight") {
        add_head(&hf, &mut tensors, &mut config, &mut packed)?;
    }
    if let Some(dir) = &late_dir {
        add_late(dir, &mut config, &mut packed)?;
    }
    let leftover: Vec<&String> = tensors.keys().collect();
    if !leftover.is_empty() {
        return Err(format!("unexported tensors: {leftover:?}"));
    }
    let sizes: BTreeMap<String, Value> = packed
        .iter()
        .map(|(name, tensor)| {
            (
                name.clone(),
                json!({
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "bytes": tensor.data.len() + tensor.scales.len() * 4,
                }),
            )
        })
        .collect();
    let config_bytes = config.to_string().into_bytes();
    let pack = build(&config_bytes, packed);
    std::fs::write(&out, &pack).map_err(|error| format!("{}: {error}", out.display()))?;
    let manifest = json!({
        "source": model_dir.display().to_string(),
        "pack": out.file_name().map(|name| name.to_string_lossy().to_string()),
        "pack_bytes": pack.len(),
        "pack_sha256": format!("{:x}", Sha256::digest(&pack)),
        "table": format!("{table_precision:?}"),
        "layers": format!("{layer_precision:?}"),
        "config": config,
        "tensors": sizes,
    });
    let manifest_path = out.with_extension("manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "{} bytes ({:.1} MB) -> {}; manifest {}",
        pack.len(),
        pack.len() as f64 / 1e6,
        out.display(),
        manifest_path.display()
    );
    if let Some(image_out) = image_out {
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = std::fs::read(&tokenizer_path)
            .map_err(|error| format!("{}: {error}", tokenizer_path.display()))?;
        let image = glev_infer::assets::image(&tokenizer, &pack).ok_or("image too large")?;
        std::fs::write(&image_out, &image)
            .map_err(|error| format!("{}: {error}", image_out.display()))?;
        println!(
            "image {} bytes, sha256 {:x} -> {}",
            image.len(),
            Sha256::digest(&image),
            image_out.display()
        );
    }
    Ok(())
}

fn read_f32(path: &Path, len: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    if bytes.len() != len * 4 {
        return Err(format!("{}: expected {len} f32 values", path.display()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

/// Makes the pack a ranking one: moves the classifier's tensors into it, and adds to the config
/// what the head needs.
fn add_head(
    hf: &Value,
    tensors: &mut Tensors,
    config: &mut Value,
    packed: &mut Vec<(String, Tensor)>,
) -> Result<(), String> {
    if hf["classifier_bias"].as_bool() == Some(true) {
        return Err("classifier_bias = true is not supported".into());
    }
    config["kind"] = json!("ranking");
    config["pooling"] = json!(hf["classifier_pooling"].as_str().unwrap_or("cls"));
    config["head_activation"] = json!(hf["classifier_activation"].as_str().unwrap_or("gelu"));
    for name in [
        "head.dense.weight",
        "head.norm.weight",
        "classifier.weight",
        "classifier.bias",
    ] {
        let (shape, values) = tensors
            .remove(name)
            .ok_or_else(|| format!("model has no {name}"))?;
        packed.push((name.to_string(), f32_tensor(shape, &values)));
    }
    Ok(())
}

/// Adds the late-interaction tensors and the config's `late_interaction` entry.
fn add_late(
    dir: &Path,
    config: &mut Value,
    packed: &mut Vec<(String, Tensor)>,
) -> Result<(), String> {
    let quant: Value = serde_json::from_slice(
        &std::fs::read(dir.join("quant.json")).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    let get = |key: &str| {
        quant[key]
            .as_u64()
            .map(|v| v as usize)
            .ok_or(format!("quant.json: no {key}"))
    };
    let (dims, centroids, hidden) = (get("dims")?, get("centroids")?, get("hidden")?);
    if config["hidden"].as_u64() != Some(hidden as u64) {
        return Err("quant.json: hidden does not match the model".into());
    }
    let floats = |key: &str| -> Result<Vec<f32>, String> {
        quant[key]
            .as_array()
            .ok_or(format!("quant.json: no {key}"))?
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|x| x as f32)
                    .ok_or(format!("quant.json: {key}"))
            })
            .collect()
    };
    let (cutoffs, weights) = (floats("cutoffs")?, floats("weights")?);
    packed.push((
        "late.head".into(),
        f32_tensor(
            vec![hidden, dims],
            &read_f32(&dir.join("head.f32"), hidden * dims)?,
        ),
    ));
    packed.push((
        "late.centroids".into(),
        f32_tensor(
            vec![centroids, dims],
            &read_f32(&dir.join("centroids.f32"), centroids * dims)?,
        ),
    ));
    packed.push((
        "late.cutoffs".into(),
        f32_tensor(vec![cutoffs.len()], &cutoffs),
    ));
    packed.push((
        "late.weights".into(),
        f32_tensor(vec![weights.len()], &weights),
    ));
    config["late_interaction"] = json!({
        "dims": dims,
        "centroids": centroids,
        "bits": get("bits")?,
        "cap": get("cap")?,
    });
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
