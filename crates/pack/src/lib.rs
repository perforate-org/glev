//! Versioned weight-pack layout for on-chain inference.
//!
//! v1: magic `LAYAPK01`, version, tensor table (name, dtype, shape, 8-byte aligned payload
//! offsets, per-row F32 scales for INT8), and the sha256 of each tensor's payload. The manifest
//! records the whole-file sha256 and the model config.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

pub const MAGIC: &[u8; 8] = b"LAYAPK01";
pub const VERSION: u32 = 1;

pub const DTYPE_F32: u8 = 0;
pub const DTYPE_INT8: u8 = 1;
pub const DTYPE_BYTES: u8 = 2;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: u8,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Tensor {
    pub fn f32(&self) -> Option<&[f32]> {
        (self.dtype == DTYPE_F32).then(|| {
            // SAFETY: F32 payloads are written as native-endian f32 bytes by the builder.
            unsafe {
                std::slice::from_raw_parts(self.data.as_ptr() as *const f32, self.data.len() / 4)
            }
        })
    }

    pub fn i8(&self) -> Option<(&[i8], &[f32])> {
        (self.dtype == DTYPE_INT8).then(|| {
            // SAFETY: INT8 payloads are raw i8 bytes.
            let data = unsafe {
                std::slice::from_raw_parts(self.data.as_ptr() as *const i8, self.data.len())
            };
            (data, self.scales.as_slice())
        })
    }
}

#[derive(Debug, Default)]
pub struct Pack {
    pub tensors: HashMap<String, Tensor>,
}

struct Entry {
    name: String,
    tensor: Tensor,
}

fn sha256(payload: &[u8], scales: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(payload);
    hasher.update(scales);
    hasher.finalize().into()
}

/// Builds a pack. `config` is stored under `__config__` as raw bytes.
pub fn build(config: &[u8], tensors: Vec<(String, Tensor)>) -> Vec<u8> {
    let mut entries = vec![Entry {
        name: "__config__".into(),
        tensor: Tensor {
            dtype: DTYPE_BYTES,
            shape: vec![config.len()],
            data: config.to_vec(),
            scales: Vec::new(),
        },
    }];
    entries.extend(
        tensors
            .into_iter()
            .map(|(name, tensor)| Entry { name, tensor }),
    );

    let mut header = Vec::new();
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    let mut payload = Vec::new();
    let mut table = Vec::new();
    for entry in &entries {
        let tensor = &entry.tensor;
        while payload.len() % 8 != 0 {
            payload.push(0);
        }
        let data_offset = payload.len();
        payload.extend_from_slice(&tensor.data);
        while payload.len() % 8 != 0 {
            payload.push(0);
        }
        let scale_offset = payload.len();
        let scales = tensor
            .scales
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect::<Vec<u8>>();
        payload.extend_from_slice(&scales);
        let name = entry.name.as_bytes();
        table.extend_from_slice(&(name.len() as u16).to_le_bytes());
        table.extend_from_slice(name);
        table.push(tensor.dtype);
        table.push(tensor.shape.len() as u8);
        for dim in &tensor.shape {
            table.extend_from_slice(&(*dim as u32).to_le_bytes());
        }
        table.extend_from_slice(&(data_offset as u64).to_le_bytes());
        table.extend_from_slice(&(tensor.data.len() as u64).to_le_bytes());
        table.extend_from_slice(&(scale_offset as u64).to_le_bytes());
        table.extend_from_slice(&(scales.len() as u64).to_le_bytes());
        table.extend_from_slice(&sha256(&tensor.data, &scales));
    }
    header.extend_from_slice(&table);
    header.extend_from_slice(&payload);
    header
}

fn read<const N: usize>(bytes: &[u8], at: &mut usize) -> Result<[u8; N], String> {
    let slice: [u8; N] = bytes
        .get(*at..*at + N)
        .ok_or("truncated pack")?
        .try_into()
        .map_err(|_| "truncated pack")?;
    *at += N;
    Ok(slice)
}

pub fn parse(bytes: &[u8]) -> Result<Pack, String> {
    if bytes.len() < 16 || &bytes[..8] != MAGIC {
        return Err("bad pack magic".into());
    }
    let mut at = 8;
    let version = u32::from_le_bytes(read(bytes, &mut at)?);
    if version != VERSION {
        return Err(format!("unsupported pack version {version}"));
    }
    let count = u32::from_le_bytes(read(bytes, &mut at)?) as usize;
    struct RawEntry {
        name: String,
        dtype: u8,
        shape: Vec<usize>,
        data_offset: usize,
        data_len: usize,
        scale_offset: usize,
        scale_len: usize,
        digest: [u8; 32],
    }
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let name_len = u16::from_le_bytes(read(bytes, &mut at)?) as usize;
        let name = String::from_utf8(bytes[at..at + name_len].to_vec()).map_err(|_| "bad name")?;
        at += name_len;
        let dtype = bytes[at];
        let ndim = bytes[at + 1] as usize;
        at += 2;
        let mut shape = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            shape.push(u32::from_le_bytes(read(bytes, &mut at)?) as usize);
        }
        let data_offset = u64::from_le_bytes(read(bytes, &mut at)?) as usize;
        let data_len = u64::from_le_bytes(read(bytes, &mut at)?) as usize;
        let scale_offset = u64::from_le_bytes(read(bytes, &mut at)?) as usize;
        let scale_len = u64::from_le_bytes(read(bytes, &mut at)?) as usize;
        let digest = read::<32>(bytes, &mut at)?;
        entries.push(RawEntry {
            name,
            dtype,
            shape,
            data_offset,
            data_len,
            scale_offset,
            scale_len,
            digest,
        });
    }
    let payload_start = at;
    let mut tensors = HashMap::new();
    for entry in entries {
        let data_start = payload_start + entry.data_offset;
        let data = bytes
            .get(data_start..data_start + entry.data_len)
            .ok_or("tensor data out of bounds")?
            .to_vec();
        let scale_start = payload_start + entry.scale_offset;
        let scale_bytes = bytes
            .get(scale_start..scale_start + entry.scale_len)
            .ok_or("tensor scales out of bounds")?;
        let scales = scale_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        if sha256(&data, scale_bytes) != entry.digest {
            return Err(format!("checksum mismatch for {}", entry.name));
        }
        tensors.insert(
            entry.name,
            Tensor {
                dtype: entry.dtype,
                shape: entry.shape,
                data,
                scales,
            },
        );
    }
    Ok(Pack { tensors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_f32_and_int8_with_checksums() {
        let config = br#"{"hidden":4}"#.to_vec();
        let int8 = Tensor {
            dtype: DTYPE_INT8,
            shape: vec![2, 3],
            data: vec![1, -2, 3, 4, -5, 6]
                .into_iter()
                .map(|v| v as i8 as u8)
                .collect(),
            scales: vec![0.5, 0.25],
        };
        let f32 = Tensor {
            dtype: DTYPE_F32,
            shape: vec![2],
            data: 1.5f32
                .to_le_bytes()
                .into_iter()
                .chain(2.5f32.to_le_bytes())
                .collect(),
            scales: vec![],
        };
        let bytes = build(&config, vec![("w".into(), int8), ("n".into(), f32)]);
        let pack = parse(&bytes).expect("parse");
        let (data, scales) = pack.tensors["w"].i8().expect("int8");
        assert_eq!(data, &[1, -2, 3, 4, -5, 6]);
        assert_eq!(scales, &[0.5, 0.25]);
        assert_eq!(pack.tensors["n"].f32(), Some(&[1.5, 2.5][..]));
        let mut corrupted = bytes.clone();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 1;
        assert!(
            parse(&corrupted).is_err(),
            "corruption must fail the checksum"
        );
    }
}

/// Packs row-major INT8 weights into the 4-row interleaved layout the kernels consume:
/// `packed[((row/4)*chunks + col/16)*64 + (row%4)*16 + col%16]`.
pub fn pack_rows_4(values: &[i8], rows: usize, cols: usize) -> Vec<i8> {
    assert_eq!(values.len(), rows * cols, "weight size mismatch");
    assert_eq!(rows % 4, 0, "rows must be a multiple of 4");
    let chunks = cols / 16;
    assert_eq!(cols % 16, 0, "cols must be a multiple of 16");
    let mut packed = vec![0i8; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let offset = ((row / 4 * chunks + col / 16) * 4 + row % 4) * 16 + col % 16;
            packed[offset] = values[row * cols + col];
        }
    }
    packed
}

/// Inverse of [`pack_rows_4`] (used by the correctness oracle).
pub fn unpack_rows_4(packed: &[i8], rows: usize, cols: usize) -> Vec<i8> {
    let chunks = cols / 16;
    let mut values = vec![0i8; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let offset = ((row / 4 * chunks + col / 16) * 4 + row % 4) * 16 + col % 16;
            values[row * cols + col] = packed[offset];
        }
    }
    values
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn row_packing_round_trips_and_matches_explicit_offsets() {
        let rows = 8;
        let cols = 32;
        let values: Vec<i8> = (0..rows * cols).map(|i| (i as i32 - 128) as i8).collect();
        let packed = pack_rows_4(&values, rows, cols);
        assert_eq!(unpack_rows_4(&packed, rows, cols), values);
        // row 5, col 17 -> block 1, chunk 1, lane 1, within 1
        let offset = ((5 / 4 * (cols / 16) + 17 / 16) * 4 + 5 % 4) * 16 + 17 % 16;
        assert_eq!(packed[offset], values[5 * cols + 17]);
    }
}
