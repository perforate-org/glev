//! Reader for the canister INT8 weight pack emitted by `export_pack.py`.

use std::collections::HashMap;

pub const MAGIC: &[u8; 8] = b"LAYAPK01";
const VERSION: u32 = 1;

#[derive(Debug)]
pub struct Tensor {
    pub dtype: u8,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Tensor {
    pub fn i8(&self) -> Option<(&[i8], &[f32])> {
        if self.dtype != 1 {
            return None;
        }
        // SAFETY: dtype 1 tensors are written as raw i8 bytes by the exporter.
        let data =
            unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const i8, self.data.len()) };
        Some((data, &self.scales))
    }

    /// F32 payload decoded from little-endian bytes (a copy: the byte buffer has no f32
    /// alignment guarantee, so it cannot be reinterpreted in place).
    pub fn f32(&self) -> Option<Vec<f32>> {
        if self.dtype != 0 {
            return None;
        }
        Some(decode_f32(&self.data))
    }

    /// INT4 payload: two signed nibbles per byte, per-row F32 scales.
    pub fn int4(&self) -> Option<(&[u8], &[f32])> {
        if self.dtype == 3 {
            Some((self.data.as_slice(), self.scales.as_slice()))
        } else {
            None
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}

fn decode_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[derive(Debug)]
pub struct Pack {
    pub tensors: HashMap<String, Tensor>,
}

fn read_u16(bytes: &[u8], at: &mut usize) -> Result<u16, String> {
    let value = u16::from_le_bytes(bytes[*at..*at + 2].try_into().map_err(|_| "short u16")?);
    *at += 2;
    Ok(value)
}
fn read_u32(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    let value = u32::from_le_bytes(bytes[*at..*at + 4].try_into().map_err(|_| "short u32")?);
    *at += 4;
    Ok(value)
}
fn read_u64(bytes: &[u8], at: &mut usize) -> Result<u64, String> {
    let value = u64::from_le_bytes(bytes[*at..*at + 8].try_into().map_err(|_| "short u64")?);
    *at += 8;
    Ok(value)
}

impl Pack {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[..8] != MAGIC {
            return Err("bad pack magic".into());
        }
        let mut at = 8;
        let version = read_u32(bytes, &mut at)?;
        if version != VERSION {
            return Err(format!("unsupported pack version {version}"));
        }
        let count = read_u32(bytes, &mut at)? as usize;
        struct Entry {
            name: String,
            dtype: u8,
            shape: Vec<usize>,
            data_offset: usize,
            data_len: usize,
            scale_offset: usize,
            scale_len: usize,
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = read_u16(bytes, &mut at)? as usize;
            let name =
                String::from_utf8(bytes[at..at + name_len].to_vec()).map_err(|_| "bad name")?;
            at += name_len;
            let dtype = bytes[at];
            at += 1;
            let ndim = bytes[at] as usize;
            at += 1;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(bytes, &mut at)? as usize);
            }
            let data_offset = read_u64(bytes, &mut at)? as usize;
            let data_len = read_u64(bytes, &mut at)? as usize;
            let scale_offset = read_u64(bytes, &mut at)? as usize;
            let scale_len = read_u64(bytes, &mut at)? as usize;
            at += 32; // sha256, verified by the installer/manifest
            entries.push(Entry {
                name,
                dtype,
                shape,
                data_offset,
                data_len,
                scale_offset,
                scale_len,
            });
        }
        let payload_start = at;
        let mut tensors = HashMap::with_capacity(entries.len());
        for entry in entries {
            let data_start = payload_start + entry.data_offset;
            let data_end = data_start + entry.data_len;
            let scale_start = payload_start + entry.scale_offset;
            let scale_end = scale_start + entry.scale_len;
            if data_end > bytes.len() || scale_end > bytes.len() {
                return Err(format!("tensor {} out of bounds", entry.name));
            }
            let scales = if entry.scale_len == 0 {
                Vec::new()
            } else {
                decode_f32(&bytes[scale_start..scale_end])
            };
            tensors.insert(
                entry.name,
                Tensor {
                    dtype: entry.dtype,
                    shape: entry.shape,
                    data: bytes[data_start..data_end].to_vec(),
                    scales,
                },
            );
        }
        Ok(Self { tensors })
    }

    pub fn config_bytes(&self) -> Result<&[u8], String> {
        self.tensors
            .get("__config__")
            .map(|tensor| tensor.bytes())
            .ok_or_else(|| "pack has no __config__".to_string())
    }
}
