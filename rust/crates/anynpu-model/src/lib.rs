//! Model artifacts: SafeTensors reader (F32/F16/BF16 conversion), pure-Rust
//! SHA-256 artifact integrity manifests, and model file validation.
//!
//! Tensors are read on demand from the file rather than loading the entire
//! artifact into memory, keeping peak RAM lower for large checkpoints.

use anynpu_core::{Error, Json, Result};
use anynpu_tensor::Tensor;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4) for artifact integrity
// ---------------------------------------------------------------------------

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buffer_len > 0 {
            let needed = 64 - self.buffer_len;
            let take = needed.min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len * 8;
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            for byte in self.buffer[self.buffer_len..].iter_mut() {
                *byte = 0;
            }
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0u8; 64];
            self.buffer_len = 0;
        } else {
            for byte in self.buffer[self.buffer_len..56].iter_mut() {
                *byte = 0;
            }
        }
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (index, word) in self.state.iter().enumerate() {
            out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = self.state[0];
        let mut b = self.state[1];
        let mut c = self.state[2];
        let mut d = self.state[3];
        let mut e = self.state[4];
        let mut f = self.state[5];
        let mut g = self.state[6];
        let mut h = self.state[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex(&hasher.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

// ---------------------------------------------------------------------------
// SafeTensors reader
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

enum Backing {
    File { path: PathBuf, data_offset: u64 },
    Bytes(Vec<u8>),
}

pub struct SafeTensors {
    backing: Backing,
    tensors: BTreeMap<String, TensorInfo>,
    data_len: usize,
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path)?;
        let mut header_len_bytes = [0u8; 8];
        file.read_exact(&mut header_len_bytes)?;
        let header_len = u64::from_le_bytes(header_len_bytes) as usize;
        if header_len == 0 || header_len > 256 * 1024 * 1024 {
            return Err(Error::Model(format!(
                "invalid safetensors header length {header_len} in {}",
                path.display()
            )));
        }
        let metadata = std::fs::metadata(path)?;
        let data_offset = 8u64
            .checked_add(header_len as u64)
            .ok_or_else(|| Error::Model("safetensors header overflow".into()))?;
        if metadata.len() < data_offset {
            return Err(Error::Model(format!(
                "safetensors file {} is truncated (header {} exceeds file size {})",
                path.display(),
                header_len,
                metadata.len()
            )));
        }
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)?;
        let header_text = std::str::from_utf8(&header_bytes)
            .map_err(|_| Error::Model("safetensors header is not valid UTF-8".into()))?;
        let data_len = (metadata.len() - data_offset) as usize;
        let tensors = parse_header(header_text, data_len)?;
        Ok(Self {
            backing: Backing::File {
                path: path.to_path_buf(),
                data_offset,
            },
            tensors,
            data_len,
        })
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(Error::Model("safetensors buffer too short".into()));
        }
        let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Model("safetensors header overflow".into()))?;
        if header_len == 0 || data_offset > bytes.len() {
            return Err(Error::Model("invalid safetensors header length".into()));
        }
        let header_text = std::str::from_utf8(&bytes[8..data_offset])
            .map_err(|_| Error::Model("safetensors header is not valid UTF-8".into()))?;
        let data_len = bytes.len() - data_offset;
        let tensors = parse_header(header_text, data_len)?;
        Ok(Self {
            backing: Backing::Bytes(bytes[data_offset..].to_vec()),
            tensors,
            data_len,
        })
    }

    pub fn data_len(&self) -> usize {
        self.data_len
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::NotFound(format!("tensor {name:?} not found in safetensors")))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_raw(&self, info: &TensorInfo) -> Result<Vec<u8>> {
        let length = info.end - info.start;
        match &self.backing {
            Backing::Bytes(data) => Ok(data[info.start..info.end].to_vec()),
            Backing::File { path, data_offset } => {
                let mut file = File::open(path)?;
                file.seek(SeekFrom::Start(*data_offset + info.start as u64))?;
                let mut buffer = vec![0u8; length];
                file.read_exact(&mut buffer).map_err(|error| {
                    Error::Model(format!(
                        "could not read tensor {:?} from {}: {error}",
                        info.name,
                        path.display()
                    ))
                })?;
                Ok(buffer)
            }
        }
    }

    /// Load a tensor converted to f32. Supports F32, F16 and BF16 storage.
    pub fn tensor_f32(&self, name: &str) -> Result<Tensor> {
        let info = self.info(name)?;
        let raw = self.read_raw(info)?;
        let data: Vec<f32> = match info.dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|chunk| f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|chunk| bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])))
                .collect(),
            other => {
                return Err(Error::Unsupported(format!(
                    "tensor {name:?} uses dtype {other}; supported: F32, F16, BF16"
                )))
            }
        };
        Tensor::new(info.shape.clone(), data)
    }

    pub fn file_sha256(&self) -> Result<Option<String>> {
        match &self.backing {
            Backing::File { path, .. } => Ok(Some(sha256_file(path)?)),
            Backing::Bytes(_) => Ok(None),
        }
    }
}

fn parse_header(text: &str, data_len: usize) -> Result<BTreeMap<String, TensorInfo>> {
    let value = Json::parse(text)?;
    let object = value
        .as_object()
        .ok_or_else(|| Error::Model("safetensors header must be a JSON object".into()))?;
    let mut tensors = BTreeMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let entry_obj = entry
            .as_object()
            .ok_or_else(|| Error::Model(format!("tensor {name:?} metadata is not an object")))?;
        let dtype = entry_obj
            .get("dtype")
            .and_then(Json::as_str)
            .ok_or_else(|| Error::Model(format!("tensor {name:?} has no dtype")))?
            .to_string();
        let shape_values = entry_obj
            .get("shape")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Model(format!("tensor {name:?} has no shape")))?;
        let mut shape = Vec::with_capacity(shape_values.len());
        for dim in shape_values {
            let value = dim
                .as_u64()
                .ok_or_else(|| Error::Model(format!("tensor {name:?} has invalid shape")))?;
            shape.push(value as usize);
        }
        let offsets = entry_obj
            .get("data_offsets")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Model(format!("tensor {name:?} has no data_offsets")))?;
        if offsets.len() != 2 {
            return Err(Error::Model(format!(
                "tensor {name:?} data_offsets must have 2 elements"
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| Error::Model(format!("tensor {name:?} invalid start offset")))?
            as usize;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| Error::Model(format!("tensor {name:?} invalid end offset")))?
            as usize;
        if start > end || end > data_len {
            return Err(Error::Model(format!(
                "tensor {name:?} offsets [{start}, {end}) exceed data length {data_len}"
            )));
        }
        let expected_elements: usize = shape.iter().product();
        let expected_bytes = match dtype.as_str() {
            "F32" => expected_elements * 4,
            "F16" | "BF16" => expected_elements * 2,
            _ => end - start,
        };
        if end - start != expected_bytes {
            return Err(Error::Model(format!(
                "tensor {name:?} byte length {} does not match {dtype} shape {:?} ({expected_bytes} bytes)",
                end - start,
                shape
            )));
        }
        tensors.insert(
            name.clone(),
            TensorInfo {
                name: name.clone(),
                dtype,
                shape,
                start,
                end,
            },
        );
    }
    Ok(tensors)
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let fraction = (bits & 0x03FF) as u32;
    if exponent == 0 {
        if fraction == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut fraction = fraction;
        let mut exponent = -14i32;
        while fraction & 0x0400 == 0 {
            fraction <<= 1;
            exponent -= 1;
        }
        fraction &= 0x03FF;
        let bits = (sign << 31) | (((exponent + 127) as u32) << 23) | (fraction << 13);
        f32::from_bits(bits)
    } else if exponent == 0x1F {
        let bits = (sign << 31) | 0x7F80_0000 | (fraction << 13);
        f32::from_bits(bits)
    } else {
        let bits = (sign << 31) | ((exponent + 112) << 23) | (fraction << 13);
        f32::from_bits(bits)
    }
}

pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ---------------------------------------------------------------------------
// Artifact integrity manifest
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactManifest {
    pub format_version: u32,
    pub model_name: String,
    pub files: BTreeMap<String, String>,
}

impl ArtifactManifest {
    pub fn new(model_name: impl Into<String>) -> Self {
        Self {
            format_version: 1,
            model_name: model_name.into(),
            files: BTreeMap::new(),
        }
    }

    pub fn add_file(&mut self, relative_path: &str, bytes: &[u8]) {
        self.files
            .insert(relative_path.to_string(), sha256_bytes(bytes));
    }

    pub fn add_file_on_disk(&mut self, root: &Path, relative_path: &str) -> Result<()> {
        let full = root.join(relative_path);
        let hash = sha256_file(&full)?;
        self.files.insert(relative_path.to_string(), hash);
        Ok(())
    }

    pub fn verify_bytes(&self, relative_path: &str, bytes: &[u8]) -> bool {
        self.files
            .get(relative_path)
            .map(|expected| expected == &sha256_bytes(bytes))
            .unwrap_or(false)
    }

    pub fn verify_file(&self, root: &Path, relative_path: &str) -> Result<bool> {
        let Some(expected) = self.files.get(relative_path) else {
            return Ok(false);
        };
        let actual = sha256_file(&root.join(relative_path))?;
        Ok(&actual == expected)
    }

    pub fn verify_all(&self, root: &Path) -> Result<Vec<String>> {
        let mut failures = Vec::new();
        for relative in self.files.keys() {
            if !self.verify_file(root, relative)? {
                failures.push(relative.clone());
            }
        }
        Ok(failures)
    }

    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("format".into(), "anynpu-artifact-manifest-v1".into());
        map.insert("format_version".into(), self.format_version.into());
        map.insert("model_name".into(), self.model_name.clone().into());
        let files = self
            .files
            .iter()
            .map(|(name, hash)| (name.clone(), Json::String(hash.clone())))
            .collect::<BTreeMap<_, _>>();
        map.insert("files".into(), Json::Object(files));
        Json::Object(map)
    }

    pub fn from_json(value: &Json) -> Result<Self> {
        let format = value.get("format").and_then(Json::as_str).unwrap_or("");
        if format != "anynpu-artifact-manifest-v1" {
            return Err(Error::Parse(format!(
                "unexpected artifact manifest format {format:?}"
            )));
        }
        let format_version = value
            .get("format_version")
            .and_then(Json::as_u64)
            .unwrap_or(1) as u32;
        if format_version != 1 {
            return Err(Error::Unsupported(format!(
                "artifact manifest version {format_version} is not supported"
            )));
        }
        let model_name = value
            .get("model_name")
            .and_then(Json::as_str)
            .unwrap_or("model")
            .to_string();
        let files_obj = value
            .get("files")
            .and_then(Json::as_object)
            .ok_or_else(|| Error::Parse("manifest missing files object".into()))?;
        let mut files = BTreeMap::new();
        for (name, hash) in files_obj {
            let hash = hash
                .as_str()
                .ok_or_else(|| Error::Parse(format!("manifest hash for {name:?} is not a string")))?;
            files.insert(name.clone(), hash.to_string());
        }
        Ok(Self {
            format_version,
            model_name,
            files,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anynpu_core::Json;

    fn build_safetensors(tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut real_header = BTreeMap::new();
        let mut data = Vec::new();
        let mut offset = 0usize;
        for (name, dtype, shape, raw) in tensors {
            let mut map = BTreeMap::new();
            map.insert("dtype".into(), Json::String((*dtype).to_string()));
            map.insert(
                "shape".into(),
                Json::Array(shape.iter().map(|d| Json::from(*d)).collect()),
            );
            map.insert(
                "data_offsets".into(),
                Json::Array(vec![Json::from(offset), Json::from(offset + raw.len())]),
            );
            real_header.insert((*name).to_string(), Json::Object(map));
            offset += raw.len();
            data.extend_from_slice(raw);
        }
        let header_text = Json::Object(real_header).to_string_compact();
        let mut out = Vec::new();
        out.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
        out.extend_from_slice(header_text.as_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn sha256_matches_fips_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = vec![b'a'; 1000];
        assert_eq!(
            sha256_bytes(&long),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
    }

    #[test]
    fn f16_and_bf16_conversion() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3555) - 0.33325195).abs() < 1e-5);
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(bf16_to_f32(0xBF80), -1.0);
    }

    #[test]
    fn safetensors_reads_f32_f16_bf16_and_rejects_bad_offsets() {
        let f32_raw: Vec<u8> = [1.0f32, -2.5, 3.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f16_raw: Vec<u8> = [0x3C00u16, 0xBC00]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bf16_raw: Vec<u8> = [0x3F80u16, 0x4000]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = build_safetensors(&[
            ("a", "F32", vec![3], f32_raw),
            ("b", "F16", vec![2], f16_raw),
            ("c", "BF16", vec![2], bf16_raw),
        ]);
        let st = SafeTensors::from_bytes(&bytes).unwrap();
        assert_eq!(st.names(), vec!["a", "b", "c"]);
        assert_eq!(st.tensor_f32("a").unwrap().data(), &[1.0, -2.5, 3.25]);
        assert_eq!(st.tensor_f32("b").unwrap().data(), &[1.0, -1.0]);
        assert_eq!(st.tensor_f32("c").unwrap().data(), &[1.0, 2.0]);
        assert!(st.tensor_f32("missing").is_err());

        let header = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,99]}}"#;
        let mut bad = Vec::new();
        bad.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bad.extend_from_slice(header.as_bytes());
        bad.extend_from_slice(&[0u8; 8]);
        assert!(SafeTensors::from_bytes(&bad).is_err());
    }

    #[test]
    fn safetensors_file_backing_reads_on_demand() {
        let raw: Vec<u8> = [4.0f32, 5.0, 6.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = build_safetensors(&[("w", "F32", vec![3], raw)]);
        let dir = std::env::temp_dir().join(format!(
            "anynpu-model-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        std::fs::write(&path, &bytes).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!(st.tensor_f32("w").unwrap().data(), &[4.0, 5.0, 6.0]);
        assert_eq!(
            st.file_sha256().unwrap().unwrap(),
            sha256_bytes(&bytes)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn artifact_manifest_detects_tampering() {
        let dir = std::env::temp_dir().join(format!(
            "anynpu-manifest-test-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("weights.bin"), b"original").unwrap();
        let mut manifest = ArtifactManifest::new("demo");
        manifest.add_file_on_disk(&dir, "weights.bin").unwrap();
        assert!(manifest.verify_all(&dir).unwrap().is_empty());
        let roundtrip = ArtifactManifest::from_json(&Json::parse(&manifest.to_json().to_string_compact()).unwrap()).unwrap();
        assert_eq!(roundtrip, manifest);

        std::fs::write(dir.join("weights.bin"), b"tampered").unwrap();
        assert_eq!(manifest.verify_all(&dir).unwrap(), vec!["weights.bin".to_string()]);
        assert!(manifest.verify_bytes("weights.bin", b"original"));
        assert!(!manifest.verify_bytes("weights.bin", b"tampered"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
