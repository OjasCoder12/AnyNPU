//! Pluggable tokenizer interface for the LLM runtime.
//!
//! The Rust core ships a lossless byte tokenizer and a simple JSON vocabulary
//! loader for tests/offline use. Pretrained Hugging Face BPE tokenizers are
//! integrated through the Python adapter (`anynpu.llm`) which passes token ids
//! to the Rust engine; BPE merging inside pure Rust is intentionally marked
//! pending rather than approximated silently.

use anynpu_core::{Error, Json, Result};
use std::collections::BTreeMap;
use std::path::Path;

pub trait Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>>;
    fn decode(&self, ids: &[u32]) -> Result<String>;
    fn vocab_size(&self) -> usize;
    fn name(&self) -> &str;
}

/// Lossless UTF-8 byte tokenizer: token id = byte value (0..=255).
#[derive(Debug, Clone, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub fn new() -> Self {
        Self
    }
}

impl Tokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text.as_bytes().iter().map(|byte| *byte as u32).collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::with_capacity(ids.len());
        for id in ids {
            if *id > 255 {
                return Err(Error::InvalidArgument(format!(
                    "byte tokenizer cannot decode token id {id} (outside 0..=255)"
                )));
            }
            bytes.push(*id as u8);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn vocab_size(&self) -> usize {
        256
    }

    fn name(&self) -> &str {
        "byte"
    }
}

/// Whitespace-separated word tokenizer backed by an explicit vocabulary.
#[derive(Debug, Clone)]
pub struct WordTokenizer {
    vocab: Vec<String>,
    index: BTreeMap<String, u32>,
    unk_id: u32,
}

impl WordTokenizer {
    pub fn from_vocab(vocab: Vec<String>, unk_id: Option<u32>) -> Result<Self> {
        if vocab.is_empty() {
            return Err(Error::InvalidArgument(
                "word tokenizer vocabulary must not be empty".into(),
            ));
        }
        let mut index = BTreeMap::new();
        for (id, token) in vocab.iter().enumerate() {
            index.entry(token.clone()).or_insert(id as u32);
        }
        let unk_id = unk_id.unwrap_or(0);
        if unk_id as usize >= vocab.len() {
            return Err(Error::InvalidArgument(
                "unk_id is outside the vocabulary".into(),
            ));
        }
        Ok(Self {
            vocab,
            index,
            unk_id,
        })
    }
}

impl Tokenizer for WordTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(text
            .split_whitespace()
            .map(|word| self.index.get(word).copied().unwrap_or(self.unk_id))
            .collect())
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut words = Vec::with_capacity(ids.len());
        for id in ids {
            let token = self.vocab.get(*id as usize).ok_or_else(|| {
                Error::InvalidArgument(format!("word tokenizer id {id} is out of range"))
            })?;
            words.push(token.as_str());
        }
        Ok(words.join(" "))
    }

    fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    fn name(&self) -> &str {
        "word"
    }
}

/// Load a tokenizer description from JSON:
/// `{"type":"byte"}` or `{"type":"word","vocab":["a","b"],"unk_id":0}`.
pub fn tokenizer_from_json(value: &Json) -> Result<Box<dyn Tokenizer>> {
    let kind = value
        .get("type")
        .and_then(Json::as_str)
        .ok_or_else(|| Error::Parse("tokenizer JSON requires a string \"type\" field".into()))?;
    match kind {
        "byte" => Ok(Box::new(ByteTokenizer::new())),
        "word" => {
            let vocab_values = value
                .get("vocab")
                .and_then(Json::as_array)
                .ok_or_else(|| Error::Parse("word tokenizer requires a \"vocab\" array".into()))?;
            let mut vocab = Vec::with_capacity(vocab_values.len());
            for item in vocab_values {
                vocab.push(
                    item.as_str()
                        .ok_or_else(|| Error::Parse("vocab entries must be strings".into()))?
                        .to_string(),
                );
            }
            let unk_id = value.get("unk_id").and_then(Json::as_u64).map(|v| v as u32);
            Ok(Box::new(WordTokenizer::from_vocab(vocab, unk_id)?))
        }
        other => Err(Error::Unsupported(format!(
            "tokenizer type {other:?} is not implemented in the Rust core; use the Python \
             adapter for Hugging Face BPE tokenizers"
        ))),
    }
}

pub fn load_tokenizer_file(path: &Path) -> Result<Box<dyn Tokenizer>> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        Error::Io(format!(
            "could not read tokenizer {}: {error}",
            path.display()
        ))
    })?;
    let value = Json::parse(&text)?;
    tokenizer_from_json(&value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokenizer_roundtrips_unicode() {
        let tokenizer = ByteTokenizer::new();
        let text = "héllo 世界";
        let ids = tokenizer.encode(text).unwrap();
        assert_eq!(ids.len(), text.len());
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
        assert!(tokenizer.decode(&[256]).is_err());
        assert_eq!(tokenizer.vocab_size(), 256);
    }

    #[test]
    fn word_tokenizer_json_loading() {
        let json = Json::parse(r#"{"type":"word","vocab":["<unk>","hello","world"],"unk_id":0}"#).unwrap();
        let tokenizer = tokenizer_from_json(&json).unwrap();
        assert_eq!(tokenizer.encode("hello unknown world").unwrap(), vec![1, 0, 2]);
        assert_eq!(tokenizer.decode(&[1, 2]).unwrap(), "hello world");
        assert!(tokenizer.decode(&[9]).is_err());
        let bad = Json::parse(r#"{"type":"bpe"}"#).unwrap();
        assert!(tokenizer_from_json(&bad).is_err());
    }
}
