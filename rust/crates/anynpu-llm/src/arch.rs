//! Transformer architecture detection and Llama-family configuration.
//!
//! Detection inspects `config.json` (`model_type` / `architectures`) and the
//! actual tensor naming layout in the weights. A model is only accepted for
//! execution when both agree with the implemented Llama-style graph
//! (RMSNorm, RoPE, grouped-query attention, SwiGLU); other families are
//! reported as detected-but-unsupported instead of being silently approximated.

use anynpu_core::{Error, Json, Result};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelArchitecture {
    /// Canonical family declared by config or inferred from tensor names.
    pub family: String,
    /// True when this runtime implements the architecture.
    pub supported: bool,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
}

impl LlamaConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim()
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
        {
            return Err(Error::InvalidArgument(
                "model dimensions and layer counts must be > 0".into(),
            ));
        }
        if self.hidden_size % self.num_attention_heads != 0 {
            return Err(Error::InvalidArgument(format!(
                "hidden_size {} is not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(Error::InvalidArgument(format!(
                "num_attention_heads {} must be divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.rms_norm_eps <= 0.0 || !self.rms_norm_eps.is_finite() {
            return Err(Error::InvalidArgument(
                "rms_norm_eps must be a positive finite number".into(),
            ));
        }
        if self.rope_theta <= 1.0 || !self.rope_theta.is_finite() {
            return Err(Error::InvalidArgument(
                "rope_theta must be > 1 and finite".into(),
            ));
        }
        Ok(())
    }

    pub fn from_json(value: &Json) -> Result<Self> {
        let number = |key: &str| -> Result<usize> {
            value
                .get(key)
                .and_then(Json::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| Error::Parse(format!("config.json missing positive integer {key:?}")))
        };
        let optional_number = |key: &str, default: usize| -> usize {
            value
                .get(key)
                .and_then(Json::as_u64)
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let float = |key: &str, default: f32| -> f32 {
            value
                .get(key)
                .and_then(Json::as_f64)
                .map(|v| v as f32)
                .unwrap_or(default)
        };
        let bool_field = |key: &str, default: bool| -> bool {
            value.get(key).and_then(Json::as_bool).unwrap_or(default)
        };
        let num_heads = number("num_attention_heads")?;
        let config = Self {
            vocab_size: number("vocab_size")?,
            hidden_size: number("hidden_size")?,
            intermediate_size: number("intermediate_size")?,
            num_hidden_layers: number("num_hidden_layers")?,
            num_attention_heads: num_heads,
            num_key_value_heads: optional_number("num_key_value_heads", num_heads),
            rms_norm_eps: float("rms_norm_eps", 1e-5),
            rope_theta: float("rope_theta", 10000.0),
            max_position_embeddings: optional_number("max_position_embeddings", 2048),
            tie_word_embeddings: bool_field("tie_word_embeddings", false),
        };
        config.validate()?;
        Ok(config)
    }

    pub fn to_json(&self) -> Json {
        let mut map = BTreeMap::new();
        map.insert("vocab_size".into(), self.vocab_size.into());
        map.insert("hidden_size".into(), self.hidden_size.into());
        map.insert("intermediate_size".into(), self.intermediate_size.into());
        map.insert("num_hidden_layers".into(), self.num_hidden_layers.into());
        map.insert(
            "num_attention_heads".into(),
            self.num_attention_heads.into(),
        );
        map.insert(
            "num_key_value_heads".into(),
            self.num_key_value_heads.into(),
        );
        map.insert("rms_norm_eps".into(), (self.rms_norm_eps as f64).into());
        map.insert("rope_theta".into(), (self.rope_theta as f64).into());
        map.insert(
            "max_position_embeddings".into(),
            self.max_position_embeddings.into(),
        );
        map.insert(
            "tie_word_embeddings".into(),
            self.tie_word_embeddings.into(),
        );
        Json::Object(map)
    }

    /// Infer a config from tensor shapes when config.json is not present.
    /// Attention head counts cannot be inferred reliably, so a single-head
    /// configuration is used only when the caller explicitly allows it.
    pub fn infer_from_tensors(st: &anynpu_model::SafeTensors, single_head: bool) -> Result<Self> {
        let embed = st.info("model.embed_tokens.weight")?;
        if embed.shape.len() != 2 {
            return Err(Error::Model("embed_tokens must be rank 2".into()));
        }
        let vocab_size = embed.shape[0];
        let hidden_size = embed.shape[1];
        let mut layers = 0usize;
        loop {
            let name = format!("model.layers.{layers}.self_attn.q_proj.weight");
            if st.contains(&name) {
                layers += 1;
            } else {
                break;
            }
        }
        if layers == 0 {
            return Err(Error::Model(
                "could not detect model.layers.*.self_attn.q_proj.weight tensors".into(),
            ));
        }
        let gate = st.info("model.layers.0.mlp.gate_proj.weight")?;
        let intermediate_size = gate.shape[0];
        let kv_info = st.info("model.layers.0.self_attn.k_proj.weight")?;
        let k_out = kv_info.shape[0];
        let (num_attention_heads, num_key_value_heads, head_dim) = if single_head {
            if hidden_size % k_out != 0 && k_out != hidden_size {
                // Still one head per KV projection dimension; must divide hidden.
            }
            (1usize, 1usize, hidden_size)
        } else {
            return Err(Error::Model(
                "config.json is required to determine attention head counts; \
                 provide config.json or call with explicit config"
                    .into(),
            ));
        };
        let _ = (head_dim, num_key_value_heads);
        let _ = k_out;
        let config = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers: layers,
            num_attention_heads,
            num_key_value_heads,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            max_position_embeddings: 2048,
            tie_word_embeddings: !st.contains("lm_head.weight"),
        };
        config.validate()?;
        Ok(config)
    }
}

fn declared_families(config: Option<&Json>) -> Vec<String> {
    let mut families = Vec::new();
    if let Some(config) = config {
        if let Some(model_type) = config.get("model_type").and_then(Json::as_str) {
            families.push(model_type.to_ascii_lowercase());
        }
        if let Some(architectures) = config.get("architectures").and_then(Json::as_array) {
            for architecture in architectures {
                if let Some(text) = architecture.as_str() {
                    families.push(text.to_ascii_lowercase());
                }
            }
        }
    }
    families
}

fn has_llama_tensor_layout(names: &[&str]) -> bool {
    let has_embed = names.contains(&"model.embed_tokens.weight");
    let has_norm = names.contains(&"model.norm.weight");
    let has_layer = names
        .iter()
        .any(|name| name.contains("model.layers.0.self_attn.q_proj.weight"));
    let has_mlp = names
        .iter()
        .any(|name| name.contains("model.layers.0.mlp.gate_proj.weight"));
    has_embed && has_norm && has_layer && has_mlp
}

fn has_gpt2_tensor_layout(names: &[&str]) -> bool {
    names.iter().any(|name| name.contains("transformer.h.0.attn.c_attn.weight"))
        || names.iter().any(|name| name.contains("transformer.wte.weight"))
}

/// Detect the transformer family from config and weight tensor names.
pub fn detect_architecture(
    config: Option<&Json>,
    tensor_names: &[&str],
) -> Result<ModelArchitecture> {
    let declared = declared_families(config);
    let llama_declared = declared.iter().any(|family| {
        family.contains("llama")
            || family.contains("mistral")
            || family.contains("qwen2")
            || family.contains("smollm")
            || family == "gguf"
    });
    let llama_layout = has_llama_tensor_layout(tensor_names);
    if llama_layout && (llama_declared || declared.is_empty()) {
        let family = configured_family(&declared).unwrap_or_else(|| "llama".to_string());
        return Ok(ModelArchitecture {
            family,
            supported: true,
            reason: "Llama-style layout (RMSNorm + RoPE + SwiGLU + GQA) matched".into(),
        });
    }
    if has_gpt2_tensor_layout(tensor_names) {
        return Ok(ModelArchitecture {
            family: "gpt2".into(),
            supported: false,
            reason: "GPT-2 style layout detected; this Rust reference engine implements the \
                     Llama-style graph (RMSNorm/RoPE/SwiGLU). Export to Llama-style or use the \
                     Python transformers adapter for GPT-2 family models."
                .into(),
        });
    }
    if llama_declared && !llama_layout {
        return Err(Error::Model(
            "config declares a Llama-family model but the expected tensor layout \
             (model.embed_tokens.weight, model.layers.N.self_attn.q_proj.weight, \
             model.layers.N.mlp.gate_proj.weight, model.norm.weight) was not found"
                .into(),
        ));
    }
    let family = configured_family(&declared).unwrap_or_else(|| {
        if declared.is_empty() {
            "unknown".into()
        } else {
            declared[0].clone()
        }
    });
    Ok(ModelArchitecture {
        family: family.clone(),
        supported: false,
        reason: format!(
            "detected transformer family {family:?} is not implemented by the Rust reference engine"
        ),
    })
}

fn configured_family(declared: &[String]) -> Option<String> {
    for candidate in declared {
        if candidate.contains("llama") {
            return Some("llama".into());
        }
        if candidate.contains("mistral") {
            return Some("mistral".into());
        }
        if candidate.contains("qwen2") {
            return Some("qwen2".into());
        }
        if candidate.contains("smollm") {
            return Some("smollm".into());
        }
    }
    declared.first().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parsing_validates_and_roundtrips() {
        let json = Json::parse(
            r#"{"vocab_size":32,"hidden_size":16,"intermediate_size":48,
                "num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,
                "rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":64,
                "tie_word_embeddings":true,"model_type":"llama"}"#,
        )
        .unwrap();
        let config = LlamaConfig::from_json(&json).unwrap();
        assert_eq!(config.head_dim(), 4);
        assert_eq!(config.kv_dim(), 8);
        assert_eq!(config.num_key_value_heads, 2);
        assert!(config.tie_word_embeddings);
        let round = LlamaConfig::from_json(&Json::parse(&config.to_json().to_string_compact()).unwrap()).unwrap();
        assert_eq!(round, config);

        let bad = Json::parse(
            r#"{"vocab_size":32,"hidden_size":15,"intermediate_size":48,
                "num_hidden_layers":2,"num_attention_heads":4}"#,
        )
        .unwrap();
        assert!(LlamaConfig::from_json(&bad).is_err());
    }

    #[test]
    fn detection_distinguishes_supported_and_unsupported_families() {
        let llama_tensors = vec![
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.norm.weight",
        ];
        let config = Json::parse(r#"{"model_type":"llama","architectures":["LlamaForCausalLM"]}"#).unwrap();
        let detected = detect_architecture(Some(&config), &llama_tensors).unwrap();
        assert!(detected.supported);
        assert_eq!(detected.family, "llama");

        let smol_config = Json::parse(r#"{"model_type":"llama","architectures":["SmolLMForCausalLM"]}"#).unwrap();
        let smol = detect_architecture(Some(&smol_config), &llama_tensors).unwrap();
        assert!(smol.supported);

        let gpt2_tensors = vec!["transformer.wte.weight", "transformer.h.0.attn.c_attn.weight"];
        let gpt2_config = Json::parse(r#"{"model_type":"gpt2"}"#).unwrap();
        let gpt2 = detect_architecture(Some(&gpt2_config), &gpt2_tensors).unwrap();
        assert!(!gpt2.supported);
        assert_eq!(gpt2.family, "gpt2");

        assert!(detect_architecture(Some(&config), &["random.weight"]).is_err());
    }
}
