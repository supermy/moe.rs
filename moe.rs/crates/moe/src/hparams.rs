//! DeepSeek-2 超参数。
//!
//! GLM-4.7-Flash 的 GGUF `general.architecture = "deepseek2"`，
//! 以下字段名与 GGUF 元数据键 `deepseek2.*` 一一对应。

use std::collections::HashMap;

/// 专家门控函数类型。对应 `deepseek2.expert_gating_func`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGatingFunc {
    /// 值 = 1，softmax 路由。
    Softmax = 1,
    /// 值 = 2，sigmoid 路由（GLM-4.7-Flash 使用）。
    Sigmoid = 2,
}

impl ExpertGatingFunc {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Softmax),
            2 => Some(Self::Sigmoid),
            _ => None,
        }
    }
}

/// DeepSeek-2 架构超参数。
///
/// 字段注释中标注了 GLM-4.7-Flash 的实际取值，便于核对。
#[derive(Debug, Clone)]
pub struct DeepSeek2HParams {
    /// `deepseek2.block_count` = 47
    pub block_count: u32,
    /// `deepseek2.context_length` = 202752
    pub context_length: u32,
    /// `deepseek2.embedding_length` = 2048（隐藏维度）
    pub embedding_length: u32,
    /// `deepseek2.feed_forward_length` = 10240（dense 层 FFN）
    pub feed_forward_length: u32,
    /// `deepseek2.attention.head_count` = 20
    pub head_count: u32,
    /// `deepseek2.attention.head_count_kv` = 1（MLA 解码后为 MQA）
    pub head_count_kv: u32,
    /// `deepseek2.rope.freq_base` = 1_000_000
    pub rope_freq_base: f32,
    /// `deepseek2.attention.layer_norm_rms_epsilon` = 1e-5
    pub rms_epsilon: f32,
    /// `deepseek2.expert_used_count` = 4（top-k 路由）
    pub expert_used_count: u32,
    /// `deepseek2.expert_group_count` = 1
    pub expert_group_count: u32,
    /// `deepseek2.expert_group_used_count` = 1
    pub expert_group_used_count: u32,
    /// `deepseek2.expert_gating_func` = 2 (Sigmoid)
    pub expert_gating_func: ExpertGatingFunc,
    /// `deepseek2.leading_dense_block_count` = 1（第 0 层为 dense FFN）
    pub leading_dense_block_count: u32,
    /// `deepseek2.vocab_size` = 154880
    pub vocab_size: u32,
    /// `deepseek2.attention.q_lora_rank` = 768（Q 压缩秩）
    pub q_lora_rank: u32,
    /// `deepseek2.attention.kv_lora_rank` = 512（KV 压缩秩）
    pub kv_lora_rank: u32,
    /// `deepseek2.attention.key_length` = 576（每头 K 总维度，含 RoPE 解耦部分）
    pub key_length: u32,
    /// `deepseek2.attention.value_length` = 512
    pub value_length: u32,
    /// `deepseek2.attention.key_length_mla` = 256（每头 K 的 MLA 潜在维度，不含 RoPE）
    pub key_length_mla: u32,
    /// `deepseek2.attention.value_length_mla` = 256
    pub value_length_mla: u32,
    /// `deepseek2.expert_feed_forward_length` = 1536
    pub expert_ffn_length: u32,
    /// `deepseek2.expert_count` = 64
    pub expert_count: u32,
    /// `deepseek2.expert_shared_count` = 1
    pub expert_shared_count: u32,
    /// `deepseek2.expert_weights_scale` = 1.8
    pub expert_weights_scale: f32,
    /// `deepseek2.expert_weights_norm` = true（归一化 top-k 概率）
    pub expert_weights_norm: bool,
    /// `deepseek2.rope.dimension_count` = 64（解耦 RoPE 维度）
    pub rope_dimension_count: u32,
}

impl DeepSeek2HParams {
    /// 从 GGUF KV 元数据构造。`arch_prefix` 通常为 `"deepseek2"`。
    pub fn from_kv(kv: &HashMap<String, GgufValue>, arch_prefix: &str) -> Result<Self, String> {
        let get_u32 = |key: &str| {
            let full = format!("{arch_prefix}.{key}");
            kv.get(&full).and_then(|v| v.as_u32()).ok_or(full)
        };
        let get_u32_or = |key: &str, default: u32| {
            let full = format!("{arch_prefix}.{key}");
            kv.get(&full).and_then(|v| v.as_u32()).unwrap_or(default)
        };
        let get_f32 = |key: &str| {
            let full = format!("{arch_prefix}.{key}");
            kv.get(&full).and_then(|v| v.as_f32()).ok_or(full)
        };
        let get_f32_or = |key: &str, default: f32| {
            let full = format!("{arch_prefix}.{key}");
            kv.get(&full).and_then(|v| v.as_f32()).unwrap_or(default)
        };
        let get_bool_or = |key: &str, default: bool| {
            let full = format!("{arch_prefix}.{key}");
            kv.get(&full).and_then(|v| v.as_bool()).unwrap_or(default)
        };

        // expert_gating_func: Qwen 默认 sigmoid (2)
        let gating = get_u32_or("expert_gating_func", 2);
        let gating = ExpertGatingFunc::from_u32(gating).unwrap_or(ExpertGatingFunc::Sigmoid);

        // MLA-specific fields: Qwen 无 MLA, 用默认值
        let key_length = get_u32("attention.key_length")?;
        let value_length = get_u32_or("attention.value_length", key_length);

        Ok(Self {
            block_count: get_u32("block_count")?,
            context_length: get_u32("context_length")?,
            embedding_length: get_u32("embedding_length")?,
            feed_forward_length: get_u32_or("feed_forward_length", 0),
            head_count: get_u32("attention.head_count")?,
            head_count_kv: get_u32_or("attention.head_count_kv", 1),
            rope_freq_base: get_f32_or("rope.freq_base", 1000000.0),
            rms_epsilon: get_f32("attention.layer_norm_rms_epsilon")?,
            expert_used_count: get_u32("expert_used_count")?,
            expert_group_count: get_u32_or("expert_group_count", 1),
            expert_group_used_count: get_u32_or("expert_group_used_count", 1),
            expert_gating_func: gating,
            leading_dense_block_count: get_u32_or("leading_dense_block_count", 0),
            vocab_size: get_u32_or("vocab_size", 0),
            q_lora_rank: get_u32_or("attention.q_lora_rank", 0),
            kv_lora_rank: get_u32_or("attention.kv_lora_rank", 0),
            key_length,
            value_length,
            key_length_mla: get_u32_or("attention.key_length_mla", key_length),
            value_length_mla: get_u32_or("attention.value_length_mla", value_length),
            expert_ffn_length: get_u32("expert_feed_forward_length")?,
            expert_count: get_u32("expert_count")?,
            expert_shared_count: get_u32_or("expert_shared_count", 0),
            expert_weights_scale: get_f32_or("expert_weights_scale", 1.0),
            expert_weights_norm: get_bool_or("expert_weights_norm", false),
            rope_dimension_count: get_u32_or("rope.dimension_count", key_length),
        })
    }

    /// MLA 解码后每头注意力维度 = key_length_mla + rope_dimension_count。
    /// GLM-4.7-Flash: 256 + 64 = 320。
    pub fn head_dim_decoded(&self) -> u32 {
        self.key_length_mla + self.rope_dimension_count
    }

    /// 第 `layer` 层是否为 dense FFN（前 `leading_dense_block_count` 层）。
    pub fn is_dense_layer(&self, layer: u32) -> bool {
        layer < self.leading_dense_block_count
    }

    /// GLM-4.7-Flash 的 end-of-generation token id。
    /// 当前 tokenizer 仍由外部管理，暂从词表特殊 token 表硬编码。
    pub fn eos_token(&self) -> u32 {
        154820
    }
}

/// GGUF 元数据值（简化版，完整实现在 `gguf` 模块）。
#[derive(Debug, Clone)]
pub enum GgufValue {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U32(v) => Some(*v),
            Self::I32(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }
}
