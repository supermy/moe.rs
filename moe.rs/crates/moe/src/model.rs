//! DeepSeek-2 模型架构（MLA 注意力 + MoE FFN）。
//!
//! 步骤 3 将完整实现前向计算图。当前骨架定义权重布局与层结构。

use crate::gguf::{GgufDType, GgufReader, GgufTensor};
use crate::hparams::DeepSeek2HParams;
use thiserror::Error;

/// 量化权重引用：指向 mmap 数据，携带 dtype 与 dims。
/// dims 与 GGUF ne 一致：dims[0] 是最内层（最快变化）维度。
#[derive(Debug, Clone, Copy)]
pub struct WeightRef<'a> {
    pub data: &'a [u8],
    pub dtype: GgufDType,
    pub n_dims: u32,
    pub dims: [u64; 4],
}

impl<'a> WeightRef<'a> {
    /// 从 GGUF tensor 构造引用。
    pub fn from_tensor(reader: &'a GgufReader, tensor: &'a GgufTensor) -> Self {
        Self {
            data: reader.tensor_data(tensor),
            dtype: tensor.dtype,
            n_dims: tensor.n_dims,
            dims: tensor.dims,
        }
    }

    /// dims 的前 n_dims 个切片。
    pub fn dims_slice(&self) -> &[u64] {
        &self.dims[..self.n_dims as usize]
    }

    /// 元素总数。
    pub fn nelements(&self) -> usize {
        self.dims_slice().iter().product::<u64>() as usize
    }
}

/// 单层权重引用。通过名称从 GGUF mmap 中定位，不复制数据。
#[derive(Debug, Default)]
pub struct LayerWeights<'a> {
    // --- 注意力（MLA） ---
    /// Q 压缩：[embedding, q_lora_rank]
    pub attn_q_a: Option<WeightRef<'a>>,
    /// Q 压缩后 RMSNorm：[q_lora_rank]  (F32)
    pub attn_q_a_norm: Option<WeightRef<'a>>,
    /// Q 解压：[q_lora_rank, head_count * key_length_mla]
    pub attn_q_b: Option<WeightRef<'a>>,
    /// KV 压缩（含 RoPE 部分）：[embedding, kv_lora_rank + rope_dim]
    pub attn_kv_a_mqa: Option<WeightRef<'a>>,
    /// KV 压缩后 RMSNorm：[kv_lora_rank]  (F32)
    pub attn_kv_a_norm: Option<WeightRef<'a>>,
    /// K 解压（吸收用）：[n_embd_head_qk_nope, kv_lora_rank, head_count]
    pub attn_k_b: Option<WeightRef<'a>>,
    /// V 解压（吸收用）：[kv_lora_rank, value_length_mla, head_count]
    pub attn_v_b: Option<WeightRef<'a>>,
    /// 输出投影：[head_count * value_length_mla, embedding]
    pub attn_output: Option<WeightRef<'a>>,
    /// 注意力前 RMSNorm：[embedding]  (F32)
    pub attn_norm: Option<WeightRef<'a>>,

    // --- FFN（dense 层） ---
    pub ffn_gate: Option<WeightRef<'a>>,
    pub ffn_up: Option<WeightRef<'a>>,
    pub ffn_down: Option<WeightRef<'a>>,
    /// FFN 前 RMSNorm：[embedding]  (F32)
    pub ffn_norm: Option<WeightRef<'a>>,

    // --- FFN（MoE 层） ---
    /// 路由器：[embedding, expert_count]  (F32)
    pub ffn_gate_inp: Option<WeightRef<'a>>,
    /// 路由概率偏置：[expert_count]  (F32)
    pub exp_probs_b: Option<WeightRef<'a>>,
    /// 专家栈 gate：[embedding, expert_ffn, expert_count]
    pub ffn_gate_exps: Option<WeightRef<'a>>,
    /// 专家栈 up：[embedding, expert_ffn, expert_count]
    pub ffn_up_exps: Option<WeightRef<'a>>,
    /// 专家栈 down：[expert_ffn, embedding, expert_count]
    pub ffn_down_exps: Option<WeightRef<'a>>,
    /// 共享专家 gate：[embedding, expert_ffn]
    pub ffn_gate_shexp: Option<WeightRef<'a>>,
    /// 共享专家 up：[embedding, expert_ffn]
    pub ffn_up_shexp: Option<WeightRef<'a>>,
    /// 共享专家 down：[expert_ffn, embedding]
    pub ffn_down_shexp: Option<WeightRef<'a>>,
}

/// 模型权重集合。所有权重均为 mmap 引用，零拷贝。
pub struct ModelWeights<'a> {
    pub token_embd: WeightRef<'a>,
    pub output_norm: WeightRef<'a>,
    /// output.weight 可能与 token_embd 共享（tie embeddings）。
    pub output: Option<WeightRef<'a>>,
    pub layers: Vec<LayerWeights<'a>>,
}

/// 已加载的模型。持有 GGUF reader 与解析后的超参数。
pub struct Model {
    pub reader: GgufReader,
    pub hparams: DeepSeek2HParams,
}

#[derive(Error, Debug)]
pub enum ModelError {
    #[error("architecture mismatch: expected deepseek2, got {0}")]
    BadArch(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("hparam error: {0}")]
    HParam(String),
}

impl Model {
    /// 从 GGUF 文件加载模型元数据与权重映射。不复制张量数据。
    pub fn load(path: &str) -> Result<Self, ModelError> {
        let reader = GgufReader::open(path).map_err(|e| ModelError::HParam(e.to_string()))?;

        let arch = reader
            .kv
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ModelError::BadArch("<missing>".into()))?;

        // 支持 deepseek2 (GLM-4.7-Flash) 和 qwen35moe (Qwen3.6)
        if arch != "deepseek2" && arch != "qwen35moe" {
            return Err(ModelError::BadArch(arch.to_string()));
        }

        let hparams = DeepSeek2HParams::from_kv(&reader.kv, arch)
            .map_err(ModelError::HParam)?;

        Ok(Self { reader, hparams })
    }

    /// 获取权重引用集合。
    pub fn weights(&self) -> Result<ModelWeights<'_>, ModelError> {
        let token_embd = self.weight_ref("token_embd.weight")?;
        let output_norm = self.weight_ref("output_norm.weight")?;
        let output = self.weight_ref_opt("output.weight");

        let n_layers = self.hparams.block_count as usize;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(self.layer_weights(i));
        }
        Ok(ModelWeights {
            token_embd,
            output_norm,
            output,
            layers,
        })
    }

    fn weight_ref(&self, name: &str) -> Result<WeightRef<'_>, ModelError> {
        let t = self
            .reader
            .tensor(name)
            .ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        Ok(WeightRef::from_tensor(&self.reader, t))
    }

    fn weight_ref_opt(&self, name: &str) -> Option<WeightRef<'_>> {
        self.reader.tensor(name).map(|t| WeightRef::from_tensor(&self.reader, t))
    }

    fn layer_weights(&self, layer: usize) -> LayerWeights<'_> {
        let p = |suffix: &str| -> Option<WeightRef<'_>> {
            let name = format!("blk.{layer}.{suffix}");
            self.reader.tensor(&name).map(|t| WeightRef::from_tensor(&self.reader, t))
        };
        LayerWeights {
            attn_q_a: p("attn_q_a.weight"),
            attn_q_a_norm: p("attn_q_a_norm.weight"),
            attn_q_b: p("attn_q_b.weight"),
            attn_kv_a_mqa: p("attn_kv_a_mqa.weight"),
            attn_kv_a_norm: p("attn_kv_a_norm.weight"),
            attn_k_b: p("attn_k_b.weight"),
            attn_v_b: p("attn_v_b.weight"),
            attn_output: p("attn_output.weight"),
            attn_norm: p("attn_norm.weight"),
            ffn_gate: p("ffn_gate.weight"),
            ffn_up: p("ffn_up.weight"),
            ffn_down: p("ffn_down.weight"),
            ffn_norm: p("ffn_norm.weight"),
            ffn_gate_inp: p("ffn_gate_inp.weight"),
            exp_probs_b: p("exp_probs_b.bias"),
            ffn_gate_exps: p("ffn_gate_exps.weight"),
            ffn_up_exps: p("ffn_up_exps.weight"),
            ffn_down_exps: p("ffn_down_exps.weight"),
            ffn_gate_shexp: p("ffn_gate_shexp.weight"),
            ffn_up_shexp: p("ffn_up_shexp.weight"),
            ffn_down_shexp: p("ffn_down_shexp.weight"),
        }
    }
}
