//! `moe` — DeepSeek-2 架构（MLA + MoE）推理引擎核心库。
//!
//! 设计目标见仓库根目录 `AGENT.md`：
//! - 生产路径为 CUDA 图推理，CPU 后端仅作参考/调试。
//! - 模型加载基于 mmap，不复制完整 GGUF。
//! - 正确性优先于速度。

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]

pub mod gguf;
pub mod hparams;
pub mod tensor;
pub mod model;
pub mod cpu;
pub mod dequant;
pub mod tokenizer;
pub mod session;
pub mod sampler;
pub mod iq_tables;

pub use gguf::{GgufDType, GgufReader, GgufTensor};
pub use hparams::DeepSeek2HParams;
pub use tensor::{Backend, QuantTensor, Tensor};
pub use model::{Model, ModelWeights, LayerWeights, WeightRef};
pub use session::Session;
pub use sampler::{uniform_real, Mt19937, Sampler};
pub use cpu::{CpuLayer, CpuModel};
pub use tokenizer::{SpecialTokens, Tokenizer};

#[cfg(feature = "cuda")]
pub mod gpu;

#[cfg(feature = "cuda")]
pub use moe_cuda;
