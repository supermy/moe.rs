//! 张量类型与存储后端。
//!
//! `Tensor` 是引擎内部的运行时张量。权重张量通过 `QuantTensor` 引用
//! GGUF mmap 中的量化数据，运行时按需反量化到 `Tensor`。

use crate::gguf::GgufDType;

/// 运行时张量存储位置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// CPU 主存（参考/调试路径，或 GPU 不可用时）。
    Cpu,
    /// GPU 显存（CUDA 路径）。
    Cuda,
}

/// 运行时张量。数据以 f32 行主序存储（CPU 参考路径）。
///
/// 维度约定与 ggml 一致：`dims[0]` 是最内层（最快变化）维度。
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
    pub backend: Backend,
}

impl Tensor {
    pub fn zeros(dims: Vec<usize>) -> Self {
        let n: usize = dims.iter().product();
        Self {
            dims,
            data: vec![0.0; n],
            backend: Backend::Cpu,
        }
    }

    pub fn nelements(&self) -> usize {
        self.data.len()
    }

    pub fn ndim(&self) -> usize {
        self.dims.len()
    }
}

/// 量化权重张量：引用 GGUF mmap 中的原始字节，不复制。
#[derive(Debug, Clone, Copy)]
pub struct QuantTensor<'a> {
    pub dtype: GgufDType,
    pub dims: &'a [u64],
    pub data: &'a [u8],
}

impl<'a> QuantTensor<'a> {
    /// 元素总数。
    pub fn nelements(&self) -> usize {
        self.dims.iter().product::<u64>() as usize
    }
}
