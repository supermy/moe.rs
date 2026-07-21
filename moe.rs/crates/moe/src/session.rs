//! 推理会话：管理 KV 缓存、上下文窗口与生成状态。
//!
//! AGENT.md 目标：通过实时 KV 复用和磁盘 KV 检查点，
//! 使长时间的本地 Agent 会话变得实用。

use crate::hparams::DeepSeek2HParams;

/// MLA 注意力的 KV 缓存。
///
/// DeepSeek-2 MLA 只需缓存压缩后的 KV 潜在向量（kv_lora_rank + rope_dim），
/// 而非完整的多头 K/V，这是 MLA 显存效率的核心。
pub struct KvCache {
    /// 每层缓存：[seq_len, kv_lora_rank + rope_dimension_count]
    pub layers: Vec<Vec<f32>>,
    /// 当前已填充的序列长度。
    pub seq_len: usize,
    /// 最大容量（context_length）。
    pub capacity: usize,
    /// 每层缓存行宽 = kv_lora_rank + rope_dimension_count。
    pub row_width: usize,
}

impl KvCache {
    pub fn new(hp: &DeepSeek2HParams, capacity: usize) -> Self {
        let row_width = hp.kv_lora_rank as usize + hp.rope_dimension_count as usize;
        let layers = (0..hp.block_count)
            .map(|_| vec![0.0; capacity * row_width])
            .collect();
        Self {
            layers,
            seq_len: 0,
            capacity,
            row_width,
        }
    }

    /// 追加一个 token 的 KV 到所有层。
    pub fn append(&mut self, _token_kv: &[Vec<f32>]) {
        // 步骤 3 实现：将 MLA 压缩 KV 写入缓存
        self.seq_len += 1;
    }

    /// 丢弃 `n` 个最早的 token（滑动窗口）。
    pub fn shift_left(&mut self, n: usize) {
        let n = n.min(self.seq_len);
        for layer in &mut self.layers {
            layer.copy_within(n * self.row_width.., 0);
        }
        self.seq_len -= n;
    }
}

/// 推理会话。
pub struct Session {
    pub kv_cache: KvCache,
    /// 已生成的 token 序列。
    pub tokens: Vec<u32>,
}

impl Session {
    pub fn new(hp: &DeepSeek2HParams, capacity: usize) -> Self {
        Self {
            kv_cache: KvCache::new(hp, capacity),
            tokens: Vec::new(),
        }
    }
}
