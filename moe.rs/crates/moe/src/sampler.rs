//! 采样策略。
//!
//! 与 llama.cpp `llama-sampler.cpp` bit 级兼容：
//! - RNG: `std::mt19937`，创建一次后跨 token 复用
//! - 分布: `std::uniform_real_distribution<double>(0.0, 1.0)`
//! - 链序: temp → top-k → top-p → min-p → dist (与 llama.cpp 一致: temp 在 top_k 之前)
//! - softmax 使用 `expf`（f32），累积和按 llama.cpp 的类型规则

// ============================================================
// MT19937 RNG — 与 C++ std::mt19937 完全兼容
// ============================================================

/// MT19937 伪随机数生成器，与 C++ `std::mt19937` 二进制兼容。
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    const N: usize = 624;
    const M: usize = 397;
    const MATRIX_A: u32 = 0x9908_B0DF;
    const UPPER_MASK: u32 = 0x8000_0000;
    const LOWER_MASK: u32 = 0x7FFF_FFFF;

    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; Self::N];
        state[0] = seed;
        for i in 1..Self::N {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        Self { state, index: Self::N }
    }

    fn twist(&mut self) {
        for i in 0..Self::N {
            let y = (self.state[i] & Self::UPPER_MASK)
                | (self.state[(i + 1) % Self::N] & Self::LOWER_MASK);
            let mut next = self.state[(i + Self::M) % Self::N] ^ (y >> 1);
            if y & 1 != 0 {
                next ^= Self::MATRIX_A;
            }
            self.state[i] = next;
        }
        self.index = 0;
    }

    /// 生成下一个 32 位随机数（与 std::mt19937::operator() 一致）。
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= Self::N {
            self.twist();
        }
        let y = self.state[self.index];
        self.index += 1;
        // Tempering
        let y = y ^ (y >> 11);
        let y = y ^ ((y << 7) & 0x9D2C_5680);
        let y = y ^ ((y << 15) & 0xEFC6_0000);
        y ^ (y >> 18)
    }

    /// 导出 RNG 状态为 [625] u32 (state[624] + index[1])，用于上传到 GPU。
    pub fn export_state(&self) -> Vec<u32> {
        let mut buf = Vec::with_capacity(625);
        buf.extend_from_slice(&self.state);
        buf.push(self.index as u32);
        buf
    }

    /// 从 [625] u32 导入 RNG 状态（从 GPU 下载后恢复）。
    pub fn import_state(&mut self, buf: &[u32]) {
        assert_eq!(buf.len(), 625);
        self.state.copy_from_slice(&buf[0..624]);
        self.index = buf[624] as usize;
    }
}

/// 生成 [0, 1) 区间的 double，与 libstdc++ `std::uniform_real_distribution<double>(0.0, 1.0)` 兼容。
///
/// 底层为 `std::generate_canonical<double, 53>`，对 32 位 RNG 调用 2 次：
/// `sum = rng_1 + rng_2 * 2^32`，`result = sum / 2^64`。
/// 使用 f64 算术以匹配 libstdc++ 的 `_RealType=double` 中间精度。
pub fn uniform_real(rng: &mut Mt19937) -> f64 {
    let a = rng.next_u32() as f64;
    let b = rng.next_u32() as f64;
    let r = 4294967296.0_f64; // 2^32
    let sum = a + b * r; // libstdc++: __sum = a + b * r
    let tmp = r * r; // 2^64
    sum / tmp
}

// ============================================================
// 采样器
// ============================================================

/// 采样参数。与 llama.cpp CLI 参数对应。
#[derive(Debug, Clone)]
pub struct Sampler {
    pub temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    /// 重复惩罚，1.0 = 禁用（当前未实现，预留）。
    pub repeat_penalty: f32,
    pub seed: u32,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temp: 1.0,
            top_p: 0.95,
            min_p: 0.01,
            top_k: 40,
            repeat_penalty: 1.0,
            seed: 3407,
        }
    }
}

impl Sampler {
    /// 贪婪解码预设（temp 0）。
    pub fn deterministic() -> Self {
        Self {
            temp: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 3407,
        }
    }

    /// 创建与 llama.cpp 一致的 RNG（相同种子产生相同序列）。
    pub fn new_rng(&self) -> Mt19937 {
        Mt19937::new(self.seed)
    }

    /// 使用持久 RNG 采样（与 llama.cpp 一致：RNG 在多次 sample 间复用）。
    ///
    /// 完整链：temp → top-k → top-p → min-p → dist (与 llama.cpp 一致)
    ///
    /// 关键：当过滤后仅剩 1 个候选时，dist 不消耗 RNG（greedy fallback）。
    pub fn sample_with_rng(&self, logits: &[f32], rng: &mut Mt19937) -> u32 {
        if self.temp <= 0.0 {
            return greedy_argmax(logits);
        }

        // 构建 (token_id, logit) 对
        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, l))
            .collect();

        // 1. Temp: logit /= temp (llama.cpp 顺序: temp 在 top_k 之前)
        // 对 top_p 的 softmax 有影响: temp<1 使分布更尖锐, top_p 保留更少 token
        let temp = self.temp;
        for (_, l) in &mut candidates {
            *l /= temp;
        }

        // 2. Top-k: 降序排序 + 截断（llama.cpp: partial_sort + size=k）
        candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        if self.top_k > 0 && (self.top_k as usize) < candidates.len() {
            candidates.truncate(self.top_k as usize);
        }

        // 3. Top-p: softmax(expf, f32) → 归一化(float cum_sum) → f32 累积 → 截断
        // 与 llama.cpp top_p_apply 一致：
        //   softmax_impl 用 float cum_sum 归一化（非 double）
        //   top_p 用 float cum_sum 累积判断截断
        if self.top_p < 1.0 {
            let max_logit = candidates[0].1;
            // llama.cpp softmax_impl: p = expf(logit - max), cum_sum (float) 累加, p /= cum_sum
            let mut probs: Vec<f32> = candidates
                .iter()
                .map(|&(_, l)| (l - max_logit).exp())
                .collect();
            // llama.cpp 用 float cum_sum 归一化（不是 double！）
            let cum_sum: f32 = probs.iter().sum();
            for p in &mut probs {
                *p /= cum_sum;
            }
            // f32 累积和，找到 >= top_p 的截断点
            let mut cum = 0.0f32;
            let mut last_idx = candidates.len();
            for (i, p) in probs.iter().enumerate() {
                cum += *p;
                if cum >= self.top_p {
                    last_idx = i + 1;
                    break;
                }
            }
            candidates.truncate(last_idx);
        }

        // 4. Min-p: threshold = max_logit + logf(min_p), 保留 logit >= threshold
        if self.min_p > 0.0 {
            let max_logit = candidates[0].1;
            let threshold = max_logit + self.min_p.ln();
            candidates.retain(|&(_, l)| l >= threshold);
        }

        // 5. Dist: 与 llama.cpp dist_apply 完全一致
        //   edge case: size == 0 → 返回 0
        //   edge case: size == 1 → 不消耗 RNG，直接返回（greedy fallback）
        //   否则: softmax(expf, f32) → sum_cum(double) → rnd → 逆 CDF 游走
        if candidates.is_empty() {
            return 0;
        }
        if candidates.len() == 1 {
            return candidates[0].0;
        }

        let max_logit = candidates[0].1;
        let probs: Vec<f32> = candidates
            .iter()
            .map(|&(_, l)| (l - max_logit).exp())
            .collect();
        // llama.cpp: sum_cum 是 double，p 是 float（提升为 double 累加）
        let mut sum_cum = 0.0f64;
        for &p in &probs {
            sum_cum += p as f64;
        }

        let rnd = uniform_real(rng);
        let sum_tgt = sum_cum * rnd;

        // llama.cpp: sum_run 是 double（不是 float！），p 是 float（提升为 double 累加）
        let mut sum_run = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            sum_run += p as f64;
            if sum_run >= sum_tgt {
                return candidates[i].0;
            }
        }

        // fallback（理论上不会到达）
        candidates.last().map(|&(id, _)| id).unwrap_or(0)
    }

    /// 单次采样（创建临时 RNG，不适用于多 token 生成）。
    pub fn sample(&self, logits: &[f32]) -> u32 {
        let mut rng = self.new_rng();
        self.sample_with_rng(logits, &mut rng)
    }
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}
