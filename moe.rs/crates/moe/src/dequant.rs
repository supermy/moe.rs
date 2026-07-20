//! 反量化内核：Q8_0 / Q4_K / Q5_K / Q6_K / F16 / IQ3_XXS / IQ3_S / IQ4_NL / IQ4_XS → F32。
//!
//! CPU 参考实现，公式逐字复刻自 llama.cpp `ggml-quants.c`。
//! 块结构与 6-bit scale 打包逻辑见 `ggml-common.h`。
//!
//! 约定：
//! - `data` 指向 mmap 的张量原始字节，按行连续存储多个块。
//! - `out` 长度必须等于元素总数（data 隐含的块数 × 块内元素数）。
//! - 调用方负责保证 `data.len()` 与 `out.len()` 匹配，本模块不做边界检查以保持参考路径简洁。

use crate::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS, KVALUES_IQ4NL_I8};
use half::f16;

/// 将 little-endian 的 2 字节 f16 转为 f32。
#[inline]
pub fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    f16::from_le_bytes(bytes).to_f32()
}

// ============================================================
// Q8_0: 34 字节/块, 32 元素/块
//   布局: d(f16, 2B) + qs(i8 × 32, 32B)
//   公式: y = qs * d
// ============================================================

const QK8_0: usize = 32;
const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0; // 34

/// IQ4_NL 块元素数（与 Q4_0/Q4_1 相同）
const QK4_NL: usize = 32;

pub fn dequantize_row_q8_0(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_Q8_0_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_Q8_0_SIZE..(i + 1) * BLOCK_Q8_0_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK8_0];
        for j in 0..QK8_0 {
            let q = qs[j] as i8 as f32;
            out[i * QK8_0 + j] = q * d;
        }
    }
}

// ============================================================
// K-quant 6-bit scale 解包：scales[12] 编码 8 组 (sc, m)
//   j < 4: sc = q[j] & 0x3F,        m = q[j+4] & 0x3F
//   j >= 4: sc = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
//           m  = (q[j+4] >> 4)    | ((q[j]   >> 6) << 4)
// ============================================================

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, m)
    }
}

// ============================================================
// Q4_K: 144 字节/块, 256 元素/块
//   布局: d(f16, 2B) + dmin(f16, 2B) + scales(12B) + qs(128B)
//   公式: y = d * sc * q4 - dmin * m
//   每 64 元素一组，2 子块（低 nibble / 高 nibble），各用一组 (sc, m)
// ============================================================

const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;
const BLOCK_Q4_K_SIZE: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 2; // 144

pub fn dequantize_row_q4_k(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_Q4_K_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_Q4_K_SIZE..(i + 1) * BLOCK_Q4_K_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let min = f16_to_f32([block[2], block[3]]);
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qs = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 2];

        let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
        let mut q = qs;
        let mut is = 0usize;
        for _j in (0..QK_K).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                y[l] = d1 * (q[l] & 0x0F) as f32 - m1;
            }
            for l in 0..32 {
                y[32 + l] = d2 * (q[l] >> 4) as f32 - m2;
            }
            y = &mut y[64..];
            q = &q[32..];
            is += 2;
        }
    }
}

// ============================================================
// Q5_K: 176 字节/块, 256 元素/块
//   布局: d(f16, 2B) + dmin(f16, 2B) + scales(12B) + qh(32B) + qs(128B)
//   公式: y = d * sc * q5 - dmin * m,  q5 = (qs_low4) + (qh_bit ? 16 : 0)
//   每 64 元素一组，2 子块；第 5 位从 qh 提取，掩码 u1/u2 每组左移 2 位
// ============================================================

const BLOCK_Q5_K_SIZE: usize = 2 + 2 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2; // 176

pub fn dequantize_row_q5_k(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_Q5_K_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_Q5_K_SIZE..(i + 1) * BLOCK_Q5_K_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let min = f16_to_f32([block[2], block[3]]);
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qh = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
        let qs = &block[4 + K_SCALE_SIZE + QK_K / 8..4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2];

        let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
        let mut ql = qs;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for _j in (0..QK_K).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                let q = (ql[l] & 0x0F) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                y[l] = d1 * q - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                y[32 + l] = d2 * q - m2;
            }
            y = &mut y[64..];
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// ============================================================
// Q6_K: 210 字节/块, 256 元素/块
//   布局: ql(128B) + qh(64B) + scales(i8 × 16, 16B) + d(f16, 2B)
//   公式: y = d * sc * (q6 - 32),  q6 = ql_low4 | (qh_2bits << 4)
//   每 128 元素一组，4 子块 × 32 元素；sc 为 int8 直接有符号
// ============================================================

const BLOCK_Q6_K_SIZE: usize = QK_K / 2 + QK_K / 4 + QK_K / 16 + 2; // 210

pub fn dequantize_row_q6_k(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_Q6_K_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_Q6_K_SIZE..(i + 1) * BLOCK_Q6_K_SIZE];
        let ql = &block[0..QK_K / 2];
        let qh = &block[QK_K / 2..QK_K / 2 + QK_K / 4];
        let scales = &block[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
        let d = f16_to_f32([
            block[QK_K / 2 + QK_K / 4 + QK_K / 16],
            block[QK_K / 2 + QK_K / 4 + QK_K / 16 + 1],
        ]);

        let mut y = &mut out[i * QK_K..(i + 1) * QK_K];
        let mut ql_p = ql;
        let mut qh_p = qh;
        let mut sc_p = scales;
        for _n in (0..QK_K).step_by(128) {
            let sc = scales_to_i8(sc_p);
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_p[l] & 0x0F) | ((qh_p[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) as i32 - 32;
                y[l] = d * sc[is] as f32 * q1 as f32;
                y[l + 32] = d * sc[is + 2] as f32 * q2 as f32;
                y[l + 64] = d * sc[is + 4] as f32 * q3 as f32;
                y[l + 96] = d * sc[is + 6] as f32 * q4 as f32;
            }
            y = &mut y[128..];
            ql_p = &ql_p[64..];
            qh_p = &qh_p[32..];
            sc_p = &sc_p[8..];
        }
    }
}

#[inline]
fn scales_to_i8(s: &[u8]) -> &[i8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const i8, s.len()) }
}

// ============================================================
// IQ4_NL: 18 字节/块, 32 元素/块
//   布局: d(f16, 2B) + qs(16B, 每字节含 2 个 4-bit 索引)
//   公式: y[j]    = d * kvalues[qs[j] & 0xf]
//         y[j+16] = d * kvalues[qs[j] >> 4]
//   kvalues_iq4nl 为 16 项 int8 非线性电平表
// ============================================================

const BLOCK_IQ4_NL_SIZE: usize = 2 + QK4_NL / 2; // 18

pub fn dequantize_row_iq4_nl(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_IQ4_NL_SIZE;
    let kv = KVALUES_IQ4NL_I8;
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ4_NL_SIZE..(i + 1) * BLOCK_IQ4_NL_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK4_NL / 2];
        let y = &mut out[i * QK4_NL..(i + 1) * QK4_NL];
        for j in 0..QK4_NL / 2 {
            y[j] = d * kv[(qs[j] & 0x0f) as usize] as f32;
            y[j + QK4_NL / 2] = d * kv[(qs[j] >> 4) as usize] as f32;
        }
    }
}

// ============================================================
// IQ4_XS: 136 字节/块, 256 元素/块
//   布局: d(f16, 2B) + scales_h(u16, 2B) + scales_l[4B] + qs(128B)
//   每 32 元素一组（8 组），ls = scales_l 低4位 | scales_h 2位 << 4
//   公式: dl = d * (ls - 32), y = dl * kvalues[nibble]
// ============================================================

const BLOCK_IQ4_XS_SIZE: usize = 2 + 2 + QK_K / 64 + QK_K / 2; // 136

pub fn dequantize_row_iq4_xs(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_IQ4_XS_SIZE;
    let kv = KVALUES_IQ4NL_I8;
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ4_XS_SIZE..(i + 1) * BLOCK_IQ4_XS_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..4 + QK_K / 64];
        let qs = &block[4 + QK_K / 64..4 + QK_K / 64 + QK_K / 2];
        let y = &mut out[i * QK_K..(i + 1) * QK_K];
        let mut qp = 0usize;
        for ib in 0..QK_K / 32 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as usize
                | ((((scales_h >> (2 * ib)) & 3) as usize) << 4);
            let dl = d * (ls as f32 - 32.0);
            for j in 0..16 {
                y[ib * 32 + j] = dl * kv[(qs[qp + j] & 0x0f) as usize] as f32;
                y[ib * 32 + j + 16] = dl * kv[(qs[qp + j] >> 4) as usize] as f32;
            }
            qp += 16;
        }
    }
}

// ============================================================
// IQ3_XXS: 98 字节/块, 256 元素/块 (3.0625 bpw)
//   布局: d(f16, 2B) + qs[96B] = qs_data[64B] + scales_and_signs[32B]
//   每 32 元素一组（8 组 = QK_K/32），每组 8B qs + 4B scale_sign
//   aux32 = scales_and_signs 的 4 字节 (LE)
//   db = d * (0.5 + (aux32 >> 28)) * 0.5
//   每 8 元素：2 个 grid 查表 (iq3xxs_grid[qs[2l]], iq3xxs_grid[qs[2l+1]])
//   符号由 ksigns_iq2xs[(aux32 >> 7*l) & 127] 给出
// ============================================================

const BLOCK_IQ3_XXS_SIZE: usize = 2 + 3 * QK_K / 8; // 98

pub fn dequantize_row_iq3_xxs(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_IQ3_XXS_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ3_XXS_SIZE..(i + 1) * BLOCK_IQ3_XXS_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs_all = &block[2..2 + 3 * QK_K / 8];
        let qs_data = &qs_all[..QK_K / 4]; // 前 64 字节为 qs
        let scales_and_signs = &qs_all[QK_K / 4..]; // 后 32 字节为 scale+sign
        let y = &mut out[i * QK_K..(i + 1) * QK_K];
        let mut yo = 0usize;
        let mut qsp = 0usize;
        for ib32 in 0..QK_K / 32 {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[4 * ib32],
                scales_and_signs[4 * ib32 + 1],
                scales_and_signs[4 * ib32 + 2],
                scales_and_signs[4 * ib32 + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l as u32)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs_data[qsp + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs_data[qsp + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    y[yo + j] = db * grid1[j] as f32 * s1;
                    y[yo + j + 4] = db * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qsp += 8;
        }
    }
}

// ============================================================
// IQ3_S: 110 字节/块, 256 元素/块 (3.4375 bpw)
//   布局: d(f16, 2B) + qs[64B] + qh[8B] + signs[32B] + scales[4B]
//   每 2 组 32 元素共用 1 个 scale 字节 (低4位 db1, 高4位 db2)
//   grid 索引 9-bit: qs | (qh_bit << 8)，使用 iq3s_grid[512]
//   db = d * (1 + 2*(scales nibble))
// ============================================================

const BLOCK_IQ3_S_SIZE: usize = 2 + 13 * QK_K / 32 + QK_K / 64; // 110

pub fn dequantize_row_iq3_s(data: &[u8], out: &mut [f32]) {
    let nb = data.len() / BLOCK_IQ3_S_SIZE;
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ3_S_SIZE..(i + 1) * BLOCK_IQ3_S_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK_K / 4];
        let qh = &block[2 + QK_K / 4..2 + QK_K / 4 + QK_K / 32];
        let signs = &block[2 + QK_K / 4 + QK_K / 32..2 + QK_K / 4 + QK_K / 32 + QK_K / 8];
        let scales = &block[2 + QK_K / 4 + QK_K / 32 + QK_K / 8..];
        let y = &mut out[i * QK_K..(i + 1) * QK_K];

        let mut yo = 0usize;
        let mut qsp = 0usize;
        let mut qhp = 0usize;
        let mut sp = 0usize;
        // 每次 ib32 步进 2，处理 2 组 32 元素
        for ib32 in (0..QK_K / 32).step_by(2) {
            let db1 = d * (1.0 + 2.0 * (scales[ib32 / 2] & 0x0f) as f32);
            let db2 = d * (1.0 + 2.0 * (scales[ib32 / 2] >> 4) as f32);
            // 第一半（db1）
            for l in 0..4 {
                let qh_byte = qh[qhp];
                let idx1 = (qs[qsp + 2 * l] as usize) | (((qh_byte >> (2 * l)) & 1) as usize) << 8;
                let idx2 = (qs[qsp + 2 * l + 1] as usize)
                    | (((qh_byte >> (2 * l + 1)) & 1) as usize) << 8;
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let signs_byte = signs[sp + l];
                for j in 0..4 {
                    let s1 = if signs_byte & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs_byte & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    y[yo + j] = db1 * grid1[j] as f32 * s1;
                    y[yo + j + 4] = db1 * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qsp += 8;
            sp += 4;
            // 第二半（db2）
            for l in 0..4 {
                let qh_byte = qh[qhp + 1];
                let idx1 = (qs[qsp + 2 * l] as usize) | (((qh_byte >> (2 * l)) & 1) as usize) << 8;
                let idx2 = (qs[qsp + 2 * l + 1] as usize)
                    | (((qh_byte >> (2 * l + 1)) & 1) as usize) << 8;
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let signs_byte = signs[sp + l];
                for j in 0..4 {
                    let s1 = if signs_byte & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs_byte & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    y[yo + j] = db2 * grid1[j] as f32 * s1;
                    y[yo + j + 4] = db2 * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qhp += 2;
            qsp += 8;
            sp += 4;
        }
    }
}

// ============================================================
// 量化点积：直接从量化数据计算 dot(q_row, x_f32)，无需全行反量化。
// 核心优化：x 向量驻留 L2 cache，仅流式读取量化数据，带宽降低 4-8x。
// 栈 buffer 实现：每块反量化到栈上 1KB buffer，再用简单循环做点积，
// 让编译器自动向量化点积内循环（比融合实现快 ~20%）。
// ============================================================

/// Q4_K 行点积（栈 buffer 反量化 + 点积）。
pub fn dot_q4k_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_Q4_K_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_Q4_K_SIZE..(i + 1) * BLOCK_Q4_K_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let min = f16_to_f32([block[2], block[3]]);
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qs = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 2];

        // 反量化到栈 buffer
        let mut q = qs;
        let mut is = 0usize;
        let mut yo = 0usize;
        for _j in (0..QK_K).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                buf[yo + l] = d1 * (q[l] & 0x0F) as f32 - m1;
            }
            for l in 0..32 {
                buf[yo + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
            }
            q = &q[32..];
            is += 2;
            yo += 64;
        }

        // 点积（简单循环，编译器可自动向量化）
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// Q5_K 行点积（栈 buffer 反量化 + 点积）。
pub fn dot_q5k_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_Q5_K_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_Q5_K_SIZE..(i + 1) * BLOCK_Q5_K_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let min = f16_to_f32([block[2], block[3]]);
        let scales = &block[4..4 + K_SCALE_SIZE];
        let qh = &block[4 + K_SCALE_SIZE..4 + K_SCALE_SIZE + QK_K / 8];
        let qs = &block[4 + K_SCALE_SIZE + QK_K / 8..4 + K_SCALE_SIZE + QK_K / 8 + QK_K / 2];

        // 反量化到栈 buffer
        let mut ql = qs;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        let mut yo = 0usize;
        for _j in (0..QK_K).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            for l in 0..32 {
                let q = (ql[l] & 0x0F) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                buf[yo + l] = d1 * q - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                buf[yo + 32 + l] = d2 * q - m2;
            }
            ql = &ql[32..];
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
            yo += 64;
        }

        // 点积
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// Q6_K 行点积（栈 buffer 反量化 + 点积）。
pub fn dot_q6k_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_Q6_K_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_Q6_K_SIZE..(i + 1) * BLOCK_Q6_K_SIZE];
        let ql = &block[0..QK_K / 2];
        let qh = &block[QK_K / 2..QK_K / 2 + QK_K / 4];
        let scales = &block[QK_K / 2 + QK_K / 4..QK_K / 2 + QK_K / 4 + QK_K / 16];
        let d = f16_to_f32([
            block[QK_K / 2 + QK_K / 4 + QK_K / 16],
            block[QK_K / 2 + QK_K / 4 + QK_K / 16 + 1],
        ]);

        // 反量化到栈 buffer
        let mut ql_p = ql;
        let mut qh_p = qh;
        let mut sc_p = scales;
        let mut yo = 0usize;
        for _n in (0..QK_K).step_by(128) {
            let sc = scales_to_i8(sc_p);
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql_p[l] & 0x0F) | ((qh_p[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) as i32 - 32;
                buf[yo + l] = d * sc[is] as f32 * q1 as f32;
                buf[yo + 32 + l] = d * sc[is + 2] as f32 * q2 as f32;
                buf[yo + 64 + l] = d * sc[is + 4] as f32 * q3 as f32;
                buf[yo + 96 + l] = d * sc[is + 6] as f32 * q4 as f32;
            }
            ql_p = &ql_p[64..];
            qh_p = &qh_p[32..];
            sc_p = &sc_p[8..];
            yo += 128;
        }

        // 点积
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// Q8_0 行点积（栈 buffer 反量化 + 点积）。
pub fn dot_q8_0_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_Q8_0_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK8_0];
    for i in 0..nb {
        let block = &data[i * BLOCK_Q8_0_SIZE..(i + 1) * BLOCK_Q8_0_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK8_0];
        // 反量化到栈 buffer
        for j in 0..QK8_0 {
            buf[j] = qs[j] as i8 as f32 * d;
        }
        // 点积
        let xs = &x[i * QK8_0..(i + 1) * QK8_0];
        for j in 0..QK8_0 {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// F16 行点积。
pub fn dot_f16_f32(data: &[u8], x: &[f32]) -> f32 {
    let n = data.len() / 2;
    let mut sum = 0.0f32;
    for i in 0..n {
        let v = f16_to_f32([data[i * 2], data[i * 2 + 1]]);
        sum += v * x[i];
    }
    sum
}

/// F32 行点积。
pub fn dot_f32_f32(data: &[u8], x: &[f32]) -> f32 {
    let n = data.len() / 4;
    let mut sum = 0.0f32;
    for i in 0..n {
        let v = f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        sum += v * x[i];
    }
    sum
}

// ============================================================
// IQ 类型行点积：栈 buffer 反量化 + 点积，与 K-quant 路径一致
// ============================================================

/// IQ4_NL 行点积。
pub fn dot_iq4_nl_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_IQ4_NL_SIZE;
    let kv = KVALUES_IQ4NL_I8;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK4_NL];
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ4_NL_SIZE..(i + 1) * BLOCK_IQ4_NL_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK4_NL / 2];
        for j in 0..QK4_NL / 2 {
            buf[j] = d * kv[(qs[j] & 0x0f) as usize] as f32;
            buf[j + QK4_NL / 2] = d * kv[(qs[j] >> 4) as usize] as f32;
        }
        let xs = &x[i * QK4_NL..(i + 1) * QK4_NL];
        for j in 0..QK4_NL {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// IQ4_XS 行点积。
pub fn dot_iq4_xs_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_IQ4_XS_SIZE;
    let kv = KVALUES_IQ4NL_I8;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ4_XS_SIZE..(i + 1) * BLOCK_IQ4_XS_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let scales_h = u16::from_le_bytes([block[2], block[3]]);
        let scales_l = &block[4..4 + QK_K / 64];
        let qs = &block[4 + QK_K / 64..4 + QK_K / 64 + QK_K / 2];
        let mut qp = 0usize;
        for ib in 0..QK_K / 32 {
            let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as usize
                | ((((scales_h >> (2 * ib)) & 3) as usize) << 4);
            let dl = d * (ls as f32 - 32.0);
            for j in 0..16 {
                buf[ib * 32 + j] = dl * kv[(qs[qp + j] & 0x0f) as usize] as f32;
                buf[ib * 32 + j + 16] = dl * kv[(qs[qp + j] >> 4) as usize] as f32;
            }
            qp += 16;
        }
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// IQ3_XXS 行点积。
pub fn dot_iq3_xxs_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_IQ3_XXS_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ3_XXS_SIZE..(i + 1) * BLOCK_IQ3_XXS_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs_all = &block[2..2 + 3 * QK_K / 8];
        let qs_data = &qs_all[..QK_K / 4];
        let scales_and_signs = &qs_all[QK_K / 4..];
        let mut yo = 0usize;
        let mut qsp = 0usize;
        for ib32 in 0..QK_K / 32 {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[4 * ib32],
                scales_and_signs[4 * ib32 + 1],
                scales_and_signs[4 * ib32 + 2],
                scales_and_signs[4 * ib32 + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l as u32)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs_data[qsp + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs_data[qsp + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1 = if signs & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    buf[yo + j] = db * grid1[j] as f32 * s1;
                    buf[yo + j + 4] = db * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qsp += 8;
        }
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// IQ3_S 行点积。
pub fn dot_iq3_s_f32(data: &[u8], x: &[f32]) -> f32 {
    let nb = data.len() / BLOCK_IQ3_S_SIZE;
    let mut sum = 0.0f32;
    let mut buf = [0.0f32; QK_K];
    for i in 0..nb {
        let block = &data[i * BLOCK_IQ3_S_SIZE..(i + 1) * BLOCK_IQ3_S_SIZE];
        let d = f16_to_f32([block[0], block[1]]);
        let qs = &block[2..2 + QK_K / 4];
        let qh = &block[2 + QK_K / 4..2 + QK_K / 4 + QK_K / 32];
        let signs = &block[2 + QK_K / 4 + QK_K / 32..2 + QK_K / 4 + QK_K / 32 + QK_K / 8];
        let scales = &block[2 + QK_K / 4 + QK_K / 32 + QK_K / 8..];
        let mut yo = 0usize;
        let mut qsp = 0usize;
        let mut qhp = 0usize;
        let mut sp = 0usize;
        for ib32 in (0..QK_K / 32).step_by(2) {
            let db1 = d * (1.0 + 2.0 * (scales[ib32 / 2] & 0x0f) as f32);
            let db2 = d * (1.0 + 2.0 * (scales[ib32 / 2] >> 4) as f32);
            for l in 0..4 {
                let qh_byte = qh[qhp];
                let idx1 = (qs[qsp + 2 * l] as usize) | (((qh_byte >> (2 * l)) & 1) as usize) << 8;
                let idx2 = (qs[qsp + 2 * l + 1] as usize)
                    | (((qh_byte >> (2 * l + 1)) & 1) as usize) << 8;
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let signs_byte = signs[sp + l];
                for j in 0..4 {
                    let s1 = if signs_byte & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs_byte & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    buf[yo + j] = db1 * grid1[j] as f32 * s1;
                    buf[yo + j + 4] = db1 * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qsp += 8;
            sp += 4;
            for l in 0..4 {
                let qh_byte = qh[qhp + 1];
                let idx1 = (qs[qsp + 2 * l] as usize) | (((qh_byte >> (2 * l)) & 1) as usize) << 8;
                let idx2 = (qs[qsp + 2 * l + 1] as usize)
                    | (((qh_byte >> (2 * l + 1)) & 1) as usize) << 8;
                let grid1 = IQ3S_GRID[idx1].to_le_bytes();
                let grid2 = IQ3S_GRID[idx2].to_le_bytes();
                let signs_byte = signs[sp + l];
                for j in 0..4 {
                    let s1 = if signs_byte & KMASK_IQ2XS[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs_byte & KMASK_IQ2XS[j + 4] != 0 { -1.0 } else { 1.0 };
                    buf[yo + j] = db2 * grid1[j] as f32 * s1;
                    buf[yo + j + 4] = db2 * grid2[j] as f32 * s2;
                }
                yo += 8;
            }
            qhp += 2;
            qsp += 8;
            sp += 4;
        }
        let xs = &x[i * QK_K..(i + 1) * QK_K];
        for j in 0..QK_K {
            sum += buf[j] * xs[j];
        }
    }
    sum
}

/// 量化块信息：(块元素数, 块字节数)。
pub fn block_info(dtype: crate::gguf::GgufDType) -> (usize, usize) {
    use crate::gguf::GgufDType::*;
    match dtype {
        F32 => (1, 4),
        F16 => (1, 2),
        Q8_0 => (QK8_0, BLOCK_Q8_0_SIZE),
        Q4K => (QK_K, BLOCK_Q4_K_SIZE),
        Q5K => (QK_K, BLOCK_Q5_K_SIZE),
        Q6K => (QK_K, BLOCK_Q6_K_SIZE),
        // IQ3_XXS: 256 elem, 2B half d + 96B qs = 98B
        IQ3XXS => (QK_K, 2 + 3 * QK_K / 8),
        // IQ3_S: 256 elem, 2B d + 64B qs + 8B qh + 32B signs + 4B scales = 110B
        IQ3S => (QK_K, 2 + 13 * QK_K / 32 + QK_K / 64),
        // IQ4_NL: 32 elem, 2B d + 16B qs = 18B
        IQ4NL => (QK4_NL, 2 + QK4_NL / 2),
        // IQ4_XS: 256 elem, 2B d + 2B scales_h + 4B scales_l + 128B qs = 136B
        IQ4XS => (QK_K, 2 + 2 + QK_K / 64 + QK_K / 2),
        // IQ2_S: 256 elem, 2B d + 64B qs + 16B qh = 82B
        IQ2S => (QK_K, 2 + QK_K / 4 + QK_K / 16),
        // IQ2_XS: 256 elem, 2B d + 64B qs + 8B qh = 74B
        IQ2XS => (QK_K, 2 + QK_K / 4 + QK_K / 32),
        // IQ2_XXS: 256 elem, 2B d + 64B qs = 66B
        IQ2XXS => (QK_K, 2 + QK_K / 4),
        // IQ1_S: 256 elem, 2B d + 32B qs + 16B qh = 50B
        IQ1S => (QK_K, 2 + QK_K / 8 + QK_K / 16),
        // IQ1_M: 256 elem, 32B qs + 16B qh + 8B delta = 56B (无 d, delta 代替)
        IQ1M => (QK_K, QK_K / 8 + QK_K / 16 + QK_K / 32),
        _ => panic!("unsupported dtype for dot product: {:?}", dtype),
    }
}

/// 通用量化行点积：根据 dtype 分发到对应实现。
pub fn dot_quant_f32(data: &[u8], dtype: crate::gguf::GgufDType, x: &[f32]) -> f32 {
    use crate::gguf::GgufDType::*;
    match dtype {
        F32 => dot_f32_f32(data, x),
        F16 => dot_f16_f32(data, x),
        Q8_0 => dot_q8_0_f32(data, x),
        Q4K => dot_q4k_f32(data, x),
        Q5K => dot_q5k_f32(data, x),
        Q6K => dot_q6k_f32(data, x),
        IQ3XXS => dot_iq3_xxs_f32(data, x),
        IQ3S => dot_iq3_s_f32(data, x),
        IQ4NL => dot_iq4_nl_f32(data, x),
        IQ4XS => dot_iq4_xs_f32(data, x),
        _ => panic!("unsupported dtype: {:?}", dtype),
    }
}
