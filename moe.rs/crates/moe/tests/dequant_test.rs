//! 反量化内核 TDD 测试。
//!
//! 测试策略：
//! 1. 合成块测试：手工构造已知块，验证反量化公式
//! 2. GGUF 集成测试：读取真实张量，验证维度与数值合理性

use moe::dequant;
use moe::GgufReader;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

// ============================================================
// F16 → F32 转换
// ============================================================

#[test]
fn test_f16_to_f32() {
    // 1.0 in f16 = 0x3C00
    let bytes = [0x00, 0x3C];
    assert_eq!(dequant::f16_to_f32(bytes), 1.0);

    // 2.0 in f16 = 0x4000
    let bytes = [0x00, 0x40];
    assert_eq!(dequant::f16_to_f32(bytes), 2.0);

    // 0.5 in f16 = 0x3800
    let bytes = [0x00, 0x38];
    assert_eq!(dequant::f16_to_f32(bytes), 0.5);

    // 0.0 in f16 = 0x0000
    let bytes = [0x00, 0x00];
    assert_eq!(dequant::f16_to_f32(bytes), 0.0);
}

// ============================================================
// Q8_0 反量化：y = qs * d
// ============================================================

#[test]
fn test_dequant_q8_0_synthetic() {
    // 构造一个 Q8_0 块：d=2.0, qs=[1,-1,2,-2,...,16,-16]
    let d_f16: [u8; 2] = [0x00, 0x40]; // 2.0 in f16
    let qs: [i8; 32] = {
        let mut arr = [0i8; 32];
        for i in 0..16 {
            arr[i * 2] = (i + 1) as i8;
            arr[i * 2 + 1] = -((i + 1) as i8);
        }
        arr
    };

    let mut block = Vec::with_capacity(34);
    block.extend_from_slice(&d_f16);
    block.extend_from_slice(bytemuck::cast_slice(&qs));

    let mut out = vec![0.0f32; 32];
    dequant::dequantize_row_q8_0(&block, &mut out);

    for i in 0..16 {
        let v = (i + 1) as f32 * 2.0;
        assert!((out[i * 2] - v).abs() < 1e-6, "out[{}] = {}, expected {}", i * 2, out[i * 2], v);
        assert!((out[i * 2 + 1] + v).abs() < 1e-6, "out[{}] = {}, expected {}", i * 2 + 1, out[i * 2 + 1], -v);
    }
}

#[test]
fn test_dequant_q8_0_zero_block() {
    // 全零块：d=0, qs=0 → 全零输出
    let block = vec![0u8; 34];
    let mut out = vec![0.0f32; 32];
    dequant::dequantize_row_q8_0(&block, &mut out);
    assert!(out.iter().all(|&v| v == 0.0));
}

// ============================================================
// Q4_K 反量化：y = d*sc*q4 - min*m
// ============================================================

#[test]
fn test_dequant_q4_k_synthetic() {
    // 构造一个 Q4_K 块：
    // d=1.0, dmin=0.0, 所有 sc=1, m=0 → y = q4
    let d_f16: [u8; 2] = [0x00, 0x3C];     // 1.0
    let dmin_f16: [u8; 2] = [0x00, 0x00];  // 0.0
    // scales[0..3] = 1, scales[4..7] = 0, scales[8..11] = 1 → 所有 sc=1, m=0
    let scales: [u8; 12] = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    // qs: 每字节打包两个 4-bit 值。qs[i] = i → q[2i]=i&0xF, q[2i+1]=i>>4
    // 为了简单，设所有 qs = 0x11 → 所有 q4 = 1 → y = 1.0
    let qs: [u8; 128] = [0x11; 128];

    let mut block = Vec::with_capacity(144);
    block.extend_from_slice(&d_f16);
    block.extend_from_slice(&dmin_f16);
    block.extend_from_slice(&scales);
    block.extend_from_slice(&qs);

    let mut out = vec![0.0f32; 256];
    dequant::dequantize_row_q4_k(&block, &mut out);

    // 所有输出应为 1.0
    for (i, &v) in out.iter().enumerate() {
        assert!((v - 1.0).abs() < 1e-6, "out[{}] = {}, expected 1.0", i, v);
    }
}

#[test]
fn test_dequant_q4_k_known_values() {
    // d=2.0, dmin=0.5, sc=2, m=3 → y = 2*2*q4 - 0.5*3 = 4*q4 - 1.5
    let d_f16: [u8; 2] = [0x00, 0x40];     // 2.0
    let dmin_f16: [u8; 2] = [0x00, 0x38];  // 0.5
    // 所有 sc=2, m=3:
    // j=0..3: scales[j] & 0x3F = 2 → scales[j] = 2
    //          scales[j+4] & 0x3F = 3 → scales[j+4] = 3
    // j=4..7: (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4) = 2
    //          scales[j-4] >> 6 = 0 (since scales[j-4] = 2, 2>>6 = 0)
    //          → scales[j+4] & 0x0F = 2 → scales[j+4] = 2 (but wait, for j=4, j+4=8)
    //          (scales[j+4] >> 4) | ((scales[j] >> 6) << 4) = 3
    //          scales[j] >> 6 = 0 (since scales[j] = 3 for j=4..7, wait no, j=4 means scales[4])
    //          Actually for j=4: scales[j-4] = scales[0] = 2, scales[j] = scales[4] = 3
    //          sc = (scales[8] & 0x0F) | ((scales[0] >> 6) << 4) = (scales[8] & 0xF) | 0
    //          m = (scales[8] >> 4) | ((scales[4] >> 6) << 4) = (scales[8] >> 4) | 0
    //          So scales[8] & 0xF = 2, scales[8] >> 4 = 3 → scales[8] = 2 | (3 << 4) = 0x32 = 50
    let scales: [u8; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 0x32, 0x32, 0x32, 0x32];
    // qs: 所有值 = 5 → qs = 0x55
    let qs: [u8; 128] = [0x55; 128];

    let mut block = Vec::with_capacity(144);
    block.extend_from_slice(&d_f16);
    block.extend_from_slice(&dmin_f16);
    block.extend_from_slice(&scales);
    block.extend_from_slice(&qs);

    let mut out = vec![0.0f32; 256];
    dequant::dequantize_row_q4_k(&block, &mut out);

    // y = 4*5 - 1.5 = 18.5
    let expected = 4.0 * 5.0 - 1.5;
    for (i, &v) in out.iter().enumerate() {
        assert!((v - expected).abs() < 1e-5, "out[{}] = {}, expected {}", i, v, expected);
    }
}

// ============================================================
// Q6_K 反量化：y = d * sc * (q6 - 32)
// ============================================================

#[test]
fn test_dequant_q6_k_synthetic() {
    // d=1.0, 所有 scales=1, 所有 ql=0, qh=0 → q6=0 → y = 1*1*(0-32) = -32
    let d_f16: [u8; 2] = [0x00, 0x3C]; // 1.0
    let ql: [u8; 128] = [0; 128];
    let qh: [u8; 64] = [0; 64];
    let scales: [i8; 16] = [1; 16];

    let mut block = Vec::with_capacity(210);
    block.extend_from_slice(&ql);
    block.extend_from_slice(&qh);
    block.extend_from_slice(bytemuck::cast_slice(&scales));
    block.extend_from_slice(&d_f16);

    let mut out = vec![0.0f32; 256];
    dequant::dequantize_row_q6_k(&block, &mut out);

    for (i, &v) in out.iter().enumerate() {
        assert!((v + 32.0).abs() < 1e-6, "out[{}] = {}, expected -32.0", i, v);
    }
}

#[test]
fn test_dequant_q6_k_known_values() {
    // d=1.0, scales=1
    // 设 q6 = 32 → y = 0. q6 = (ql_low) | ((qh_bits & 3) << 4)
    // q6=32: ql_low=0, qh_bits=2 → (2 & 3) << 4 = 32
    // qh[l] 的 bit 0/1 用于 q1, bit 2/3 用于 q2, bit 4/5 用于 q3, bit 6/7 用于 q4
    // 设 qh[l] = 0b10_10_10_10 = 0xAA → 所有 qh_bits = 2 → q6 = 32 → y = 0
    let d_f16: [u8; 2] = [0x00, 0x3C]; // 1.0
    let ql: [u8; 128] = [0; 128];
    let qh: [u8; 64] = [0xAA; 64];
    let scales: [i8; 16] = [1; 16];

    let mut block = Vec::with_capacity(210);
    block.extend_from_slice(&ql);
    block.extend_from_slice(&qh);
    block.extend_from_slice(bytemuck::cast_slice(&scales));
    block.extend_from_slice(&d_f16);

    let mut out = vec![0.0f32; 256];
    dequant::dequantize_row_q6_k(&block, &mut out);

    for (i, &v) in out.iter().enumerate() {
        assert!(v.abs() < 1e-6, "out[{}] = {}, expected 0.0", i, v);
    }
}

// ============================================================
// Q5_K 反量化：y = d*sc*q5 - min*m, q5 = (qs_low4) | (qh_bit << 4)
// ============================================================

#[test]
fn test_dequant_q5_k_synthetic() {
    // d=1.0, dmin=0.0, sc=1, m=0 → y = q5
    // q5 = (qs & 0xF) | (qh_bit ? 16 : 0)
    // 设 qs = 0x33 (q_low=3), qh bits = 0 → q5 = 3 → y = 3.0
    let d_f16: [u8; 2] = [0x00, 0x3C];     // 1.0
    let dmin_f16: [u8; 2] = [0x00, 0x00];  // 0.0
    let scales: [u8; 12] = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1];
    let qh: [u8; 32] = [0; 32]; // 无高 bit
    let qs: [u8; 128] = [0x33; 128]; // 所有 q_low = 3

    let mut block = Vec::with_capacity(176);
    block.extend_from_slice(&d_f16);
    block.extend_from_slice(&dmin_f16);
    block.extend_from_slice(&scales);
    block.extend_from_slice(&qh);
    block.extend_from_slice(&qs);

    let mut out = vec![0.0f32; 256];
    dequant::dequantize_row_q5_k(&block, &mut out);

    // 偶数位置（低 nibble）: q5 = 3 → y = 3.0
    // 奇数位置（高 nibble）: q5 = 3 → y = 3.0
    for (i, &v) in out.iter().enumerate() {
        assert!((v - 3.0).abs() < 1e-6, "out[{}] = {}, expected 3.0", i, v);
    }
}

// ============================================================
// GGUF 集成测试：真实张量反量化
// ============================================================

#[test]
fn test_dequant_q8_0_from_gguf() {
    let reader = GgufReader::open(MODEL_PATH).expect("open GGUF");
    // blk.0.attn_kv_a_mqa.weight 是 Q8_0 [2048x576]
    let tensor = reader.tensor("blk.0.attn_kv_a_mqa.weight").expect("find tensor");
    assert_eq!(tensor.dtype, moe::GgufDType::Q8_0);

    let data = reader.tensor_data(tensor);
    let n = tensor.nelements() as usize;
    let mut out = vec![0.0f32; n];
    dequant::dequantize_row_q8_0(data, &mut out);

    // 验证：所有值有限，非全零
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_dequant_q4_k_from_gguf() {
    let reader = GgufReader::open(MODEL_PATH).expect("open GGUF");
    // blk.0.ffn_gate.weight 是 Q4_K [2048x10240]
    let tensor = reader.tensor("blk.0.ffn_gate.weight").expect("find tensor");
    assert_eq!(tensor.dtype, moe::GgufDType::Q4K);

    let data = reader.tensor_data(tensor);
    let n = tensor.nelements() as usize;
    let mut out = vec![0.0f32; n];
    dequant::dequantize_row_q4_k(data, &mut out);

    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_dequant_q6_k_from_gguf() {
    let reader = GgufReader::open(MODEL_PATH).expect("open GGUF");
    // output.weight 是 Q6_K [2048x154880]
    let tensor = reader.tensor("output.weight").expect("find tensor");
    assert_eq!(tensor.dtype, moe::GgufDType::Q6K);

    let data = reader.tensor_data(tensor);
    let n = tensor.nelements() as usize;
    let mut out = vec![0.0f32; n];
    dequant::dequantize_row_q6_k(data, &mut out);

    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_dequant_q5_k_from_gguf() {
    let reader = GgufReader::open(MODEL_PATH).expect("open GGUF");
    // blk.1.ffn_gate_exps.weight 是 Q4_K, blk.1.ffn_down_exps.weight 是 Q5_K
    let tensor = reader.tensor("blk.1.ffn_down_exps.weight").expect("find tensor");
    assert_eq!(tensor.dtype, moe::GgufDType::Q5K);

    let data = reader.tensor_data(tensor);
    let n = tensor.nelements() as usize;
    let mut out = vec![0.0f32; n];
    dequant::dequantize_row_q5_k(data, &mut out);

    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}
