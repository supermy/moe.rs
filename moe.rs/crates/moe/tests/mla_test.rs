//! MLA 注意力前向 TDD 测试。
//!
//! 测试策略：
//! 1. 合成测试：验证 matmul、RoPE、attention 各组件数学正确性
//! 2. 集成测试：真实模型权重单层 MLA 前向，验证输出合理性

use moe::cpu;
use moe::Model;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

// ============================================================
// F32 矩阵乘法：y = W @ x
// ============================================================

#[test]
fn test_matmul_f32_identity() {
    // W = 单位矩阵 [4, 4], x = [1, 2, 3, 4] → y = x
    let w: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let mut y = vec![0.0f32; 4];
    cpu::matmul_f32(&w, &x, 4, &mut y);
    assert_eq!(y, x);
}

#[test]
fn test_matmul_f32_known() {
    // W = [[1,2],[3,4],[5,6]] [3,2], x = [7, 8] → y = [23, 53, 83]
    let w: Vec<f32> = vec![
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0,
    ];
    let x = vec![7.0, 8.0];
    let mut y = vec![0.0f32; 3];
    cpu::matmul_f32(&w, &x, 2, &mut y);
    assert!((y[0] - 23.0).abs() < 1e-6);
    assert!((y[1] - 53.0).abs() < 1e-6);
    assert!((y[2] - 83.0).abs() < 1e-6);
}

// ============================================================
// RoPE (GPT-J NORM 型，交错对)
// ============================================================

#[test]
fn test_rope_norm_pos0() {
    // pos=0 时 cos=1, sin=0 → 不旋转
    let mut x = vec![1.0f32, 2.0, 3.0, 4.0];
    cpu::rope_norm(&mut x, 0.0, 4, 10000.0);
    assert!((x[0] - 1.0).abs() < 1e-6);
    assert!((x[1] - 2.0).abs() < 1e-6);
    assert!((x[2] - 3.0).abs() < 1e-6);
    assert!((x[3] - 4.0).abs() < 1e-6);
}

#[test]
fn test_rope_norm_known() {
    // dim=4, pos=1, base=10000
    // theta_0 = 1/10000^0 = 1 → cos=cos(1), sin=sin(1)
    // theta_1 = 1/10000^(2/4) = 1/100 → cos=cos(0.01), sin=sin(0.01)
    // 对 (x[0], x[1]) 应用 theta_0，对 (x[2], x[3]) 应用 theta_1
    let mut x = vec![1.0f32, 0.0, 1.0, 0.0];
    cpu::rope_norm(&mut x, 1.0, 4, 10000.0);
    // (1, 0) 旋转 theta_0 → (cos(1), sin(1))
    assert!((x[0] - 1.0f32.cos()).abs() < 1e-5);
    assert!((x[1] - 1.0f32.sin()).abs() < 1e-5);
    // (1, 0) 旋转 theta_1 → (cos(0.01), sin(0.01))
    assert!((x[2] - 0.01f32.cos()).abs() < 1e-5);
    assert!((x[3] - 0.01f32.sin()).abs() < 1e-5);
}

// ============================================================
// Softmax
// ============================================================

#[test]
fn test_softmax_uniform() {
    let mut x = vec![1.0f32; 4];
    cpu::softmax_inplace(&mut x);
    for &v in &x {
        assert!((v - 0.25).abs() < 1e-6);
    }
}

#[test]
fn test_softmax_known() {
    let mut x = vec![0.0f32, 0.0, 0.0];
    cpu::softmax_inplace(&mut x);
    for &v in &x {
        assert!((v - 1.0 / 3.0).abs() < 1e-6);
    }
    assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

// ============================================================
// 反量化权重 + matmul 集成
// ============================================================

#[test]
fn test_dequant_matmul_q8_0() {
    // 构造 Q8_0 权重：1 块, d=1.0, qs=[1,2,...,32]
    // W = [1,2,...,32] shape [32, 1], x = [1,1,...,1] → y = sum(1..32) = 528
    let d_f16: [u8; 2] = [0x00, 0x3C]; // 1.0
    let qs: [i8; 32] = {
        let mut a = [0i8; 32];
        for (i, v) in a.iter_mut().enumerate() {
            *v = (i + 1) as i8;
        }
        a
    };
    let mut weight_data = Vec::with_capacity(34);
    weight_data.extend_from_slice(&d_f16);
    weight_data.extend_from_slice(bytemuck::cast_slice(&qs));

    let weight = moe::WeightRef {
        data: &weight_data,
        dtype: moe::GgufDType::Q8_0,
        n_dims: 2,
        dims: [32, 1, 0, 0],
    };

    let x = vec![1.0f32; 32];
    let mut y = vec![0.0f32; 1];
    cpu::matmul_quant(&weight, 32, 1, &x, &mut y);
    assert!((y[0] - 528.0).abs() < 1e-4);
}

// ============================================================
// MLA 单层前向集成测试（真实权重）
// ============================================================

#[test]
fn test_mla_forward_layer0() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[0];

    // 构造输入：embedding 维度 2048，全 0.1
    let x = vec![0.1f32; hp.embedding_length as usize];

    // KV cache：单 token，pos=0，attend to 1 token（当前 token）
    let mut kv_cache = vec![0.0f32; (hp.kv_lora_rank + hp.rope_dimension_count) as usize];

    let out = cpu::mla_forward(layer, hp, &x, &mut kv_cache, 1, 0).expect("mla forward");

    // 验证输出维度
    assert_eq!(out.len(), hp.embedding_length as usize);

    // 验证输出有限且非全零
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));

    // 验证 KV cache 已写入（非全零）
    assert!(kv_cache.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_mla_forward_layer1() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[1]; // MoE 层

    let x = vec![0.1f32; hp.embedding_length as usize];
    let mut kv_cache = vec![0.0f32; (hp.kv_lora_rank + hp.rope_dimension_count) as usize];

    let out = cpu::mla_forward(layer, hp, &x, &mut kv_cache, 1, 0).expect("mla forward");

    assert_eq!(out.len(), hp.embedding_length as usize);
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_mla_forward_two_tokens() {
    // 验证两 token 序列的注意力：第二 token 应 attend 到第一 token
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[0];

    let x0 = vec![0.1f32; hp.embedding_length as usize];
    let x1 = vec![0.2f32; hp.embedding_length as usize];
    let mut kv_cache = vec![0.0f32; 2 * (hp.kv_lora_rank + hp.rope_dimension_count) as usize];

    // token 0
    let _out0 = cpu::mla_forward(layer, hp, &x0, &mut kv_cache, 1, 0).expect("mla forward t0");
    // token 1，attend to 2 个 KV
    let out1 = cpu::mla_forward(layer, hp, &x1, &mut kv_cache, 2, 1).expect("mla forward t1");

    assert_eq!(out1.len(), hp.embedding_length as usize);
    assert!(out1.iter().all(|&v| v.is_finite()));
    assert!(out1.iter().any(|&v| v.abs() > 1e-6));
}
