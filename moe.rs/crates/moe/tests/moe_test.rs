//! MoE 路由与专家 FFN 的 TDD 测试。
//!
//! 测试策略：
//! 1. 合成测试：验证 sigmoid、top-k 选择、dense FFN 数学正确性
//! 2. 集成测试：真实模型权重单层 MoE 前向，验证输出合理性

use moe::cpu;
use moe::Model;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

// ============================================================
// Sigmoid
// ============================================================

#[test]
fn test_sigmoid_zero() {
    assert!((cpu::sigmoid(0.0) - 0.5).abs() < 1e-6);
}

#[test]
fn test_sigmoid_known() {
    // sigmoid(1.0) ≈ 0.7311
    assert!((cpu::sigmoid(1.0) - 0.731_058_6).abs() < 1e-6);
    // sigmoid(-1.0) ≈ 0.2689
    assert!((cpu::sigmoid(-1.0) - 0.268_941_43).abs() < 1e-6);
}

// ============================================================
// Top-k 选择
// ============================================================

#[test]
fn test_topk_basic() {
    // scores = [0.1, 0.9, 0.3, 0.7], top-2 → indices [1, 3], values [0.9, 0.7]
    let scores = vec![0.1f32, 0.9, 0.3, 0.7];
    let (indices, values) = cpu::topk_select(&scores, 2);
    assert_eq!(indices, vec![1, 3]);
    assert!((values[0] - 0.9).abs() < 1e-6);
    assert!((values[1] - 0.7).abs() < 1e-6);
}

#[test]
fn test_topk_all() {
    // top-k = n → 返回所有，按降序
    let scores = vec![0.3f32, 0.1, 0.5, 0.2];
    let (indices, values) = cpu::topk_select(&scores, 4);
    assert_eq!(indices.len(), 4);
    assert_eq!(values.len(), 4);
    // 降序
    assert!((values[0] - 0.5).abs() < 1e-6);
    assert!((values[1] - 0.3).abs() < 1e-6);
    assert!((values[2] - 0.2).abs() < 1e-6);
    assert!((values[3] - 0.1).abs() < 1e-6);
}

// ============================================================
// Dense FFN（SiLU gated）
// ============================================================

#[test]
fn test_ffn_forward_dense_identity() {
    // 构造简单 dense FFN：gate=I, up=I, down=I
    // out = down(silu(gate(x)) * up(x)) = silu(x) * x
    // 但需要 LayerWeights，太复杂，这里用直接函数测试
    let n = 4usize;
    let w_gate: Vec<f32> = vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ];
    let w_up = w_gate.clone();
    let w_down = w_gate.clone();
    let x = vec![1.0f32, 2.0, 3.0, 4.0];

    let mut gate = vec![0.0f32; n];
    let mut up = vec![0.0f32; n];
    let mut act = vec![0.0f32; n];
    let mut out = vec![0.0f32; n];

    cpu::matmul_f32(&w_gate, &x, n, &mut gate);
    cpu::matmul_f32(&w_up, &x, n, &mut up);
    for i in 0..n {
        act[i] = cpu::silu(gate[i]) * up[i];
    }
    cpu::matmul_f32(&w_down, &act, n, &mut out);

    // out[i] = silu(x[i]) * x[i]
    for i in 0..n {
        let expected = cpu::silu(x[i]) * x[i];
        assert!((out[i] - expected).abs() < 1e-5, "i={}: {} vs {}", i, out[i], expected);
    }
}

// ============================================================
// MoE 单层前向集成测试（真实权重）
// ============================================================

#[test]
fn test_ffn_forward_dense_layer0() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[0]; // dense 层

    let x = vec![0.1f32; hp.embedding_length as usize];
    let out = cpu::ffn_forward_dense(layer, hp, &x).expect("dense ffn forward");

    assert_eq!(out.len(), hp.embedding_length as usize);
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_moe_forward_layer1() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[1]; // MoE 层

    let x = vec![0.1f32; hp.embedding_length as usize];
    let out = cpu::moe_forward(layer, hp, &x).expect("moe forward");

    assert_eq!(out.len(), hp.embedding_length as usize);
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_moe_forward_layer5() {
    // 更深层的 MoE 测试
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[5];

    let x = vec![0.1f32; hp.embedding_length as usize];
    let out = cpu::moe_forward(layer, hp, &x).expect("moe forward");

    assert_eq!(out.len(), hp.embedding_length as usize);
    assert!(out.iter().all(|&v| v.is_finite()));
    assert!(out.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_moe_routing_topk() {
    // 验证路由确实选出了 top-k 个专家
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let layer = &weights.layers[1];

    let x = vec![0.1f32; hp.embedding_length as usize];

    // 获取路由分数
    let scores = cpu::compute_routing_scores(layer, hp, &x).expect("routing");
    assert_eq!(scores.len(), hp.expert_count as usize);

    // 验证分数在 [0, 1] 范围内（sigmoid 输出）
    for &s in &scores {
        assert!((0.0..=1.0).contains(&s), "score out of range: {}", s);
    }

    // top-k 选择
    let (indices, _) = cpu::topk_select(&scores, hp.expert_used_count as usize);
    assert_eq!(indices.len(), hp.expert_used_count as usize);

    // 验证选出的索引在有效范围内
    for &idx in &indices {
        assert!(idx < hp.expert_count as usize);
    }
}
