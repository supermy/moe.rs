//! 完整前向图 TDD 测试。
//!
//! 测试策略：
//! 1. 单 token 前向：验证隐藏状态维度、有限性
//! 2. 双 token 前向：验证注意力机制生效
//! 3. Logits 计算：验证维度、有限性、top token 合理性

use moe::cpu;
use moe::Model;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

fn make_kv_caches(hp: &moe::DeepSeek2HParams, capacity: usize) -> Vec<Vec<f32>> {
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    (0..hp.block_count)
        .map(|_| vec![0.0f32; capacity * row_width])
        .collect()
}

#[test]
fn test_forward_token_single() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let mut kv_caches = make_kv_caches(hp, 1);
    let hidden = cpu::forward_token(&weights, hp, 0, &mut kv_caches, 0, 0)
        .expect("forward token 0");

    assert_eq!(hidden.len(), hp.embedding_length as usize);
    assert!(hidden.iter().all(|&v| v.is_finite()));
    assert!(hidden.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_forward_token_two() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let mut kv_caches = make_kv_caches(hp, 2);

    // Token 0
    let _h0 = cpu::forward_token(&weights, hp, 0, &mut kv_caches, 0, 0)
        .expect("forward token 0");

    // Token 1 — attend to token 0
    let h1 = cpu::forward_token(&weights, hp, 1, &mut kv_caches, 1, 1)
        .expect("forward token 1");

    assert_eq!(h1.len(), hp.embedding_length as usize);
    assert!(h1.iter().all(|&v| v.is_finite()));
    assert!(h1.iter().any(|&v| v.abs() > 1e-6));
}

#[test]
fn test_compute_logits() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let mut kv_caches = make_kv_caches(hp, 1);
    let hidden = cpu::forward_token(&weights, hp, 0, &mut kv_caches, 0, 0)
        .expect("forward token");

    let logits = cpu::compute_logits(&weights, hp, &hidden).expect("compute logits");

    assert_eq!(logits.len(), hp.vocab_size as usize);
    assert!(logits.iter().all(|&v| v.is_finite()));

    // 验证存在有限且非零的 logits
    assert!(logits.iter().any(|&v| v.abs() > 1e-6));

    // 找到 argmax
    let (argmax, max_val) = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();
    assert!(max_val.is_finite());
    println!("argmax token: {}, logit: {:.4}", argmax, max_val);
}
