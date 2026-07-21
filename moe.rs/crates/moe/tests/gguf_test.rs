//! GGUF 元数据解析与张量定位测试。
//!
//! 使用真实模型文件验证骨架的正确性。

use moe::{GgufReader, Model};

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

#[test]
fn test_gguf_open_and_metadata() {
    let reader = GgufReader::open(MODEL_PATH).expect("failed to open GGUF");

    let arch = reader
        .kv
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .expect("missing architecture");
    assert_eq!(arch, "deepseek2");

    assert_eq!(reader.tensors.len(), 844);
}

#[test]
fn test_model_load_hparams() {
    let model = Model::load(MODEL_PATH).expect("failed to load model");

    assert_eq!(model.hparams.block_count, 47);
    assert_eq!(model.hparams.embedding_length, 2048);
    assert_eq!(model.hparams.vocab_size, 154880);
    assert_eq!(model.hparams.expert_count, 64);
    assert_eq!(model.hparams.expert_used_count, 4);
    assert_eq!(model.hparams.expert_shared_count, 1);
    assert_eq!(model.hparams.q_lora_rank, 768);
    assert_eq!(model.hparams.kv_lora_rank, 512);
    assert_eq!(model.hparams.key_length_mla, 256);
    assert_eq!(model.hparams.rope_dimension_count, 64);
    assert_eq!(model.hparams.leading_dense_block_count, 1);
}

#[test]
fn test_tensor_lookup() {
    let model = Model::load(MODEL_PATH).expect("failed to load model");

    assert!(model.reader.tensor("token_embd.weight").is_some());
    assert!(model.reader.tensor("output.weight").is_some());
    assert!(model.reader.tensor("output_norm.weight").is_some());
    assert!(model.reader.tensor("blk.0.attn_q_a.weight").is_some());
    assert!(model.reader.tensor("blk.0.ffn_gate.weight").is_some());
    assert!(model.reader.tensor("blk.1.ffn_gate_inp.weight").is_some());
    assert!(model.reader.tensor("blk.1.ffn_gate_exps.weight").is_some());
    assert!(model.reader.tensor("blk.1.ffn_gate_shexp.weight").is_some());
}
