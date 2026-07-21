//! Step 5: 与 llama-cli 基准的 token 级一致性验证。
//!
//! 基准命令:
//! llama-cli -m GLM-4.7-Flash-UD-Q4_K_XL.gguf -p "明月何曾是两乡" \
//!   --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 --ctx-size 16384 -st
//!
//! Prompt token IDs (chat template: [gMASK]<sop><|user|>...<|assistant|><think>):
//!   [154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841]
//!
//! 期望生成的前 5 个 token（来自 llama-cli -v）:
//!   [16('1'), 13('.'), 220(' '), 3070(' **'), 99158('分析')]

use moe::cpu;
use moe::{Model, Sampler};

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

/// Prompt token IDs（chat template 格式）。
const PROMPT_TOKENS: &[u32] = &[
    154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
];

/// llama-cli 基准生成的前 5 个 token。
const EXPECTED_TOKENS: &[u32] = &[16, 13, 220, 3070, 99158];

fn make_kv_caches(hp: &moe::DeepSeek2HParams, capacity: usize) -> Vec<Vec<f32>> {
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    (0..hp.block_count)
        .map(|_| vec![0.0f32; capacity * row_width])
        .collect()
}

/// 预填充 prompt 并生成 n_gen 个 token，返回生成的 token IDs。
fn generate(prompt: &[u32], n_gen: usize, sampler: &Sampler) -> Vec<u32> {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let total_len = prompt.len() + n_gen;
    let mut kv_caches = make_kv_caches(hp, total_len);
    let mut rng = sampler.new_rng();

    let mut generated = Vec::with_capacity(n_gen);

    // --- Prefill ---
    let mut last_hidden = Vec::new();
    for (i, &token_id) in prompt.iter().enumerate() {
        last_hidden = cpu::forward_token(&weights, hp, token_id, &mut kv_caches, i, i)
            .expect("forward prefill token");
    }

    // --- Generate ---
    for step in 0..n_gen {
        let logits = cpu::compute_logits(&weights, hp, &last_hidden).expect("compute logits");
        let next_token = sampler.sample_with_rng(&logits, &mut rng);
        generated.push(next_token);

        if step + 1 < n_gen {
            let pos = prompt.len() + step;
            last_hidden = cpu::forward_token(
                &weights,
                hp,
                next_token,
                &mut kv_caches,
                pos,
                pos,
            )
            .expect("forward generate token");
        }
    }

    generated
}

#[test]
fn test_debug_tensor_dims() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let reader = &model.reader;

    // 打印关键张量的 dims 和 dtype
    let names = [
        "token_embd.weight",
        "output_norm.weight",
        "output.weight",
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_a.weight",
        "blk.0.attn_q_a_norm.weight",
        "blk.0.attn_q_b.weight",
        "blk.0.attn_kv_a_mqa.weight",
        "blk.0.attn_kv_a_norm.weight",
        "blk.0.attn_k_b.weight",
        "blk.0.attn_v_b.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.exp_probs_b.bias",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight",
        "blk.1.ffn_down.weight",
    ];
    for name in &names {
        if let Some(t) = reader.tensor(name) {
            let dims: Vec<u64> = t.dims[..t.n_dims as usize].to_vec();
            println!("{:>40} dims={:?} dtype={:?}", name, dims, t.dtype);
        } else {
            println!("{:>40} MISSING", name);
        }
    }
}

#[test]
fn test_debug_forward_trace() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let reader = &model.reader;

    let n_embd = hp.embedding_length as usize;
    let n_layers = hp.block_count as usize;
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;

    // 用第一个 prompt token 做单步前向，打印各阶段范数
    let token_id = PROMPT_TOKENS[0];
    let mut kv_caches: Vec<Vec<f32>> = (0..n_layers).map(|_| vec![0.0f32; row_width]).collect();

    // 1. Embedding
    let embd_row = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);
    let embd_norm: f32 = embd_row.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("embedding token {} norm: {:.6}", token_id, embd_norm);

    // 手动逐层前向，打印每层后的范数
    let mut h = embd_row.to_vec();
    for (i, layer) in weights.layers.iter().enumerate().take(n_layers.min(3)) {
        let attn_norm_ref = layer.attn_norm.as_ref().expect("attn_norm");
        let attn_norm_w = cpu::read_f32_weight(attn_norm_ref);
        let mut normed = h.clone();
        cpu::rms_norm_inplace(&mut normed, &attn_norm_w, hp.rms_epsilon);
        let norm_after_attn_norm: f32 = normed.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {} after attn_norm norm: {:.6}", i, norm_after_attn_norm);

        let attn_out = cpu::mla_forward(layer, hp, &normed, &mut kv_caches[i], 1, 0)
            .expect("mla_forward");
        let attn_out_norm: f32 = attn_out.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {} attn_out norm: {:.6}", i, attn_out_norm);

        for j in 0..n_embd {
            h[j] += attn_out[j];
        }
        let h_after_attn: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {} h after attn residual norm: {:.6}", i, h_after_attn);

        let ffn_norm_ref = layer.ffn_norm.as_ref().expect("ffn_norm");
        let ffn_norm_w = cpu::read_f32_weight(ffn_norm_ref);
        let mut normed = h.clone();
        cpu::rms_norm_inplace(&mut normed, &ffn_norm_w, hp.rms_epsilon);

        let ffn_out = if hp.is_dense_layer(i as u32) {
            cpu::ffn_forward_dense(layer, hp, &normed).expect("ffn_dense")
        } else {
            cpu::moe_forward(layer, hp, &normed).expect("moe")
        };
        let ffn_out_norm: f32 = ffn_out.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {} ffn_out norm: {:.6}", i, ffn_out_norm);

        for j in 0..n_embd {
            h[j] += ffn_out[j];
        }
        let h_after_ffn: f32 = h.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!("layer {} h after ffn residual norm: {:.6}", i, h_after_ffn);
    }

    // 打印 output weight 是否存在
    let _ = reader;
    println!("output.weight exists: {}", weights.output.is_some());
}

#[test]
fn test_greedy_first_token() {
    // 贪婪解码（temp=0）验证前向正确性
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let mut kv_caches = make_kv_caches(hp, PROMPT_TOKENS.len() + 1);

    // Prefill
    let mut hidden = Vec::new();
    for (i, &token_id) in PROMPT_TOKENS.iter().enumerate() {
        hidden = cpu::forward_token(&weights, hp, token_id, &mut kv_caches, i, i)
            .expect("forward prefill");
    }

    let logits = cpu::compute_logits(&weights, hp, &hidden).expect("compute logits");

    // argmax
    let (argmax_id, argmax_val) = logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();
    println!("greedy argmax: token {} (logit {:.4})", argmax_id, argmax_val);

    assert!(argmax_val.is_finite());
    // 贪婪结果不一定等于采样结果，但应是合理 token
    assert!(argmax_id < hp.vocab_size as usize);
}

#[test]
fn test_token_level_match() {
    let sampler = Sampler {
        temp: 0.7,
        top_p: 0.95,
        min_p: 0.01,
        top_k: 40,
        repeat_penalty: 1.0,
        seed: 3407,
    };

    let generated = generate(PROMPT_TOKENS, EXPECTED_TOKENS.len(), &sampler);

    println!("generated tokens: {:?}", generated);
    println!("expected tokens:  {:?}", EXPECTED_TOKENS);

    assert_eq!(generated.len(), EXPECTED_TOKENS.len());
    for (i, (got, want)) in generated.iter().zip(EXPECTED_TOKENS.iter()).enumerate() {
        assert_eq!(got, want, "token mismatch at position {}", i);
    }
}
