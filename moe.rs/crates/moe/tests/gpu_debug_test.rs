//! GPU hybrid forward 调试测试。

#![cfg(feature = "cuda")]

use moe::cpu;
use moe::gpu::{FitConfig, GpuModel, forward_token_hybrid};
use moe::Model;

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

#[test]
fn test_gpu_attn_q_a_matmul_with_preallocated_bufs() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig::default()).expect("create GpuModel");

    // 使用最后一个层（确保在 GPU 上）
    let last_layer = hp.block_count as usize - 1;
    let layer = &weights.layers[last_layer];
    let gpu_layer = &gpu_model.layers[last_layer];

    let n_embd = hp.embedding_length as usize;
    let x: Vec<f32> = (0..n_embd).map(|i| (i as f32) * 0.001).collect();

    // CPU 参考
    let wq_a = layer.attn_q_a.as_ref().expect("attn_q_a");
    let q_lora = hp.q_lora_rank as usize;
    let mut cpu_y = vec![0.0f32; q_lora];
    cpu::matmul_quant_direct_par(wq_a, &x, n_embd, &mut cpu_y);

    // GPU with pre-allocated buffers
    if let Some(ref gw) = gpu_layer.attn_q_a {
        let mut gpu_y = vec![0.0f32; q_lora];
        let result = gpu_model.gpu_matmul(gw, &x, &mut gpu_y);
        eprintln!("[test] GPU matmul result: {:?}", result);
        eprintln!("[test] GPU y[0..5]: {:?}", &gpu_y[0..5.min(gpu_y.len())]);
        eprintln!("[test] CPU y[0..5]: {:?}", &cpu_y[0..5.min(cpu_y.len())]);
        let has_nan = gpu_y.iter().any(|&v| v.is_nan());
        eprintln!("[test] GPU has_nan: {}", has_nan);

        // Also test with dot_batch (allocates own buffers)
        let mut gpu_y2 = vec![0.0f32; q_lora];
        let result2 = gw.dot_batch(&x, &mut gpu_y2);
        eprintln!("[test] dot_batch result: {:?}", result2);
        eprintln!("[test] dot_batch y[0..5]: {:?}", &gpu_y2[0..5.min(gpu_y2.len())]);
    } else {
        eprintln!("[test] attn_q_a NOT on GPU for layer {}", last_layer);
    }
}

#[test]
fn test_full_hybrid_forward_first_token() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig::default()).expect("create GpuModel");

    let n_embd = hp.embedding_length as usize;
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    let mut kv_caches: Vec<Vec<f32>> = (0..hp.block_count as usize)
        .map(|_| vec![0.0f32; 100 * row_width])
        .collect();

    // 逐层测试，找到 NaN 出现的层
    let token_id: u32 = 154822;
    let x = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);

    for (i, layer) in weights.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();

        let _has_nan_before = x.iter().any(|&v| v.is_nan());

        // 手动执行 attention + FFN
        // Attention
        let n_head = hp.head_count as usize;
        let q_lora = hp.q_lora_rank as usize;
        let kv_lora = hp.kv_lora_rank as usize;
        let rope_dim = hp.rope_dimension_count as usize;
        let head_dim_mla = hp.key_length_mla as usize;
        let _nope_dim = head_dim_mla - rope_dim;
        let _v_dim = hp.value_length_mla as usize;
        let eps = hp.rms_epsilon;

        // RMSNorm
        let mut x_normed = x.clone();
        cpu::rms_norm_inplace(&mut x_normed, &gpu_layer.attn_norm, eps);

        // Q 压缩
        let mut q_a = vec![0.0f32; q_lora];
        if let Some(ref gw) = gpu_layer.attn_q_a {
            gpu_model.gpu_matmul(gw, &x_normed, &mut q_a).unwrap();
        } else if let Some(ref w) = layer.attn_q_a {
            cpu::matmul_quant_direct_par(w, &x_normed, n_embd, &mut q_a);
        }
        let q_a_nan = q_a.iter().any(|&v| v.is_nan());

        cpu::rms_norm_inplace(&mut q_a, &gpu_layer.attn_q_a_norm, eps);

        // Q 解压
        let mut q = vec![0.0f32; n_head * head_dim_mla];
        if let Some(ref gw) = gpu_layer.attn_q_b {
            match gpu_model.gpu_matmul(gw, &q_a, &mut q) {
                Ok(_) => {}
                Err(e) => { eprintln!("[test] Layer {} Q解压失败: {}", i, e); }
            }
        } else if let Some(ref w) = layer.attn_q_b {
            cpu::matmul_quant_direct_par(w, &q_a, q_lora, &mut q);
        }
        let q_nan = q.iter().any(|&v| v.is_nan());

        // KV 压缩
        let mut kv_pe = vec![0.0f32; kv_lora + rope_dim];
        if let Some(ref gw) = gpu_layer.attn_kv_a_mqa {
            gpu_model.gpu_matmul(gw, &x_normed, &mut kv_pe).unwrap();
        } else if let Some(ref w) = layer.attn_kv_a_mqa {
            cpu::matmul_quant_direct_par(w, &x_normed, n_embd, &mut kv_pe);
        }

        if q_a_nan || q_nan {
            eprintln!("[test] Layer {} Q: q_a_nan={} q_nan={} on_gpu={} k_b_heads={} v_b_heads={}",
                i, q_a_nan, q_nan, on_gpu,
                gpu_layer.attn_k_b_heads.len(), gpu_layer.attn_v_b_heads.len());
        }

        // 完成该层（用完整 forward）
        let result = forward_token_hybrid(&weights, hp, &gpu_model, if i == 0 { token_id } else { 0 }, &mut kv_caches, 1, i);
        if let Err(e) = result {
            eprintln!("[test] Layer {} forward failed: {}", i, e);
            break;
        }
    }
}
