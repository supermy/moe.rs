//! GPU/CPU 逐 matmul 对比测试。
//!
//! 对比 hybrid forward 中每个 matmul 的 GPU 和 CPU 结果。

#![cfg(feature = "cuda")]

use moe::cpu;
use moe::gpu::{FitConfig, GpuModel};
use moe::dequant;
use moe::{Model, GgufDType};

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

/// 对比单个 matmul 的 GPU 和 CPU 结果
fn compare_matmul(name: &str, gpu_model: &GpuModel, weight: &moe::WeightRef, n_in: usize, x: &[f32], y_len: usize) {
    // CPU
    let mut cpu_y = vec![0.0f32; y_len];
    cpu::matmul_quant_direct_par(weight, x, n_in, &mut cpu_y);

    // GPU (if supported)
    let gpu_dtype = match weight.dtype {
        GgufDType::Q4K => Some(moe_cuda::GpuDType::Q4K),
        GgufDType::Q5K => Some(moe_cuda::GpuDType::Q5K),
        GgufDType::Q6K => Some(moe_cuda::GpuDType::Q6K),
        GgufDType::Q8_0 => Some(moe_cuda::GpuDType::Q8_0),
        _ => None,
    };

    if let Some(gdtype) = gpu_dtype {
        let (block_size, _) = dequant::block_info(weight.dtype);
        let n_blocks = n_in / block_size;
        let n_rows = weight.nelements() / n_in;

        match moe_cuda::GpuQuantWeight::new(weight.data, n_rows, n_blocks, gdtype) {
            Ok(gw) => {
                let mut gpu_y = vec![0.0f32; y_len];
                match gpu_model.gpu_matmul(&gw, x, &mut gpu_y) {
                    Ok(_) => {
                        let mut max_diff = 0.0f32;
                        let mut max_rel = 0.0f32;
                        let mut diff_idx = 0;
                        for j in 0..y_len {
                            let d = (cpu_y[j] - gpu_y[j]).abs();
                            let denom = cpu_y[j].abs().max(1e-6);
                            let rel = d / denom;
                            if d > max_diff { max_diff = d; diff_idx = j; }
                            if rel > max_rel { max_rel = rel; }
                        }
                        eprintln!("  [{}] max_abs_diff={:.6} max_rel={:.6} at idx={} (cpu={:.4} gpu={:.4})",
                            name, max_diff, max_rel, diff_idx, cpu_y[diff_idx], gpu_y[diff_idx]);
                    }
                    Err(e) => eprintln!("  [{}] GPU matmul failed: {}", name, e),
                }
            }
            Err(e) => eprintln!("  [{}] GPU upload failed: {}", name, e),
        }
    } else {
        eprintln!("  [{}] unsupported dtype: {:?}", name, weight.dtype);
    }
}

#[test]
fn test_per_matmul_comparison_layer4() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig::default()).expect("GPU init");

    let n_embd = hp.embedding_length as usize;
    let n_head = hp.head_count as usize;
    let q_lora = hp.q_lora_rank as usize;
    let kv_lora = hp.kv_lora_rank as usize;
    let rope_dim = hp.rope_dimension_count as usize;
    let head_dim_mla = hp.key_length_mla as usize;
    let v_dim = hp.value_length_mla as usize;
    let n_ff_exp = hp.expert_ffn_length as usize;
    let n_expert = hp.expert_count as usize;

    let layer = &weights.layers[4]; // First GPU layer

    eprintln!("=== Layer 4 per-matmul comparison ===");
    eprintln!("n_embd={} q_lora={} kv_lora={} rope_dim={} head_dim_mla={} v_dim={} n_ff_exp={} n_expert={}",
        n_embd, q_lora, kv_lora, rope_dim, head_dim_mla, v_dim, n_ff_exp, n_expert);

    // --- 2D weights with n_in = n_embd ---
    let x_embd: Vec<f32> = (0..n_embd).map(|i| (i as f32) * 0.01).collect();

    // attn_q_a: [q_lora, n_embd] — n_in=n_embd, y_len=q_lora
    if let Some(ref w) = layer.attn_q_a {
        compare_matmul("attn_q_a", &gpu_model, w, n_embd, &x_embd, q_lora);
    }

    // attn_kv_a_mqa: [kv_lora+rope_dim, n_embd] — n_in=n_embd, y_len=kv_lora+rope_dim
    if let Some(ref w) = layer.attn_kv_a_mqa {
        compare_matmul("attn_kv_a_mqa", &gpu_model, w, n_embd, &x_embd, kv_lora + rope_dim);
    }

    // ffn_gate_shexp: [n_ff_exp, n_embd]
    if let Some(ref w) = layer.ffn_gate_shexp {
        compare_matmul("ffn_gate_shexp", &gpu_model, w, n_embd, &x_embd, n_ff_exp);
    }

    // ffn_up_shexp: [n_ff_exp, n_embd]
    if let Some(ref w) = layer.ffn_up_shexp {
        compare_matmul("ffn_up_shexp", &gpu_model, w, n_embd, &x_embd, n_ff_exp);
    }

    // ffn_gate_inp: [n_expert, n_embd]
    if let Some(ref w) = layer.ffn_gate_inp {
        compare_matmul("ffn_gate_inp", &gpu_model, w, n_embd, &x_embd, n_expert);
    }

    // --- 2D weights with different n_in ---
    // attn_q_b: 3D [head_dim_mla, q_lora, n_head] → treated as 2D [n_head*head_dim_mla, q_lora]
    // n_in=q_lora, y_len=n_head*head_dim_mla
    if let Some(ref w) = layer.attn_q_b {
        let x_qlora: Vec<f32> = (0..q_lora).map(|i| (i as f32) * 0.01).collect();
        compare_matmul("attn_q_b", &gpu_model, w, q_lora, &x_qlora, n_head * head_dim_mla);
    }

    // attn_output: [n_embd, n_head*v_dim] — n_in=n_head*v_dim, y_len=n_embd
    if let Some(ref w) = layer.attn_output {
        let x_hv: Vec<f32> = (0..n_head * v_dim).map(|i| (i as f32) * 0.01).collect();
        compare_matmul("attn_output", &gpu_model, w, n_head * v_dim, &x_hv, n_embd);
    }

    // ffn_down_shexp: [n_embd, n_ff_exp] — n_in=n_ff_exp, y_len=n_embd
    if let Some(ref w) = layer.ffn_down_shexp {
        let x_ffexp: Vec<f32> = (0..n_ff_exp).map(|i| (i as f32) * 0.01).collect();
        compare_matmul("ffn_down_shexp", &gpu_model, w, n_ff_exp, &x_ffexp, n_embd);
    }

    // --- 3D per-head weights ---
    // attn_k_b: [nope_dim, kv_lora, n_head] → per head [kv_lora, nope_dim]
    // attn_v_b: [v_dim, kv_lora, n_head] → per head [v_dim, kv_lora]
    if let Some(ref wk_b) = layer.attn_k_b {
        let nope_dim = head_dim_mla - rope_dim;
        let x_nope: Vec<f32> = (0..nope_dim).map(|i| (i as f32) * 0.01).collect();
        for h in 0..n_head.min(4) { // Test first 4 heads
            let head_data = cpu::head_raw_data(wk_b, h);
            let mut cpu_y = vec![0.0f32; kv_lora];
            cpu::matmul_quant_data_par(head_data, wk_b.dtype, &x_nope, nope_dim, &mut cpu_y);

            // GPU: upload single head
            let gpu_dtype = match wk_b.dtype {
                GgufDType::Q8_0 => Some(moe_cuda::GpuDType::Q8_0),
                _ => None,
            };
            if let Some(gdtype) = gpu_dtype {
                let (block_size, _) = dequant::block_info(wk_b.dtype);
                let n_blocks = nope_dim / block_size;
                match moe_cuda::GpuQuantWeight::new(head_data, kv_lora, n_blocks, gdtype) {
                    Ok(gw) => {
                        let mut gpu_y = vec![0.0f32; kv_lora];
                        match gpu_model.gpu_matmul(&gw, &x_nope, &mut gpu_y) {
                            Ok(_) => {
                                let mut max_diff = 0.0f32;
                                let mut diff_idx = 0;
                                for j in 0..kv_lora {
                                    let d = (cpu_y[j] - gpu_y[j]).abs();
                                    if d > max_diff { max_diff = d; diff_idx = j; }
                                }
                                eprintln!("  [attn_k_b head={}] max_abs_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
                                    h, max_diff, diff_idx, cpu_y[diff_idx], gpu_y[diff_idx]);
                            }
                            Err(e) => eprintln!("  [attn_k_b head={}] GPU matmul failed: {}", h, e),
                        }
                    }
                    Err(e) => eprintln!("  [attn_k_b head={}] GPU upload failed: {}", h, e),
                }
            }
        }
    }

    if let Some(ref wv_b) = layer.attn_v_b {
        let x_kvl: Vec<f32> = (0..kv_lora).map(|i| (i as f32) * 0.01).collect();
        for h in 0..n_head.min(4) {
            let head_data = cpu::head_raw_data(wv_b, h);
            let mut cpu_y = vec![0.0f32; v_dim];
            cpu::matmul_quant_data_par(head_data, wv_b.dtype, &x_kvl, kv_lora, &mut cpu_y);

            let gpu_dtype = match wv_b.dtype {
                GgufDType::Q8_0 => Some(moe_cuda::GpuDType::Q8_0),
                _ => None,
            };
            if let Some(gdtype) = gpu_dtype {
                let (block_size, _) = dequant::block_info(wv_b.dtype);
                let n_blocks = kv_lora / block_size;
                match moe_cuda::GpuQuantWeight::new(head_data, v_dim, n_blocks, gdtype) {
                    Ok(gw) => {
                        let mut gpu_y = vec![0.0f32; v_dim];
                        match gpu_model.gpu_matmul(&gw, &x_kvl, &mut gpu_y) {
                            Ok(_) => {
                                let mut max_diff = 0.0f32;
                                let mut diff_idx = 0;
                                for j in 0..v_dim {
                                    let d = (cpu_y[j] - gpu_y[j]).abs();
                                    if d > max_diff { max_diff = d; diff_idx = j; }
                                }
                                eprintln!("  [attn_v_b head={}] max_abs_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
                                    h, max_diff, diff_idx, cpu_y[diff_idx], gpu_y[diff_idx]);
                            }
                            Err(e) => eprintln!("  [attn_v_b head={}] GPU matmul failed: {}", h, e),
                        }
                    }
                    Err(e) => eprintln!("  [attn_v_b head={}] GPU upload failed: {}", h, e),
                }
            }
        }
    }
}
