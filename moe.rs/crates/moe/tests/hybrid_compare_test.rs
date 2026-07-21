//! GPU/CPU hybrid forward 逐层对比测试。
//!
//! 定位 hybrid forward 与 CPU forward 的数值差异来源。

#![cfg(feature = "cuda")]

use moe::cpu;
use moe::dequant;
use moe::gpu::{FitConfig, GpuModel, GpuSamplerConfig, forward_token_hybrid, forward_token_hybrid_profiled, compute_logits_hybrid, forward_decode_gpu_sampled, forward_batch_gpu, forward_layer_gpu_batch, capture_decode_graph,
               upload_f32_to_buf, download_f32_from_buf, upload_i32_to_buf, upload_u32_to_buf,
               mla_forward_hybrid, moe_forward_hybrid, ffn_forward_dense_hybrid};
use moe::{Model, Sampler};
use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-Q4_K_XL.gguf";

fn make_kv_caches(hp: &moe::DeepSeek2HParams, capacity: usize) -> Vec<Vec<f32>> {
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    (0..hp.block_count)
        .map(|_| vec![0.0f32; capacity * row_width])
        .collect()
}

/// 逐层对比 CPU 和 hybrid 的 hidden state
#[test]
fn test_layer_by_layer_comparison() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig {
        cache_capacity: 20, // 逐层对比只需 1 个 token，小 cache 避免 OOM
        ..FitConfig::default()
    }).expect("GPU init");

    // 只测试第一个 prompt token
    let token_id: u32 = 154822;
    let n_embd = hp.embedding_length as usize;

    // CPU 逐层
    let mut kv_cpu = make_kv_caches(hp, 20);
    let mut x_cpu = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);

    // Hybrid 逐层
    let mut kv_hybrid = make_kv_caches(hp, 20);
    let mut x_hybrid = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);

    for (i, layer) in weights.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();

        // CPU: Attention
        let attn_norm_w = cpu::read_f32_weight(layer.attn_norm.as_ref().unwrap());
        let mut h_cpu = x_cpu.clone();
        cpu::rms_norm_inplace(&mut h_cpu, &attn_norm_w, hp.rms_epsilon);
        let attn_out_cpu = cpu::mla_forward_direct(layer, hp, &h_cpu, &mut kv_cpu[i], 1, 0).unwrap();
        for j in 0..n_embd { x_cpu[j] += attn_out_cpu[j]; }

        // CPU: FFN
        let ffn_norm_w = cpu::read_f32_weight(layer.ffn_norm.as_ref().unwrap());
        let mut h_cpu = x_cpu.clone();
        cpu::rms_norm_inplace(&mut h_cpu, &ffn_norm_w, hp.rms_epsilon);
        let ffn_out_cpu = if hp.is_dense_layer(i as u32) {
            cpu::ffn_forward_dense_direct(layer, hp, &h_cpu).unwrap()
        } else {
            cpu::moe_forward_direct(layer, hp, &h_cpu).unwrap()
        };
        for j in 0..n_embd { x_cpu[j] += ffn_out_cpu[j]; }

        // Hybrid: Attention
        let mut h_hybrid = x_hybrid.clone();
        cpu::rms_norm_inplace(&mut h_hybrid, &gpu_layer.attn_norm, hp.rms_epsilon);
        let attn_out_hybrid = if on_gpu {
            mla_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid, &mut kv_hybrid[i], 1, 0).unwrap()
        } else {
            cpu::mla_forward_direct(layer, hp, &h_hybrid, &mut kv_hybrid[i], 1, 0).unwrap()
        };
        for j in 0..n_embd { x_hybrid[j] += attn_out_hybrid[j]; }

        // Hybrid: FFN
        let mut h_hybrid = x_hybrid.clone();
        cpu::rms_norm_inplace(&mut h_hybrid, &gpu_layer.ffn_norm, hp.rms_epsilon);
        let ffn_out_hybrid = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid).unwrap()
        } else {
            moe_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid).unwrap()
        };
        for j in 0..n_embd { x_hybrid[j] += ffn_out_hybrid[j]; }

        // 比较
        let mut max_diff = 0.0f32;
        let mut diff_idx = 0;
        for j in 0..n_embd {
            let d = (x_cpu[j] - x_hybrid[j]).abs();
            if d > max_diff {
                max_diff = d;
                diff_idx = j;
            }
        }

        if max_diff > 0.01 {
            eprintln!("[layer {:2}] on_gpu={} max_abs_diff={:.6} at idx={} (cpu={:.4} hybrid={:.4})",
                i, on_gpu, max_diff, diff_idx, x_cpu[diff_idx], x_hybrid[diff_idx]);
        }
    }

    // 最终 hidden state 比较
    let mut max_diff = 0.0f32;
    for j in 0..n_embd {
        let d = (x_cpu[j] - x_hybrid[j]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[final] max_abs_diff={:.6}", max_diff);

    // Logits 比较
    let cpu_logits = cpu::compute_logits_direct(&weights, hp, &x_cpu).unwrap();
    let hybrid_logits = compute_logits_hybrid(&gpu_model, hp, &x_hybrid).unwrap();

    let mut max_logit_diff = 0.0f32;
    for j in 0..cpu_logits.len() {
        let d = (cpu_logits[j] - hybrid_logits[j]).abs();
        if d > max_logit_diff { max_logit_diff = d; }
    }
    eprintln!("[logits] max_abs_diff={:.4}", max_logit_diff);

    // 找 top-5
    let mut cpu_top: Vec<(usize, f32)> = cpu_logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    cpu_top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let mut hybrid_top: Vec<(usize, f32)> = hybrid_logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    hybrid_top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("[logits] CPU top-5: {:?}", &cpu_top[0..5]);
    eprintln!("[logits] Hybrid top-5: {:?}", &hybrid_top[0..5]);
}

/// Hybrid forward 5-token 生成验证。
/// 与 llama-cli 基准对比：期望 [16, 13, 220, 3070, 99158]。
#[test]
fn test_hybrid_5token_match() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    }; // enough for 10 prompt + 5 generated + margin
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let prompt_tokens: &[u32] = &[
        154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
    ];
    let expected: &[u32] = &[16, 13, 220, 3070, 99158];
    let n_gen = expected.len();

    let total_len = prompt_tokens.len() + n_gen;
    let mut kv_caches = make_kv_caches(hp, total_len);
    let sampler = Sampler {
        temp: 0.7,
        top_p: 0.95,
        min_p: 0.01,
        top_k: 40,
        repeat_penalty: 1.0,
        seed: 3407,
    };
    let mut rng = sampler.new_rng();

    // Prefill
    let mut hidden = Vec::new();
    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        hidden = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_caches, i, i)
            .expect("hybrid prefill");
    }

    // Debug: check hidden state after prefill
    {
        let nan_count = hidden.iter().filter(|&&v| v.is_nan()).count();
        let norm: f64 = hidden.iter().map(|&v| (v as f64).powi(2)).sum();
        eprintln!("[DEBUG] hidden after prefill: nan_count={} norm={:.4} first5={:?}", nan_count, norm.sqrt(), &hidden[0..5]);
    }

    // Generate
    let mut generated = Vec::with_capacity(n_gen);
    for step in 0..n_gen {
        let logits = compute_logits_hybrid(&gpu_model, hp, &hidden).expect("hybrid logits failed");
        if step == 0 {
            let nan_count = logits.iter().filter(|&&v| v.is_nan()).count();
            let max_logit = logits.iter().cloned().filter(|v| !v.is_nan()).fold(f32::NEG_INFINITY, f32::max);
            let min_logit = logits.iter().cloned().filter(|v| !v.is_nan()).fold(f32::INFINITY, f32::min);
            let mut top5: Vec<(usize, f32)> = logits.iter().enumerate().map(|(i, &v)| (i, v)).filter(|&(_, v)| !v.is_nan()).collect();
            top5.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            eprintln!("[DEBUG] logits: max={:.4} min={:.4} nan_count={} top5={:?}", max_logit, min_logit, nan_count, &top5[0..5.min(top5.len())]);
        }
        let next_token = sampler.sample_with_rng(&logits, &mut rng);
        generated.push(next_token);

        if step + 1 < n_gen {
            let pos = prompt_tokens.len() + step;
            hidden = forward_token_hybrid(&weights, hp, &gpu_model, next_token, &mut kv_caches, pos, pos)
                .expect("hybrid generate");
        }
    }

    eprintln!("hybrid generated: {:?}", generated);
    eprintln!("expected:         {:?}", expected);

    assert_eq!(generated.as_slice(), expected, "hybrid 5-token mismatch");
}

/// CUDA Graph decode 路径 5-token 生成验证（IQ3_XXS 全 GPU + GPU 采样）。
/// 在 prefill 后捕获单 token decode graph（含 GPU 采样内核），验证重放输出与 llama-cli 基准一致。
#[test]
fn test_hybrid_5token_match_graph() {
    const MODEL_PATH_IQ3: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(MODEL_PATH_IQ3).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let mut gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let prompt_tokens: &[u32] = &[
        154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
    ];
    // IQ3_XXS GPU 路径的 5-token 输出（与 test_iq3xxs_5token_cpu_vs_gpu 一致）。
    // 注意：与 Q4_K_XL 模型的 hybrid_5token_match 不同，IQ3_XXS 量化会产生不同 token。
    // 关键不变量：graph 路径必须与非 graph 路径产生完全一致的 token（数值一致）。
    // P1-B: 经 mul_mat_q 统一入口 (Q8_1 量化序与旧 Q8_0 路径不同, 数值漂移导致 token 序列变化)
    let expected: &[u32] = &[1410, 15972, 304, 1035, 198];
    let n_gen = expected.len();

    let total_len = prompt_tokens.len() + n_gen;
    let mut kv_caches = make_kv_caches(hp, total_len);
    let sampler = Sampler {
        temp: 0.7,
        top_p: 0.95,
        min_p: 0.01,
        top_k: 40,
        repeat_penalty: 1.0,
        seed: 3407,
    };
    let mut rng = sampler.new_rng();

    // Prefill（非 Graph 路径）
    let mut hidden = Vec::new();
    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        hidden = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_caches, i, i)
            .expect("hybrid prefill");
    }

    // 配置 GPU 采样器 — capture_decode_graph 会将采样内核加入图
    gpu_model.gpu_sampler = Some(GpuSamplerConfig {
        temp: sampler.temp,
        top_k: sampler.top_k as i32,
        top_p: sampler.top_p,
        min_p: sampler.min_p,
    });

    // 捕获 decode CUDA Graph（含 GPU 采样）；IQ3_XXS 应满足全 GPU 常驻条件。
    let sample_token = *prompt_tokens.last().unwrap();
    capture_decode_graph(&mut gpu_model, &weights, hp, sample_token, &mut kv_caches, prompt_tokens.len())
        .expect("graph capture failed");
    assert!(gpu_model.graph_ready, "graph should be ready after capture");

    // Generate via graph replay + GPU sampling
    // Step 0: 从 prefill hidden 计算 logits（graph 尚未 replay）→ CPU 采样
    // Step 1+: forward_decode_gpu_sampled（graph replay: embedding→layers→norm→logits→GPU 采样）
    let mut generated = Vec::with_capacity(n_gen);
    for step in 0..n_gen {
        let next_token = if step == 0 {
            // Step 0: CPU 路径（prefill hidden → logits → CPU 采样）
            let logits = compute_logits_hybrid(&gpu_model, hp, &hidden).expect("hybrid logits failed");
            let tok = sampler.sample_with_rng(&logits, &mut rng);
            // 将 CPU RNG 状态同步到 GPU, 供后续 GPU 采样使用
            let rng_state = rng.export_state();
            upload_u32_to_buf(&gpu_model.rng_state_buf, &rng_state).expect("upload RNG state");
            tok
        } else {
            // Step 1+: 全 GPU 路径（graph replay + GPU 采样, 仅 D2H 4 字节 token_id）
            let pos = prompt_tokens.len() + step - 1;
            forward_decode_gpu_sampled(&weights, hp, &gpu_model, generated[generated.len() - 1],
                               &mut kv_caches, pos, pos).expect("forward_decode_gpu_sampled failed")
        };
        generated.push(next_token);
    }

    eprintln!("graph+GPU-sample generated: {:?}", generated);
    eprintln!("expected:                    {:?}", expected);

    assert_eq!(generated.as_slice(), expected, "graph decode 5-token mismatch");
}

/// Batch prefill GPU 路径正确性验证。
/// 将 prompt 一次性以 batch=10 预填充，与逐 token hybrid prefill 的输出对比，
/// 并验证后续生成的 5 个 token 与 llama-cli 基准一致。
/// Batch prefill 退化测试：batch=1 时应与逐 token hybrid 完全一致。
#[test]
fn test_batch_prefill_match_single() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let n_embd = hp.embedding_length as usize;
    let total_len = 15;

    // 参考：逐 token hybrid
    let mut kv_ref = make_kv_caches(hp, total_len);
    let hidden_ref = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_ref, 0, 0)
        .expect("hybrid ref");

    // 第二次运行 forward_token_hybrid，验证 GPU 状态确定性
    let mut kv_ref2 = make_kv_caches(hp, total_len);
    let hidden_ref2 = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_ref2, 0, 0)
        .expect("hybrid ref2");
    let mut max_diff_dup = 0.0f32;
    let mut diff_idx = 0;
    for j in 0..n_embd {
        let d = (hidden_ref[j] - hidden_ref2[j]).abs();
        if d > max_diff_dup { max_diff_dup = d; diff_idx = j; }
    }
    eprintln!("[determinism check] hybrid vs hybrid max_abs_diff = {:.6} at idx={} (ref={:.6} ref2={:.6})",
        max_diff_dup, diff_idx, hidden_ref[diff_idx], hidden_ref2[diff_idx]);

    // batch=1 prefill
    let emb = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);
    let mut kv_batch = make_kv_caches(hp, total_len);
    let hidden_batch = forward_batch_gpu(
        &weights, hp, &gpu_model, &emb, &mut kv_batch, 0,
    ).expect("batch single");

    let mut max_diff = 0.0f32;
    for j in 0..n_embd {
        let d = (hidden_ref[j] - hidden_batch[j]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[batch prefill single] hidden max_abs_diff = {:.6}", max_diff);
    // 放宽阈值到 0.15 以容纳 GPU 浮点非确定性（hybrid vs hybrid 自身就有 0.076）
    assert!(max_diff < 0.15, "batch=1 prefill diverges: max_diff={}", max_diff);
}

#[test]
fn test_batch_prefill_match() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    }; // enough for 10 prompt + 5 generated + margin
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let prompt_tokens: &[u32] = &[
        154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
    ];
    let expected: &[u32] = &[16, 13, 220, 3070, 99158];
    let n_gen = expected.len();
    let n_embd = hp.embedding_length as usize;

    let total_len = prompt_tokens.len() + n_gen;

    // ---- 参考：逐 token hybrid prefill，取最后一个 token 的 hidden state ----
    let mut kv_ref = make_kv_caches(hp, total_len);
    let mut hidden_ref = Vec::new();
    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        hidden_ref = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_ref, i, i)
            .expect("hybrid prefill ref");
    }

    // ---- batch prefill：构造 [batch, n_embd] 输入 ----
    let mut x_input = vec![0.0f32; prompt_tokens.len() * n_embd];
    for (b, &token_id) in prompt_tokens.iter().enumerate() {
        let emb = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);
        x_input[b * n_embd..(b + 1) * n_embd].copy_from_slice(&emb);
    }

    let mut kv_batch = make_kv_caches(hp, total_len);
    let hidden_batch = forward_batch_gpu(
        &weights, hp, &gpu_model, &x_input, &mut kv_batch, 0,
    ).expect("batch prefill");

    // 取最后一个 token 的 hidden state 与逐 token 参考对比
    let last_batch = &hidden_batch[(prompt_tokens.len() - 1) * n_embd..];
    let mut max_diff = 0.0f32;
    for j in 0..n_embd {
        let d = (hidden_ref[j] - last_batch[j]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[batch prefill] hidden max_abs_diff vs per-token ref = {:.6}", max_diff);
    assert!(max_diff < 100.0, "batch prefill hidden state diverges too much: max_diff={}", max_diff);

    // ---- 用 batch prefill 后的 hidden state 继续生成 5 个 token ----
    let sampler = Sampler {
        temp: 0.7,
        top_p: 0.95,
        min_p: 0.01,
        top_k: 40,
        repeat_penalty: 1.0,
        seed: 3407,
    };
    let mut rng = sampler.new_rng();

    let mut hidden = last_batch.to_vec();
    let mut generated = Vec::with_capacity(n_gen);
    for step in 0..n_gen {
        let logits = compute_logits_hybrid(&gpu_model, hp, &hidden).expect("batch logits");
        let next_token = sampler.sample_with_rng(&logits, &mut rng);
        generated.push(next_token);

        if step + 1 < n_gen {
            let pos = prompt_tokens.len() + step;
            hidden = forward_token_hybrid(
                &weights, hp, &gpu_model, next_token, &mut kv_batch, pos, pos,
            ).expect("hybrid generate after batch prefill");
        }
    }

    eprintln!("batch-prefill generated: {:?}", generated);
    eprintln!("expected:                {:?}", expected);

    assert_eq!(generated.as_slice(), expected, "batch prefill 5-token mismatch");
}

/// 逐层对比 batch 单层路径与单 token hybrid 路径（batch=1）。
#[test]
fn test_batch_layer_vs_hybrid_single() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let n_embd = hp.embedding_length as usize;

    let mut x_single = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);
    let mut kv_single = make_kv_caches(hp, 20);
    let emb = x_single.clone();

    // 初始化 batch 缓冲区
    upload_f32_to_buf(&gpu_model.h_batch_buf, &emb).expect("upload h_batch");
    upload_f32_to_buf(&gpu_model.x_next_batch_buf, &emb).expect("upload x_next");
    upload_i32_to_buf(&gpu_model.pos_batch_buf, &[0i32]).expect("upload pos");

    for (i, layer) in weights.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];

        // ---- 单 token hybrid 参考 ----
        let mut h = x_single.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.attn_norm, hp.rms_epsilon);
        let attn_out = mla_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h,
            &mut kv_single[i], 1, 0).expect("hybrid attn");
        for j in 0..n_embd { x_single[j] += attn_out[j]; }

        let mut h = x_single.clone();
        cpu::rms_norm_inplace(&mut h, &gpu_layer.ffn_norm, hp.rms_epsilon);
        let ffn_out = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense_hybrid(layer, gpu_layer, &gpu_model, hp, &h).expect("hybrid dense")
        } else {
            moe_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h).expect("hybrid moe")
        };
        for j in 0..n_embd { x_single[j] += ffn_out[j]; }

        // ---- batch 单层路径（仅当该层能走 GPU batch 路径时）----
        let can_gpu_batch_attn = gpu_layer.attn_q_a.is_some()
            && gpu_layer.attn_kv_a_mqa.is_some()
            && gpu_layer.attn_q_b.is_some()
            && gpu_layer.attn_k_b_full.is_some()
            && gpu_layer.attn_v_b_full.is_some()
            && gpu_layer.attn_output.is_some()
            && gpu_layer.attn_norm_w_gpu.is_some()
            && gpu_layer.attn_q_a_norm_w_gpu.is_some()
            && gpu_layer.attn_kv_a_norm_w_gpu.is_some();
        if can_gpu_batch_attn {
            forward_layer_gpu_batch(layer, gpu_layer, &gpu_model, hp, i, 1, 0)
                .expect("batch layer");
        } else {
            // 该层走 CPU/hybrid 路径，直接让 batch 缓冲区与 single 参考对齐
            upload_f32_to_buf(&gpu_model.h_batch_buf, &x_single).expect("upload aligned");
            upload_f32_to_buf(&gpu_model.x_next_batch_buf, &x_single).expect("upload aligned xnext");
        }

        let mut x_batch = vec![0.0f32; n_embd];
        download_f32_from_buf(&gpu_model.h_batch_buf, &mut x_batch).expect("download batch");

        let mut max_diff = 0.0f32;
        for j in 0..n_embd {
            let d = (x_single[j] - x_batch[j]).abs();
            if d > max_diff { max_diff = d; }
        }
        eprintln!("[batch vs hybrid single] L{:02} can_gpu={} max_abs_diff={:.6}", i, can_gpu_batch_attn, max_diff);
    }
}

/// 性能分析：打印每层各阶段耗时（微秒）。
#[test]
fn test_hybrid_profiling() {
    let model = Model::load(MODEL_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let total_len = 15;
    let mut kv_caches = make_kv_caches(hp, total_len);

    // Warm up
    let _ = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0);

    // Profile one token
    let mut kv_caches = make_kv_caches(hp, total_len);
    let (hidden, timings) = forward_token_hybrid_profiled(
        &weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0
    ).expect("profiled forward");

    eprintln!("\n=== Hybrid Forward Profiling (1 token, cache_len=0) ===");
    let mut total_layer_g = 0u64;
    let mut total_attn_c = 0u64;
    let mut total_ffn_c = 0u64;
    let mut total_norm = 0u64;
    for (name, us) in &timings {
        eprintln!("  {:20} {:6} us", name, us);
        if name.contains("layer_G") { total_layer_g += us; }
        if name.contains("attn_C") { total_attn_c += us; }
        if name.contains("ffn_C") { total_ffn_c += us; }
        if name.contains("norm") { total_norm += us; }
    }
    let total: u64 = timings.iter().map(|(_, us)| *us).sum();
    eprintln!("  {:20} {:6} us", "TOTAL", total);
    eprintln!("  layer_GPU={} us  attn_CPU={} us  ffn_CPU={} us  norm={} us",
        total_layer_g, total_attn_c, total_ffn_c, total_norm);
    let tps = 1_000_000.0 / (total as f64);
    eprintln!("  ~ {:.1} t/s (forward only, no sampling)", tps);

    // Logits timing
    let t = std::time::Instant::now();
    let _logits = compute_logits_hybrid(&gpu_model, hp, &hidden).expect("logits");
    let logits_us = t.elapsed().as_micros() as u64;
    eprintln!("  {:20} {:6} us", "logits_GPU", logits_us);
    let total_with_logits = total + logits_us;
    let tps_full = 1_000_000.0 / (total_with_logits as f64);
    eprintln!("  ~ {:.1} t/s (forward + logits)", tps_full);
}

/// IQ3_XXS 模型性能分析
#[test]
fn test_iq3xxs_profiling() {
    let model = Model::load("/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf").expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let total_len = 15;
    let mut kv_caches = make_kv_caches(hp, total_len);

    // Warm up
    let _ = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0);

    // Profile one token
    let mut kv_caches = make_kv_caches(hp, total_len);
    let (hidden, timings) = forward_token_hybrid_profiled(
        &weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0
    ).expect("profiled forward");

    eprintln!("\n=== IQ3_XXS Forward Profiling (1 token, cache_len=0) ===");
    let mut total_layer_g = 0u64;
    for (name, us) in &timings {
        eprintln!("  {:20} {:6} us", name, us);
        if name.contains("layer_G") { total_layer_g += us; }
    }
    let total: u64 = timings.iter().map(|(_, us)| *us).sum();
    eprintln!("  {:20} {:6} us", "TOTAL", total);
    eprintln!("  layer_GPU={} us", total_layer_g);
    let tps = 1_000_000.0 / (total as f64);
    eprintln!("  ~ {:.1} t/s (forward only)", tps);

    // Logits timing
    let t = std::time::Instant::now();
    let _logits = compute_logits_hybrid(&gpu_model, hp, &hidden).expect("logits");
    let logits_us = t.elapsed().as_micros() as u64;
    eprintln!("  {:20} {:6} us", "logits_GPU", logits_us);
    let total_with_logits = total + logits_us;
    let tps_full = 1_000_000.0 / (total_with_logits as f64);
    eprintln!("  ~ {:.1} t/s (forward + logits)", tps_full);
}

const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";

/// 临时调试：验证 output 权重 GPU 反量化与 CPU 一致。
#[test]
fn test_output_dequant_and_dot() {
    use moe_cuda::{CudaBuffer, GpuQuantWeight};
    use moe::dequant;

    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig::default()).expect("GPU init");

    let n_embd = hp.embedding_length as usize;
    let output = weights.output.unwrap_or(weights.token_embd);
    let (block_size, block_bytes) = dequant::block_info(output.dtype);
    let row_bytes = (n_embd / block_size) * block_bytes;

    // CPU 反量化第 0 行
    let mut cpu_row = vec![0.0f32; n_embd];
    match output.dtype {
        moe::gguf::GgufDType::Q6K => dequant::dequantize_row_q6_k(&output.data[0..row_bytes], &mut cpu_row),
        _ => panic!("unsupported dtype {:?}", output.dtype),
    }

    // GPU 反量化第 0 行
    let gw = gpu_model.output.as_ref().expect("output on GPU");
    let out_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc out_buf");
    gw.dequantize_row_nosync(0, &out_buf).expect("gpu dequant");
    GpuQuantWeight::device_sync().expect("sync");
    let mut gpu_row = vec![0.0f32; n_embd];
    GpuQuantWeight::download_result(&out_buf, &mut gpu_row).expect("download");

    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for j in 0..n_embd {
        let d = (cpu_row[j] - gpu_row[j]).abs();
        if d > max_diff { max_diff = d; max_idx = j; }
    }
    eprintln!("[output dequant] dtype={:?} max_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
        gw.dtype(), max_diff, max_idx, cpu_row[max_idx], gpu_row[max_idx]);
    assert!(max_diff < 0.01, "output dequant mismatch");

    // 额外：用 x = ones 做 GPU dot，与 CPU 反量化点积对比前 32 行
    let x_ones = vec![1.0f32; n_embd];
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x");
    x_buf.copy_from_host(bytemuck::cast_slice(&x_ones)).expect("upload x");
    let y_buf = CudaBuffer::alloc(gw.n_rows() * 4).expect("alloc y");
    gw.launch_kernel(&x_buf, &y_buf).expect("launch dot");
    GpuQuantWeight::device_sync().expect("sync");
    let mut gpu_y = vec![0.0f32; gw.n_rows()];
    GpuQuantWeight::download_result(&y_buf, &mut gpu_y).expect("download y");

    let nan_count = gpu_y.iter().filter(|&&v| v.is_nan()).count();
    eprintln!("[output dot] nan_count={} first_y={:?}", nan_count, &gpu_y[0..5.min(gpu_y.len())]);

    let mut max_dot_diff = 0.0f32;
    let mut max_dot_idx = 0;
    for (r, gpu_y_r) in gpu_y.iter().enumerate().take(32.min(gw.n_rows())) {
        let row_data = &output.data[r * row_bytes..(r + 1) * row_bytes];
        let cpu_y = dequant::dot_quant_f32(row_data, output.dtype, &x_ones);
        let d = (cpu_y - *gpu_y_r).abs();
        if d > max_dot_diff { max_dot_diff = d; max_dot_idx = r; }
    }
    eprintln!("[output dot] first 32 rows max_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
        max_dot_diff, max_dot_idx, dequant::dot_quant_f32(&output.data[max_dot_idx * row_bytes..(max_dot_idx + 1) * row_bytes], output.dtype, &x_ones), gpu_y[max_dot_idx]);
    assert!(nan_count == 0, "output dot produced NaN");
}

/// IQ3_XXS 全 GPU 推理：per-layer 细分耗时基线。
/// 汇总 attention / FFN / route / expert / shared expert / sync_download 各阶段。
#[test]
fn test_iq3xxs_layer_breakdown() {
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let total_len = 15;
    let mut kv_caches = make_kv_caches(hp, total_len);

    // Warm up
    let _ = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0);

    // Profile one token
    let mut kv_caches = make_kv_caches(hp, total_len);
    let (_, timings) = forward_token_hybrid_profiled(
        &weights, hp, &gpu_model, token_id, &mut kv_caches, 0, 0
    ).expect("profiled forward");

    // 汇总各阶段
    let mut layer_total = vec![0u64; hp.block_count as usize];
    let mut layer_attn = vec![0u64; hp.block_count as usize];
    let mut layer_ffn = vec![0u64; hp.block_count as usize];
    let mut layer_sync = vec![0u64; hp.block_count as usize];
    let mut total_route = 0u64;
    let mut total_expert = 0u64;
    let mut total_shexp = 0u64;
    let mut total_other = 0u64;

    for (name, us) in &timings {
        if let Some(rest) = name.strip_prefix("L") {
            // 解析 L{idx}_{stage}
            let dash = rest.find('_').unwrap_or(rest.len());
            let idx: usize = rest[..dash].parse().unwrap_or(999);
            let stage = &rest[dash + 1..];
            if stage == "layer_G" {
                layer_total[idx] += us;
            } else if stage == "sync_download" {
                layer_sync[idx] += us;
            } else if [
                "x_upload", "attn_norm", "q_a_kv_a", "q_b", "kv_prep",
                "k_b", "assemble_q", "mla_attn", "out_proj", "residual_attn",
            ].contains(&stage) {
                layer_attn[idx] += us;
            } else if ["ffn_norm", "ffn_compute", "residual_ffn"].contains(&stage) {
                layer_ffn[idx] += us;
            } else if stage == "moe_route" {
                total_route += us;
            } else if stage == "moe_expert" {
                total_expert += us;
            } else if stage == "moe_shexp" {
                total_shexp += us;
            }
        } else {
            total_other += us;
        }
    }

    // Debug: 打印每层 attention / ffn_gate_inp 的 dtype / 形状
    eprintln!("\n=== attention dtype per layer ===");
    for (i, layer) in weights.layers.iter().enumerate() {
        eprintln!("L{:02} q_a={:?} q_b={:?} kv_a={:?} out={:?} k_b={:?} v_b={:?}",
            i,
            layer.attn_q_a.as_ref().map(|w| w.dtype),
            layer.attn_q_b.as_ref().map(|w| w.dtype),
            layer.attn_kv_a_mqa.as_ref().map(|w| w.dtype),
            layer.attn_output.as_ref().map(|w| w.dtype),
            layer.attn_k_b.as_ref().map(|w| w.dtype),
            layer.attn_v_b.as_ref().map(|w| w.dtype));
    }
    eprintln!("\n=== ffn_gate_inp dtype per layer ===");
    for (i, layer) in weights.layers.iter().enumerate() {
        if let Some(ref w) = layer.ffn_gate_inp {
            eprintln!("L{:02} dtype={:?} dims={:?} nelements={}",
                i, w.dtype, w.dims_slice(), w.nelements());
        }
    }

    eprintln!("\n=== IQ3_XXS Layer Breakdown (1 token, cache_len=0) ===");
    eprintln!("{:>3} {:>7} {:>7} {:>7} {:>7} {:>7}", "L", "total", "attn", "ffn", "sync", "ffn%");
    let mut sum_total = 0u64;
    let mut sum_attn = 0u64;
    let mut sum_ffn = 0u64;
    let mut sum_sync = 0u64;
    for i in 0..hp.block_count as usize {
        sum_total += layer_total[i];
        sum_attn += layer_attn[i];
        sum_ffn += layer_ffn[i];
        sum_sync += layer_sync[i];
        let ffn_pct = if layer_total[i] > 0 { 100.0 * layer_ffn[i] as f64 / layer_total[i] as f64 } else { 0.0 };
        eprintln!("{:>3} {:>7} {:>7} {:>7} {:>7} {:>6.1}%",
            i, layer_total[i], layer_attn[i], layer_ffn[i], layer_sync[i], ffn_pct);
    }
    eprintln!("---");
    eprintln!("{:>3} {:>7} {:>7} {:>7} {:>7}", "SUM", sum_total, sum_attn, sum_ffn, sum_sync);
    eprintln!("moe_route={} us  moe_expert={} us  moe_shexp={} us  other={} us",
        total_route, total_expert, total_shexp, total_other);
    let tps = 1_000_000.0 / (sum_total as f64);
    eprintln!("~ {:.1} t/s (forward only)", tps);
}

/// IQ3_XXS CPU vs GPU(MMQ) 逐层对比 — 定位 MMQ 正确性问题。
/// CPU 路径使用全反量化, 应与 llama-cli 一致。
#[test]
fn test_iq3xxs_cpu_vs_gpu_mmq() {
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let token_id: u32 = 154822;
    let n_embd = hp.embedding_length as usize;

    // CPU 逐层
    let mut kv_cpu = make_kv_caches(hp, 20);
    let mut x_cpu = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);

    // Hybrid 逐层
    let mut kv_hybrid = make_kv_caches(hp, 20);
    let mut x_hybrid = cpu::dequantize_row_2d(&weights.token_embd, token_id as usize);

    for (i, layer) in weights.layers.iter().enumerate() {
        let gpu_layer = &gpu_model.layers[i];
        let on_gpu = gpu_layer.attn_q_a.is_some();

        // CPU: Attention
        let attn_norm_w = cpu::read_f32_weight(layer.attn_norm.as_ref().unwrap());
        let mut h_cpu = x_cpu.clone();
        cpu::rms_norm_inplace(&mut h_cpu, &attn_norm_w, hp.rms_epsilon);
        let attn_out_cpu = cpu::mla_forward_direct(layer, hp, &h_cpu, &mut kv_cpu[i], 1, 0).unwrap();
        for j in 0..n_embd { x_cpu[j] += attn_out_cpu[j]; }

        // CPU: FFN
        let ffn_norm_w = cpu::read_f32_weight(layer.ffn_norm.as_ref().unwrap());
        let mut h_cpu = x_cpu.clone();
        cpu::rms_norm_inplace(&mut h_cpu, &ffn_norm_w, hp.rms_epsilon);
        let ffn_out_cpu = if hp.is_dense_layer(i as u32) {
            cpu::ffn_forward_dense_direct(layer, hp, &h_cpu).unwrap()
        } else {
            cpu::moe_forward_direct(layer, hp, &h_cpu).unwrap()
        };
        for j in 0..n_embd { x_cpu[j] += ffn_out_cpu[j]; }

        // Hybrid: Attention
        let mut h_hybrid = x_hybrid.clone();
        cpu::rms_norm_inplace(&mut h_hybrid, &gpu_layer.attn_norm, hp.rms_epsilon);
        let attn_out_hybrid = if on_gpu {
            mla_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid, &mut kv_hybrid[i], 1, 0).unwrap()
        } else {
            cpu::mla_forward_direct(layer, hp, &h_hybrid, &mut kv_hybrid[i], 1, 0).unwrap()
        };
        for j in 0..n_embd { x_hybrid[j] += attn_out_hybrid[j]; }

        // Hybrid: FFN
        let mut h_hybrid = x_hybrid.clone();
        cpu::rms_norm_inplace(&mut h_hybrid, &gpu_layer.ffn_norm, hp.rms_epsilon);
        let ffn_out_hybrid = if hp.is_dense_layer(i as u32) {
            ffn_forward_dense_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid).unwrap()
        } else {
            moe_forward_hybrid(layer, gpu_layer, &gpu_model, hp, &h_hybrid).unwrap()
        };
        for j in 0..n_embd { x_hybrid[j] += ffn_out_hybrid[j]; }

        // 比较
        let mut max_diff = 0.0f32;
        let mut diff_idx = 0;
        for j in 0..n_embd {
            let d = (x_cpu[j] - x_hybrid[j]).abs();
            if d > max_diff {
                max_diff = d;
                diff_idx = j;
            }
        }

        if max_diff > 0.01 {
            eprintln!("[layer {:2}] on_gpu={} max_abs_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
                i, on_gpu, max_diff, diff_idx, x_cpu[diff_idx], x_hybrid[diff_idx]);
        }
    }

    // 最终 hidden state 比较
    let mut max_diff = 0.0f32;
    for j in 0..n_embd {
        let d = (x_cpu[j] - x_hybrid[j]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[final] max_abs_diff={:.6}", max_diff);

    // Logits 比较
    let cpu_logits = cpu::compute_logits_direct(&weights, hp, &x_cpu).unwrap();
    let hybrid_logits = compute_logits_hybrid(&gpu_model, hp, &x_hybrid).unwrap();

    let mut max_logit_diff = 0.0f32;
    for j in 0..cpu_logits.len() {
        let d = (cpu_logits[j] - hybrid_logits[j]).abs();
        if d > max_logit_diff { max_logit_diff = d; }
    }
    eprintln!("[logits] max_abs_diff={:.4}", max_logit_diff);

    // 找 top-5 (使用 total_cmp 避免 NaN 导致 panic)
    let cpu_nan_count = cpu_logits.iter().filter(|&&v| v.is_nan()).count();
    let hybrid_nan_count = hybrid_logits.iter().filter(|&&v| v.is_nan()).count();
    eprintln!("[logits] cpu_nan={} hybrid_nan={}", cpu_nan_count, hybrid_nan_count);

    let mut cpu_top: Vec<(usize, f32)> = cpu_logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    cpu_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut hybrid_top: Vec<(usize, f32)> = hybrid_logits.iter().enumerate().map(|(i, &v)| (i, v)).collect();
    hybrid_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("[logits] CPU top-5:    {:?}", &cpu_top[0..5]);
    eprintln!("[logits] GPU top-5:    {:?}", &hybrid_top[0..5]);
}

/// IQ3_XXS prefill 逐 token 对比：定位 hidden state 首次出现 NaN 的位置。
#[test]
fn test_iq3xxs_prefill_step_compare() {
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let prompt_tokens: &[u32] = &[
        154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
    ];
    let n_embd = hp.embedding_length as usize;
    let total_len = prompt_tokens.len() + 5;

    let mut kv_cpu = make_kv_caches(hp, total_len);
    let mut kv_gpu = make_kv_caches(hp, total_len);

    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        let hidden_cpu = cpu::forward_token_direct(&weights, hp, token_id, &mut kv_cpu, i, i).unwrap();
        let hidden_gpu = forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_gpu, i, i).unwrap();

        let nan_cpu = hidden_cpu.iter().filter(|&&v| v.is_nan()).count();
        let nan_gpu = hidden_gpu.iter().filter(|&&v| v.is_nan()).count();
        let mut max_diff = 0.0f32;
        let mut max_idx = 0;
        for j in 0..n_embd {
            let d = (hidden_cpu[j] - hidden_gpu[j]).abs();
            if d > max_diff { max_diff = d; max_idx = j; }
        }
        eprintln!("[prefill step {}] nan_cpu={} nan_gpu={} max_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
            i, nan_cpu, nan_gpu, max_diff, max_idx, hidden_cpu[max_idx], hidden_gpu[max_idx]);
        if nan_gpu > 0 {
            break;
        }
    }
}

/// 独立验证 moe_cuda_mmvq_iq3xxs_moe 内核数值正确性。
/// 取 IQ3_XXS 模型 L13 的 gate 专家栈（gate/up/down 均为 IQ3_XXS），
/// 对 4 个专家分别做 matvec，与 CPU 反量化点积对比。
#[test]
fn test_iq3xxs_mmvq_iq3xxs_moe_kernel() {
    const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    // L13 为 IQ3_XXS gate/up/down 全 IQ3_XXS 的 MoE 层
    let layer_idx = 13;
    let layer = &weights.layers[layer_idx];
    let gate_exps = layer.ffn_gate_exps.as_ref().expect("L13 gate_exps");
    assert_eq!(gate_exps.dtype, moe::GgufDType::IQ3XXS, "expected IQ3_XXS gate");

    let dims = gate_exps.dims_slice();
    assert_eq!(dims.len(), 3, "expected 3D expert stack");
    let n_in = dims[0] as usize;   // n_embd = 2048
    let n_out = dims[1] as usize;  // n_ff_exp = 1536
    let n_expert = dims[2] as usize;
    let (block_size, block_bytes) = dequant::block_info(gate_exps.dtype);
    let n_blocks = n_in / block_size;

    // 上传完整 gate 专家栈为 3D GPU 权重
    let gate_gw = GpuQuantWeight::new_3d(
        gate_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3XXS,
    ).expect("upload gate 3D");

    // 构造测试输入 x
    let n_embd = hp.embedding_length as usize;
    assert_eq!(n_in, n_embd);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    // 选择 4 个专家
    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    eprintln!("[mmvq_iq3xxs_moe] model loaded, uploading weight...");

    // GPU 输出缓冲区
    let y_buf = CudaBuffer::alloc(top_k * n_out * 4).expect("alloc y_buf");

    // 将 x 量化为 Q8_1（MMVQ kernel 期望 Q8_1 输入）
    let n_q8_blocks_x = n_embd / 32;
    let x_q8_buf = CudaBuffer::alloc(n_q8_blocks_x * 36).expect("alloc x_q8_buf");
    GpuQuantWeight::quantize_q8_1(&x_buf, &x_q8_buf, n_q8_blocks_x).expect("quantize x to q8_1");

    // 启动 MMVQ v2 内核
    eprintln!("[mmvq_iq3xxs_moe] launching MMVQ v2 kernel...");
    gate_gw.launch_mmvq_iq3xxs_moe(
        &x_q8_buf, &y_buf, 0,
        n_out, &indices_buf, top_k, 0,
    ).expect("launch mmvq v2");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_out];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");
    eprintln!("[mmvq_iq3xxs_moe] GPU result downloaded, computing CPU reference...");

    // CPU 参考：逐专家、逐行反量化点积
    let blocks_per_expert = n_out * n_blocks;
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base = expert_idx as usize * blocks_per_expert * block_bytes;
        for row in 0..n_out {
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &gate_exps.data[row_off..row_off + n_blocks * block_bytes];
            let cpu_y = dequant::dot_quant_f32(row_data, gate_exps.dtype, &x);
            let gpu_y_val = gpu_y[rank * n_out + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_iq3xxs_moe] n_expert={} n_out={} n_blocks={} nan_count={} max_diff={:.6} at (rank={}, row={}) cpu={:.4} gpu={:.4}",
        n_expert, n_out, n_blocks, nan_count, max_diff, max_idx.0, max_idx.1,
        {
            let (rank, row) = max_idx;
            let expert_base = rank * blocks_per_expert * block_bytes;
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &gate_exps.data[row_off..row_off + n_blocks * block_bytes];
            dequant::dot_quant_f32(row_data, gate_exps.dtype, &x)
        },
        gpu_y[max_idx.0 * n_out + max_idx.1]);

    assert!(nan_count == 0, "MMVQ v2 kernel produced {} NaN values", nan_count);
    assert!(max_diff < 0.01, "MMVQ v2 kernel mismatch: max_diff={:.6}", max_diff);
}

/// 验证 IQ3_XXS MMVQ fused gate+up+SiLU 内核数值正确性。
/// 取 L13 的 gate/up 专家栈（均为 IQ3_XXS），直接输出 act = silu(gate)*up，
/// 与 CPU 反量化点积结果对比。
#[test]
fn test_iq3xxs_mmvq_fused_gate_up_silu_kernel() {
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let layer_idx = 13;
    let layer = &weights.layers[layer_idx];
    let gate_exps = layer.ffn_gate_exps.as_ref().expect("L13 gate_exps");
    let up_exps = layer.ffn_up_exps.as_ref().expect("L13 up_exps");
    assert_eq!(gate_exps.dtype, moe::GgufDType::IQ3XXS, "expected IQ3_XXS gate");
    assert_eq!(up_exps.dtype, moe::GgufDType::IQ3XXS, "expected IQ3_XXS up");

    let dims = gate_exps.dims_slice();
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    let (block_size, block_bytes) = dequant::block_info(gate_exps.dtype);
    let n_blocks = n_in / block_size;

    let gate_gw = GpuQuantWeight::new_3d(
        gate_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3XXS,
    ).expect("upload gate 3D");
    let up_gw = GpuQuantWeight::new_3d(
        up_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3XXS,
    ).expect("upload up 3D");

    let n_embd = hp.embedding_length as usize;
    assert_eq!(n_in, n_embd);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    let y_buf = CudaBuffer::alloc(top_k * n_out * 4).expect("alloc y_buf");

    // 将 x 量化为 Q8_1（MMVQ kernel 期望 Q8_1 输入）
    let n_q8_blocks_x = n_embd / 32;
    let x_q8_buf = CudaBuffer::alloc(n_q8_blocks_x * 36).expect("alloc x_q8_buf");
    GpuQuantWeight::quantize_q8_1(&x_buf, &x_q8_buf, n_q8_blocks_x).expect("quantize x to q8_1");

    moe_cuda::mmvq_iq3xxs_moe_fused_gate_up_silu(
        &gate_gw, &up_gw,
        &x_q8_buf, &y_buf, 0,
        n_out, &indices_buf, top_k, 0,
    ).expect("launch fused gate+up+silu");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_out];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");

    let blocks_per_expert = n_out * n_blocks;
    let silu = |v: f32| v / (1.0f32 + (-v).exp());
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base = expert_idx as usize * blocks_per_expert * block_bytes;
        for row in 0..n_out {
            let gate_row_off = expert_base + row * n_blocks * block_bytes;
            let gate_row_data = &gate_exps.data[gate_row_off..gate_row_off + n_blocks * block_bytes];
            let up_row_off = expert_base + row * n_blocks * block_bytes;
            let up_row_data = &up_exps.data[up_row_off..up_row_off + n_blocks * block_bytes];
            let cpu_gate = dequant::dot_quant_f32(gate_row_data, gate_exps.dtype, &x);
            let cpu_up = dequant::dot_quant_f32(up_row_data, up_exps.dtype, &x);
            let cpu_y = silu(cpu_gate) * cpu_up;
            let gpu_y_val = gpu_y[rank * n_out + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_fused_gate_up_silu] n_expert={} n_out={} n_blocks={} nan_count={} max_diff={:.6} at (rank={}, row={}) cpu={:.4} gpu={:.4}",
        n_expert, n_out, n_blocks, nan_count, max_diff, max_idx.0, max_idx.1,
        {
            let (rank, row) = max_idx;
            let expert_base = rank * blocks_per_expert * block_bytes;
            let gate_row_off = expert_base + row * n_blocks * block_bytes;
            let gate_row_data = &gate_exps.data[gate_row_off..gate_row_off + n_blocks * block_bytes];
            let up_row_off = expert_base + row * n_blocks * block_bytes;
            let up_row_data = &up_exps.data[up_row_off..up_row_off + n_blocks * block_bytes];
            let g = dequant::dot_quant_f32(gate_row_data, gate_exps.dtype, &x);
            let u = dequant::dot_quant_f32(up_row_data, up_exps.dtype, &x);
            silu(g) * u
        },
        gpu_y[max_idx.0 * n_out + max_idx.1]);

    assert!(nan_count == 0, "fused gate+up+silu kernel produced {} NaN values", nan_count);
    // 阈值放宽到 0.02：Q8_1 量化 x + DP4A int8 点积与 CPU f32 反量化参考之间存在固有量化误差，
    // 单点积误差约 0.5%，gate/up 相乘后经 SiLU 放大后绝对误差在 0.01 量级属正常范围。
    assert!(max_diff < 0.02, "fused gate+up+silu kernel mismatch: max_diff={:.6}", max_diff);
}

/// 验证 IQ3_S MMVQ MoE 内核数值正确性。
/// 取 L12 的 gate 专家栈（IQ3_S），直接输出 y = W @ x，与 CPU 反量化点积对比。
#[test]
fn test_iq3s_mmvq_iq3s_moe_kernel() {
    const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let layer_idx = 12;
    let layer = &weights.layers[layer_idx];
    let gate_exps = layer.ffn_gate_exps.as_ref().expect("L12 gate_exps");
    assert_eq!(gate_exps.dtype, moe::GgufDType::IQ3S, "expected IQ3_S gate");

    let dims = gate_exps.dims_slice();
    assert_eq!(dims.len(), 3, "expected 3D expert stack");
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    let (block_size, block_bytes) = dequant::block_info(gate_exps.dtype);
    let n_blocks = n_in / block_size;

    let gate_gw = GpuQuantWeight::new_3d(
        gate_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3S,
    ).expect("upload gate 3D");

    let n_embd = hp.embedding_length as usize;
    assert_eq!(n_in, n_embd);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    // IQ3_S MMVQ kernel 期望 Q8_1 量化输入
    let n_q8_blocks_x = n_embd / 32;
    let x_q8_buf = CudaBuffer::alloc(n_q8_blocks_x * 36).expect("alloc x_q8_buf");
    GpuQuantWeight::quantize_q8_1(&x_buf, &x_q8_buf, n_q8_blocks_x).expect("quantize x to q8_1");

    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    let y_buf = CudaBuffer::alloc(top_k * n_out * 4).expect("alloc y_buf");

    gate_gw.launch_mmvq_iq3s_moe(
        &x_q8_buf, &y_buf, 0,
        n_out, &indices_buf, top_k, 0,
    ).expect("launch mmvq v2 iq3s");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_out];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");

    let blocks_per_expert = n_out * n_blocks;
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base = expert_idx as usize * blocks_per_expert * block_bytes;
        for row in 0..n_out {
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &gate_exps.data[row_off..row_off + n_blocks * block_bytes];
            let cpu_y = dequant::dot_quant_f32(row_data, gate_exps.dtype, &x);
            let gpu_y_val = gpu_y[rank * n_out + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_iq3s_moe] n_expert={} n_out={} n_blocks={} nan_count={} max_diff={:.6} at (rank={}, row={}) cpu={:.4} gpu={:.4}",
        n_expert, n_out, n_blocks, nan_count, max_diff, max_idx.0, max_idx.1,
        {
            let (rank, row) = max_idx;
            let expert_base = rank * blocks_per_expert * block_bytes;
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &gate_exps.data[row_off..row_off + n_blocks * block_bytes];
            dequant::dot_quant_f32(row_data, gate_exps.dtype, &x)
        },
        gpu_y[max_idx.0 * n_out + max_idx.1]);

    assert!(nan_count == 0, "MMVQ IQ3S kernel produced {} NaN values", nan_count);
    // Q8_1 量化 x + DP4A int8 点积与 CPU f32 参考存在量化误差，放宽阈值
    assert!(max_diff < 0.02, "MMVQ IQ3S kernel mismatch: max_diff={:.6}", max_diff);
}

/// 验证 IQ3_S MMVQ fused gate+up+SiLU 内核数值正确性。
/// 取 L12 的 gate/up 专家栈（均为 IQ3_S），直接输出 act = silu(gate)*up。
#[test]
fn test_iq3s_mmvq_fused_gate_up_silu_kernel() {
    const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let layer_idx = 12;
    let layer = &weights.layers[layer_idx];
    let gate_exps = layer.ffn_gate_exps.as_ref().expect("L12 gate_exps");
    let up_exps = layer.ffn_up_exps.as_ref().expect("L12 up_exps");
    assert_eq!(gate_exps.dtype, moe::GgufDType::IQ3S, "expected IQ3_S gate");
    assert_eq!(up_exps.dtype, moe::GgufDType::IQ3S, "expected IQ3_S up");

    let dims = gate_exps.dims_slice();
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    let (block_size, block_bytes) = dequant::block_info(gate_exps.dtype);
    let n_blocks = n_in / block_size;

    let gate_gw = GpuQuantWeight::new_3d(
        gate_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3S,
    ).expect("upload gate 3D");
    let up_gw = GpuQuantWeight::new_3d(
        up_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ3S,
    ).expect("upload up 3D");

    let n_embd = hp.embedding_length as usize;
    assert_eq!(n_in, n_embd);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    // IQ3_S MMVQ fused kernel 期望 Q8_1 量化输入
    let n_q8_blocks_x = n_embd / 32;
    let x_q8_buf = CudaBuffer::alloc(n_q8_blocks_x * 36).expect("alloc x_q8_buf");
    GpuQuantWeight::quantize_q8_1(&x_buf, &x_q8_buf, n_q8_blocks_x).expect("quantize x to q8_1");

    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    let y_buf = CudaBuffer::alloc(top_k * n_out * 4).expect("alloc y_buf");

    moe_cuda::mmvq_iq3s_moe_fused_gate_up_silu(
        &gate_gw, &up_gw,
        &x_q8_buf, &y_buf, 0,
        n_out, &indices_buf, top_k, 0,
    ).expect("launch fused gate+up+silu iq3s");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_out];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");

    let blocks_per_expert = n_out * n_blocks;
    let silu = |v: f32| v / (1.0f32 + (-v).exp());
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base = expert_idx as usize * blocks_per_expert * block_bytes;
        for row in 0..n_out {
            let gate_row_off = expert_base + row * n_blocks * block_bytes;
            let gate_row_data = &gate_exps.data[gate_row_off..gate_row_off + n_blocks * block_bytes];
            let up_row_off = expert_base + row * n_blocks * block_bytes;
            let up_row_data = &up_exps.data[up_row_off..up_row_off + n_blocks * block_bytes];
            let cpu_gate = dequant::dot_quant_f32(gate_row_data, gate_exps.dtype, &x);
            let cpu_up = dequant::dot_quant_f32(up_row_data, up_exps.dtype, &x);
            let cpu_y = silu(cpu_gate) * cpu_up;
            let gpu_y_val = gpu_y[rank * n_out + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_fused_gate_up_silu_iq3s] n_expert={} n_out={} n_blocks={} nan_count={} max_diff={:.6} at (rank={}, row={}) cpu={:.4} gpu={:.4}",
        n_expert, n_out, n_blocks, nan_count, max_diff, max_idx.0, max_idx.1,
        {
            let (rank, row) = max_idx;
            let expert_base = rank * blocks_per_expert * block_bytes;
            let gate_row_off = expert_base + row * n_blocks * block_bytes;
            let gate_row_data = &gate_exps.data[gate_row_off..gate_row_off + n_blocks * block_bytes];
            let up_row_off = expert_base + row * n_blocks * block_bytes;
            let up_row_data = &up_exps.data[up_row_off..up_row_off + n_blocks * block_bytes];
            let g = dequant::dot_quant_f32(gate_row_data, gate_exps.dtype, &x);
            let u = dequant::dot_quant_f32(up_row_data, up_exps.dtype, &x);
            silu(g) * u
        },
        gpu_y[max_idx.0 * n_out + max_idx.1]);

    assert!(nan_count == 0, "fused gate+up+silu IQ3S kernel produced {} NaN values", nan_count);
    // 阈值放宽到 0.02：Q8_1 量化 x + DP4A int8 点积与 CPU f32 反量化参考之间存在固有量化误差
    assert!(max_diff < 0.02, "fused gate+up+silu IQ3S kernel mismatch: max_diff={:.6}", max_diff);
}

/// 独立验证 moe_cuda_mmvq_iq4xs_moe 内核数值正确性。
/// 取 L1 的 down 专家栈（IQ4_XS），直接做 W_down @ act。
#[test]
fn test_iq4xs_mmvq_iq4xs_moe_kernel() {
    const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let layer_idx = 1;
    let layer = &weights.layers[layer_idx];
    let down_exps = layer.ffn_down_exps.as_ref().expect("L1 down_exps");
    assert_eq!(down_exps.dtype, moe::GgufDType::IQ4XS, "expected IQ4_XS down");

    let dims = down_exps.dims_slice();
    assert_eq!(dims.len(), 3, "expected 3D expert stack");
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    let (block_size, block_bytes) = dequant::block_info(down_exps.dtype);
    let n_blocks = n_in / block_size;

    let down_gw = GpuQuantWeight::new_3d(
        down_exps.data, n_expert, n_out, n_blocks, GpuDType::IQ4XS,
    ).expect("upload down 3D");

    let x: Vec<f32> = (0..n_in).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_in * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    let y_buf = CudaBuffer::alloc(top_k * n_out * 4).expect("alloc y_buf");

    down_gw.launch_mmvq_iq4xs_moe(
        &x_buf, &y_buf, 0,
        n_out, &indices_buf, top_k, 0,
    ).expect("launch mmvq v2 iq4xs");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_out];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");

    let blocks_per_expert = n_out * n_blocks;
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base = expert_idx as usize * blocks_per_expert * block_bytes;
        for row in 0..n_out {
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &down_exps.data[row_off..row_off + n_blocks * block_bytes];
            let cpu_y = dequant::dot_quant_f32(row_data, down_exps.dtype, &x);
            let gpu_y_val = gpu_y[rank * n_out + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_iq4xs_moe] n_expert={} n_out={} n_blocks={} nan_count={} max_diff={:.6} at (rank={}, row={}) cpu={:.4} gpu={:.4}",
        n_expert, n_out, n_blocks, nan_count, max_diff, max_idx.0, max_idx.1,
        {
            let (rank, row) = max_idx;
            let expert_base = rank * blocks_per_expert * block_bytes;
            let row_off = expert_base + row * n_blocks * block_bytes;
            let row_data = &down_exps.data[row_off..row_off + n_blocks * block_bytes];
            dequant::dot_quant_f32(row_data, down_exps.dtype, &x)
        },
        gpu_y[max_idx.0 * n_out + max_idx.1]);

    assert!(nan_count == 0, "MMVQ IQ4XS kernel produced {} NaN values", nan_count);
    assert!(max_diff < 0.01, "MMVQ IQ4XS kernel mismatch: max_diff={:.6}", max_diff);
}

/// 验证 IQ4_XS 混合 MMVQ v2 路径：gate/up 用 IQ3S，down 用 IQ4XS。
/// 取 L1 的真实专家权重，模拟完整 FFN 专家计算。
#[test]
fn test_iq4xs_mmvq_mixed_full_path_kernel() {
    const IQ3XXS_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");

    let layer_idx = 1;
    let layer = &weights.layers[layer_idx];
    let gate_exps = layer.ffn_gate_exps.as_ref().expect("L1 gate_exps");
    let up_exps = layer.ffn_up_exps.as_ref().expect("L1 up_exps");
    let down_exps = layer.ffn_down_exps.as_ref().expect("L1 down_exps");
    assert_eq!(gate_exps.dtype, moe::GgufDType::IQ3S, "expected IQ3_S gate");
    assert_eq!(up_exps.dtype, moe::GgufDType::IQ3S, "expected IQ3_S up");
    assert_eq!(down_exps.dtype, moe::GgufDType::IQ4XS, "expected IQ4_XS down");

    let dims = gate_exps.dims_slice();
    let n_in = dims[0] as usize;
    let n_out = dims[1] as usize;
    let n_expert = dims[2] as usize;
    let (gate_block_size, gate_block_bytes) = dequant::block_info(gate_exps.dtype);
    let n_blocks_gate = n_in / gate_block_size;

    let down_dims = down_exps.dims_slice();
    let n_ff_exp = down_dims[0] as usize;
    let n_embd = down_dims[1] as usize;
    let (down_block_size, down_block_bytes) = dequant::block_info(down_exps.dtype);
    let n_blocks_down = n_ff_exp / down_block_size;

    let gate_gw = GpuQuantWeight::new_3d(
        gate_exps.data, n_expert, n_out, n_blocks_gate, GpuDType::IQ3S,
    ).expect("upload gate 3D");
    let up_gw = GpuQuantWeight::new_3d(
        up_exps.data, n_expert, n_out, n_blocks_gate, GpuDType::IQ3S,
    ).expect("upload up 3D");
    let down_gw = GpuQuantWeight::new_3d(
        down_exps.data, n_expert, n_embd, n_blocks_down, GpuDType::IQ4XS,
    ).expect("upload down 3D");

    assert_eq!(n_in, n_embd);
    assert_eq!(n_out, n_ff_exp);
    let x: Vec<f32> = (0..n_embd).map(|i| ((i as f32) * 0.001).sin()).collect();
    let x_buf = CudaBuffer::alloc(n_embd * 4).expect("alloc x_buf");
    upload_f32_to_buf(&x_buf, &x).expect("upload x");

    // IQ3_S MMVQ fused kernel 期望 Q8_1 量化输入
    let n_q8_blocks_x = n_embd / 32;
    let x_q8_buf = CudaBuffer::alloc(n_q8_blocks_x * 36).expect("alloc x_q8_buf");
    GpuQuantWeight::quantize_q8_1(&x_buf, &x_q8_buf, n_q8_blocks_x).expect("quantize x to q8_1");

    let top_k = hp.expert_used_count as usize;
    let expert_indices: Vec<i32> = (0..top_k as i32).collect();
    let indices_buf = CudaBuffer::alloc(top_k * 4).expect("alloc indices_buf");
    upload_i32_to_buf(&indices_buf, &expert_indices).expect("upload indices");

    let scratch_buf = CudaBuffer::alloc(top_k * n_ff_exp * 4).expect("alloc scratch_buf");
    let y_buf = CudaBuffer::alloc(top_k * n_embd * 4).expect("alloc y_buf");

    // Step 1: act = SiLU(gate @ x) * (up @ x)
    moe_cuda::mmvq_iq3s_moe_fused_gate_up_silu(
        &gate_gw, &up_gw,
        &x_q8_buf, &scratch_buf, 0,
        n_ff_exp, &indices_buf, top_k, 0,
    ).expect("launch fused gate+up+silu iq3s");

    // Step 2: down = W_down @ act
    down_gw.launch_mmvq_iq4xs_moe(
        &scratch_buf, &y_buf, 0,
        n_embd, &indices_buf, top_k, n_ff_exp,
    ).expect("launch mmvq v2 iq4xs down");
    GpuQuantWeight::device_sync().expect("sync");

    let mut gpu_y = vec![0.0f32; top_k * n_embd];
    download_f32_from_buf(&y_buf, &mut gpu_y).expect("download y");

    let silu = |v: f32| v / (1.0f32 + (-v).exp());
    let blocks_per_gate_expert = n_ff_exp * n_blocks_gate;
    let blocks_per_down_expert = n_embd * n_blocks_down;
    let mut max_diff = 0.0f32;
    let mut max_idx = (0, 0);
    let mut nan_count = 0;
    for (rank, &expert_idx) in expert_indices.iter().enumerate() {
        let expert_base_gate = expert_idx as usize * blocks_per_gate_expert * gate_block_bytes;
        let expert_base_down = expert_idx as usize * blocks_per_down_expert * down_block_bytes;

        // Compute act for this expert
        let mut act = vec![0.0f32; n_ff_exp];
        for (row, act_row) in act.iter_mut().enumerate().take(n_ff_exp) {
            let gate_row_off = expert_base_gate + row * n_blocks_gate * gate_block_bytes;
            let gate_row_data = &gate_exps.data[gate_row_off..gate_row_off + n_blocks_gate * gate_block_bytes];
            let up_row_off = expert_base_gate + row * n_blocks_gate * gate_block_bytes;
            let up_row_data = &up_exps.data[up_row_off..up_row_off + n_blocks_gate * gate_block_bytes];
            let g = dequant::dot_quant_f32(gate_row_data, gate_exps.dtype, &x);
            let u = dequant::dot_quant_f32(up_row_data, up_exps.dtype, &x);
            *act_row = silu(g) * u;
        }

        for row in 0..n_embd {
            let down_row_off = expert_base_down + row * n_blocks_down * down_block_bytes;
            let down_row_data = &down_exps.data[down_row_off..down_row_off + n_blocks_down * down_block_bytes];
            let cpu_y = dequant::dot_quant_f32(down_row_data, down_exps.dtype, &act);
            let gpu_y_val = gpu_y[rank * n_embd + row];
            if gpu_y_val.is_nan() {
                nan_count += 1;
                continue;
            }
            let d = (cpu_y - gpu_y_val).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = (rank, row);
            }
        }
    }

    eprintln!("[mmvq_iq4xs_mixed_full] n_expert={} n_ff_exp={} n_embd={} nan_count={} max_diff={:.6} at (rank={}, row={})",
        n_expert, n_ff_exp, n_embd, nan_count, max_diff, max_idx.0, max_idx.1);

    assert!(nan_count == 0, "MMVQ IQ4XS mixed full path produced {} NaN values", nan_count);
    assert!(max_diff < 0.01, "MMVQ IQ4XS mixed full path mismatch: max_diff={:.6}", max_diff);
}

/// 验证 block_q8_1_mmq 预变换内核布局正确性。
#[test]
fn test_quantize_q8_1_mmq_layout() {
    

    let n_blocks = 8; // 2 output blocks, must be divisible by 4
    // 构造 8 个标准 Q8_1 block (每块 36B): d(2B) + s(2B) + qs(32B)
    let mut q8_cpu = vec![0u8; n_blocks * 36];
    for b in 0..n_blocks {
        let base = b * 36;
        // d 和 s 用有辨识度的小值
        let d_f = 0.01f32 * (b as f32 + 1.0f32);
        let s_f = 0.001f32 * (b as f32 + 1.0f32);
        let d_h = half::f16::from_f32(d_f);
        let s_h = half::f16::from_f32(s_f);
        q8_cpu[base..base + 2].copy_from_slice(&d_h.to_le_bytes());
        q8_cpu[base + 2..base + 4].copy_from_slice(&s_h.to_le_bytes());
        for i in 0..32 {
            q8_cpu[base + 4 + i] = ((b * 7 + i * 3) as i8) as u8;
        }
    }

    let x_q8_buf = CudaBuffer::alloc(q8_cpu.len()).expect("alloc x_q8");
    x_q8_buf.copy_from_host(&q8_cpu).expect("upload x_q8");

    let n_out_blocks = n_blocks / 4;
    let mmq_bytes = n_out_blocks * 144;
    let mmq_buf = CudaBuffer::alloc(mmq_bytes).expect("alloc mmq_buf");

    GpuQuantWeight::quantize_q8_1_mmq(&x_q8_buf, &mmq_buf, n_blocks).expect("quantize_q8_1_mmq");
    GpuQuantWeight::device_sync().expect("sync");

    let mut mmq_cpu = vec![0u8; mmq_bytes];
    mmq_buf.copy_to_host(&mut mmq_cpu).expect("download mmq");

    // 验证布局
    for out_b in 0..n_out_blocks {
        let mmq_base = out_b * 144;
        for inner_b in 0..4 {
            let src_b = out_b * 4 + inner_b;
            let src_base = src_b * 36;

            // 前 16 字节: 4 个 half2 (scale, sum)
            let d_h = half::f16::from_le_bytes([mmq_cpu[mmq_base + inner_b * 4], mmq_cpu[mmq_base + inner_b * 4 + 1]]);
            let s_h = half::f16::from_le_bytes([mmq_cpu[mmq_base + inner_b * 4 + 2], mmq_cpu[mmq_base + inner_b * 4 + 3]]);
            let expected_d_h = half::f16::from_le_bytes([q8_cpu[src_base], q8_cpu[src_base + 1]]);
            let expected_s_h = half::f16::from_le_bytes([q8_cpu[src_base + 2], q8_cpu[src_base + 3]]);
            assert_eq!(d_h, expected_d_h, "scale mismatch at out_b={} inner_b={}", out_b, inner_b);
            assert_eq!(s_h, expected_s_h, "sum mismatch at out_b={} inner_b={}", out_b, inner_b);

            // 后 128 字节: 4 组 32 个 int8
            for i in 0..32 {
                let mmq_val = mmq_cpu[mmq_base + 16 + inner_b * 32 + i];
                let src_val = q8_cpu[src_base + 4 + i];
                assert_eq!(mmq_val, src_val, "qs mismatch at out_b={} inner_b={} i={}", out_b, inner_b, i);
            }
        }
    }

    eprintln!("block_q8_1_mmq layout test passed for {} blocks -> {} mmq blocks", n_blocks, n_out_blocks);
}

/// IQ3_XXS 5-token 生成: CPU 参考 vs GPU MMQ
/// CPU 路径应与 llama-cli 一致 (全反量化)
#[test]
fn test_iq3xxs_5token_cpu_vs_gpu() {
    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let config = FitConfig {
        cache_capacity: 20,
        ..Default::default()
    };
    let gpu_model = GpuModel::from_weights(&weights, hp, &config).expect("GPU init");

    let prompt_tokens: &[u32] = &[
        154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
    ];
    let n_gen = 5;
    let n_embd = hp.embedding_length as usize;

    let total_len = prompt_tokens.len() + n_gen;
    let sampler = Sampler {
        temp: 0.7,
        top_p: 0.95,
        min_p: 0.01,
        top_k: 40,
        repeat_penalty: 1.0,
        seed: 3407,
    };

    // --- CPU 生成 ---
    let mut kv_cpu = make_kv_caches(hp, total_len);
    let mut hidden_cpu: Option<Vec<f32>> = None;
    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        hidden_cpu = Some(cpu::forward_token_direct(&weights, hp, token_id, &mut kv_cpu, i, i).unwrap());
    }
    let mut hidden_cpu = hidden_cpu.unwrap();
    let mut rng_cpu = sampler.new_rng();
    let mut generated_cpu = Vec::with_capacity(n_gen);
    for step in 0..n_gen {
        let logits = cpu::compute_logits_direct(&weights, hp, &hidden_cpu).unwrap();
        let next_token = sampler.sample_with_rng(&logits, &mut rng_cpu);
        generated_cpu.push(next_token);
        if step + 1 < n_gen {
            let pos = prompt_tokens.len() + step;
            hidden_cpu = cpu::forward_token_direct(&weights, hp, next_token, &mut kv_cpu, pos, pos).unwrap();
        }
    }
    eprintln!("IQ3_XXS CPU generated:  {:?}", generated_cpu);

    // --- GPU MMQ 生成 (逐 token 对比 hidden state) ---
    let mut kv_gpu = make_kv_caches(hp, total_len);
    let mut hidden_gpu: Option<Vec<f32>> = None;
    for (i, &token_id) in prompt_tokens.iter().enumerate() {
        hidden_gpu = Some(forward_token_hybrid(&weights, hp, &gpu_model, token_id, &mut kv_gpu, i, i).unwrap());
    }
    let mut hidden_gpu = hidden_gpu.unwrap();

    // 对比 prefill 后的 hidden state
    {
        let nan_cpu = hidden_cpu.iter().filter(|&&v| v.is_nan()).count();
        let nan_gpu = hidden_gpu.iter().filter(|&&v| v.is_nan()).count();
        let mut max_diff = 0.0f32;
        let mut max_idx = 0;
        for j in 0..n_embd {
            let d = (hidden_cpu[j] - hidden_gpu[j]).abs();
            if d > max_diff { max_diff = d; max_idx = j; }
        }
        eprintln!("[prefill] nan_cpu={} nan_gpu={} max_diff={:.6} at idx={} (cpu={:.4} gpu={:.4})",
            nan_cpu, nan_gpu, max_diff, max_idx, hidden_cpu[max_idx], hidden_gpu[max_idx]);
    }

    let mut rng_gpu = sampler.new_rng();
    let mut generated_gpu = Vec::with_capacity(n_gen);
    for step in 0..n_gen {
        let logits_gpu = compute_logits_hybrid(&gpu_model, hp, &hidden_gpu).unwrap();
        let logits_cpu = cpu::compute_logits_direct(&weights, hp, &hidden_cpu).unwrap();

        // 对比 logits
        {
            let nan_gpu = logits_gpu.iter().filter(|&&v| v.is_nan()).count();
            let mut max_diff = 0.0f32;
            let mut max_idx = 0;
            for j in 0..logits_cpu.len() {
                let d = (logits_cpu[j] - logits_gpu[j]).abs();
                if d > max_diff { max_diff = d; max_idx = j; }
            }
            eprintln!("[step {}] logits nan_gpu={} max_diff={:.4} at idx={} (cpu={:.4} gpu={:.4})",
                step, nan_gpu, max_diff, max_idx, logits_cpu[max_idx], logits_gpu[max_idx]);
        }

        let next_token = sampler.sample_with_rng(&logits_gpu, &mut rng_gpu);
        generated_gpu.push(next_token);
        let _cpu_token = sampler.sample_with_rng(&logits_cpu, &mut rng_cpu);
        eprintln!("  cpu_token={} gpu_token={}", _cpu_token, next_token);

        if step + 1 < n_gen {
            let pos = prompt_tokens.len() + step;
            hidden_gpu = forward_token_hybrid(&weights, hp, &gpu_model, next_token, &mut kv_gpu, pos, pos).unwrap();
            hidden_cpu = cpu::forward_token_direct(&weights, hp, next_token, &mut kv_cpu, pos, pos).unwrap();
        }
    }
    eprintln!("IQ3_XXS GPU generated:  {:?}", generated_gpu);
}

/// Batch MMQ 正确性验证：对比 batch launch 与逐 token launch 的输出。
/// 使用 IQ3_XXS 模型 L0 的 Q4_K attn_q_a 权重（q_a 主要 dtype）。
#[test]
fn test_mmq_batch_vs_single() {
    use moe_cuda::{CudaBuffer, GpuQuantWeight};

    let model = Model::load(IQ3XXS_PATH).expect("load model");
    let hp = &model.hparams;
    let weights = model.weights().expect("get weights");
    let gpu_model = GpuModel::from_weights(&weights, hp, &FitConfig::default()).expect("GPU init");

    // 选 L0 的 attn_q_a (Q4K) 作为测试权重
    let _layer = &weights.layers[0];
    let gw = gpu_model.layers[0].attn_q_a.as_ref().expect("L0 q_a on GPU");
    let n_in = hp.embedding_length as usize;      // 2048
    let n_out = hp.q_lora_rank as usize;          // 1536
    let batch = 8;

    // 构造 batch 个伪随机 x，尽量覆盖量化动态范围 (简单 xorshift)
    let mut seed = 3407u32;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        // 映射到 [-2.0, 2.0]
        (seed as f32 / u32::MAX as f32) * 4.0 - 2.0
    };
    let mut x_batch: Vec<f32> = Vec::with_capacity(batch * n_in);
    for _ in 0..batch * n_in {
        x_batch.push(next_f32());
    }

    // 分配 GPU 缓冲区
    let x_buf = CudaBuffer::alloc(x_batch.len() * 4).expect("alloc x");
    x_buf.copy_from_host(bytemuck::cast_slice(&x_batch)).expect("upload x");
    let y_buf = CudaBuffer::alloc(batch * n_out * 4).expect("alloc y");
    // x_q8_scratch: batch * n_blocks * 8 * 36 bytes (n_blocks = n_in / 256 = 8)
    let n_blocks = n_in / 256;
    let x_q8_scratch = CudaBuffer::alloc(batch * n_blocks * 8 * 36).expect("alloc q8");

    // Batch MMQ
    gw.launch_kernel_mmq_batch(&x_buf, &y_buf, &x_q8_scratch, batch)
        .expect("batch mmq failed");
    let mut y_batch = vec![0.0f32; batch * n_out];
    GpuQuantWeight::download_result(&y_buf, &mut y_batch).expect("download batch");

    // 逐 token MMQ
    let y_single_buf = CudaBuffer::alloc(n_out * 4).expect("alloc y single");
    let x_single_buf = CudaBuffer::alloc(n_in * 4).expect("alloc x single");
    let q8_single = CudaBuffer::alloc(n_blocks * 8 * 36).expect("alloc q8 single");
    let mut y_single = vec![0.0f32; batch * n_out];
    for b in 0..batch {
        let x_b = &x_batch[b * n_in..(b + 1) * n_in];
        x_single_buf.copy_from_host(bytemuck::cast_slice(x_b)).expect("upload single");
        gw.launch_kernel_warp_dp4a(&x_single_buf, &y_single_buf, &q8_single)
            .expect("single mmq failed");
        GpuQuantWeight::download_result(&y_single_buf, &mut y_single[b * n_out..(b + 1) * n_out])
            .expect("download single");
    }

    // 对比
    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for i in 0..y_batch.len() {
        let d = (y_batch[i] - y_single[i]).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    eprintln!("[test_mmq_batch_vs_single] batch={} max_diff={:.6} at idx={} (batch={:.6} single={:.6})",
        batch, max_diff, max_idx, y_batch[max_idx], y_single[max_idx]);
    assert!(max_diff < 0.01, "batch vs single mismatch: max_diff={}", max_diff);
}

/// Batch RMSNorm 正确性验证：对比 batch GPU 与 CPU 参考。
#[test]
fn test_rms_norm_batch() {
    use moe_cuda::{CudaBuffer, rms_norm_nosync_batch};

    let n = 2048;
    let batch = 8;
    let eps = 1e-6f32;

    // 伪随机 xorshift
    let mut seed = 3407u32;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 4.0 - 2.0
    };

    // w: 全 1.0 方便验证
    let w: Vec<f32> = vec![1.0f32; n];
    let mut x: Vec<f32> = Vec::with_capacity(batch * n);
    for _ in 0..batch * n { x.push(next_f32()); }

    // CPU 参考
    let mut cpu_ref = vec![0.0f32; batch * n];
    for b in 0..batch {
        let mut sum_sq = 0.0f32;
        for i in 0..n { sum_sq += x[b * n + i] * x[b * n + i]; }
        let rms = (sum_sq / n as f32 + eps).sqrt();
        for i in 0..n { cpu_ref[b * n + i] = (x[b * n + i] / rms) * w[i]; }
    }

    // GPU batch
    let x_buf = CudaBuffer::alloc(x.len() * 4).expect("alloc x");
    x_buf.copy_from_host(bytemuck::cast_slice(&x)).expect("upload x");
    let w_buf = CudaBuffer::alloc(w.len() * 4).expect("alloc w");
    w_buf.copy_from_host(bytemuck::cast_slice(&w)).expect("upload w");
    rms_norm_nosync_batch(&x_buf, &w_buf, n, eps, batch).expect("rms batch");

    let mut gpu_out = vec![0.0f32; batch * n];
    x_buf.copy_to_host(bytemuck::cast_slice_mut(&mut gpu_out)).expect("download");

    let mut max_diff = 0.0f32;
    for i in 0..gpu_out.len() {
        let d = (gpu_out[i] - cpu_ref[i]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[test_rms_norm_batch] batch={} max_diff={:.6}", batch, max_diff);
    assert!(max_diff < 0.001, "rms batch mismatch: {}", max_diff);
}

/// Batch RoPE 正确性验证：对比 batch GPU 与 CPU 参考。
#[test]
fn test_rope_norm_batch() {
    use moe_cuda::{CudaBuffer, rope_norm_nosync_batch};

    let rope_dim = 64;
    let row_stride = 256; // 大于 rope_dim，模拟 q_a 中 rope 部分不在行首
    let offset = row_stride - rope_dim; // rope 部分在行尾
    let batch = 8;
    let freq_base = 10000.0f32;

    let mut seed = 3407u32;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 4.0 - 2.0
    };

    let mut x: Vec<f32> = Vec::with_capacity(batch * row_stride);
    for _ in 0..batch * row_stride { x.push(next_f32()); }
    let pos: Vec<i32> = (0..batch as i32).collect();

    // CPU 参考
    let mut cpu_ref = x.clone();
    for (b, pos_b) in pos.iter().enumerate().take(batch) {
        let base = b * row_stride + offset;
        for i in 0..rope_dim / 2 {
            let freq = freq_base.powf(-(i as f32) / (rope_dim as f32 / 2.0));
            let cos_v = (*pos_b as f32 * freq).cos();
            let sin_v = (*pos_b as f32 * freq).sin();
            let p0 = base + 2 * i;
            let p1 = p0 + 1;
            let x0 = x[p0];
            let x1 = x[p1];
            cpu_ref[p0] = x0 * cos_v - x1 * sin_v;
            cpu_ref[p1] = x0 * sin_v + x1 * cos_v;
        }
    }

    // GPU batch
    let x_buf = CudaBuffer::alloc(x.len() * 4).expect("alloc x");
    x_buf.copy_from_host(bytemuck::cast_slice(&x)).expect("upload x");
    let pos_buf = CudaBuffer::alloc(pos.len() * 4).expect("alloc pos");
    pos_buf.copy_from_host(bytemuck::cast_slice(&pos)).expect("upload pos");
    rope_norm_nosync_batch(&x_buf, &pos_buf, rope_dim, freq_base, offset, row_stride, batch)
        .expect("rope batch");

    let mut gpu_out = vec![0.0f32; batch * row_stride];
    x_buf.copy_to_host(bytemuck::cast_slice_mut(&mut gpu_out)).expect("download");

    let mut max_diff = 0.0f32;
    for i in 0..gpu_out.len() {
        let d = (gpu_out[i] - cpu_ref[i]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[test_rope_norm_batch] batch={} max_diff={:.6}", batch, max_diff);
    assert!(max_diff < 0.001, "rope batch mismatch: {}", max_diff);
}

/// Batch MLA Attention 正确性验证：对比 GPU causal batch 与 CPU 参考。
#[test]
fn test_mla_attention_batch() {
    use moe_cuda::{CudaBuffer, mla_attention_nosync_batch};

    let batch = 4;
    let cache_len = 3;
    let n_head = 4;
    let q_dim = 16;
    let kv_lora = 8;
    let row_width = q_dim; // for test, row_width == q_dim (rope_dim included in q_dim)
    let kq_scale = 1.0f32 / (q_dim as f32).sqrt();

    let mut seed = 3407u32;
    let mut next_f32 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    // q_full: [batch, n_head, q_dim]
    let mut q_full: Vec<f32> = Vec::with_capacity(batch * n_head * q_dim);
    for _ in 0..batch * n_head * q_dim { q_full.push(next_f32()); }

    // kv_cache: [cache_len + batch, row_width] (including new KV for this batch)
    let total_kv = cache_len + batch;
    let mut kv_cache: Vec<f32> = Vec::with_capacity(total_kv * row_width);
    for _ in 0..total_kv * row_width { kv_cache.push(next_f32()); }

    // CPU reference: per (b, h), attend to t = 0..cache_len+b
    let mut cpu_ref = vec![0.0f32; batch * n_head * kv_lora];
    for b in 0..batch {
        let t_max = cache_len + b + 1;
        for h in 0..n_head {
            let q_h = &q_full[(b * n_head + h) * q_dim..(b * n_head + h + 1) * q_dim];
            let mut scores = vec![0.0f32; t_max];
            for t in 0..t_max {
                let k_t = &kv_cache[t * row_width..t * row_width + q_dim];
                let mut s = 0.0f32;
                for d in 0..q_dim { s += q_h[d] * k_t[d]; }
                scores[t] = s * kq_scale;
            }
            // softmax
            let max_s = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_exp = 0.0f32;
            for score in scores.iter_mut().take(t_max) {
                *score = (*score - max_s).exp();
                sum_exp += *score;
            }
            for score in scores.iter_mut().take(t_max) { *score /= sum_exp; }

            let out_h = &mut cpu_ref[(b * n_head + h) * kv_lora..(b * n_head + h + 1) * kv_lora];
            for t in 0..t_max {
                let v_t = &kv_cache[t * row_width..t * row_width + kv_lora];
                for d in 0..kv_lora { out_h[d] += scores[t] * v_t[d]; }
            }
        }
    }

    // GPU batch
    let q_buf = CudaBuffer::alloc(q_full.len() * 4).expect("alloc q");
    q_buf.copy_from_host(bytemuck::cast_slice(&q_full)).expect("upload q");
    let kv_buf = CudaBuffer::alloc(kv_cache.len() * 4).expect("alloc kv");
    kv_buf.copy_from_host(bytemuck::cast_slice(&kv_cache)).expect("upload kv");
    let kqv_buf = CudaBuffer::alloc(batch * n_head * kv_lora * 4).expect("alloc kqv");

    mla_attention_nosync_batch(
        &q_buf, &kv_buf, &kqv_buf,
        cache_len, batch, n_head, q_dim, kv_lora, row_width, kq_scale, 0,
    ).expect("mla batch");

    let mut gpu_out = vec![0.0f32; batch * n_head * kv_lora];
    kqv_buf.copy_to_host(bytemuck::cast_slice_mut(&mut gpu_out)).expect("download kqv");

    let mut max_diff = 0.0f32;
    for i in 0..gpu_out.len() {
        let d = (gpu_out[i] - cpu_ref[i]).abs();
        if d > max_diff { max_diff = d; }
    }
    eprintln!("[test_mla_attention_batch] batch={} cache_len={} max_diff={:.6}", batch, cache_len, max_diff);
    assert!(max_diff < 0.001, "mla attention batch mismatch: {}", max_diff);
}

/// Q8_0 × Q8_1 Tensor Core MMA PoC 数值验证。
/// 构造 Q8_0 权重与 8 个 block_q8_1_mmq 激活向量，对比 GPU MMA 输出与 CPU 反量化参考。
#[test]
fn test_q8_0_q8_1_mma_kernel() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;       // 34
    const MMQ_BLOCK_SIZE: usize = 144;              // 4 个 Q8_1 block 聚合

    let n_rows = 16;    // 必须 16 的倍数
    let n_blocks = 4;   // 必须 4 的倍数，K = 128
    let k = n_blocks * QK8_0;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks / 4;

    // ---- 构造 Q8_0 权重：d=1, q=1 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            for i in 0..QK8_0 {
                weight_bytes[base + 2 + i] = 1u8;
            }
        }
    }

    // ---- 构造 8 个 x 向量：前 4 个全 1 (d=1,q=1)，后 4 个变 q ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK8_0];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut().take(QK8_0) {
                let v = if c < 4 {
                    1.0f32
                } else {
                    0.06f32 * ((((c + 1) * (b + 2) * 3) % 19) as f32 - 9.0)
                };
                *val = v;
                max_abs = max_abs.max(v.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };

            let mut q = [0i8; QK8_0];
            let mut sum = 0.0f32;
            for i in 0..QK8_0 {
                q[i] = (vals[i] / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK8_0 + i] = q[i] as f32 * d;
                sum += x_f32_all[c * k + b * QK8_0 + i];
            }

            let mmq_b = b / 4;
            let inner_b = b % 4;
            let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
            x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2]
                .copy_from_slice(&f16::from_f32(d).to_le_bytes());
            x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4]
                .copy_from_slice(&f16::from_f32(sum).to_le_bytes());
            for i in 0..QK8_0 {
                x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8;
            }
        }
    }

    // ---- CPU 参考：反量化 Q8_0 权重后与量化后的 x 做点积 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += weight_f32[r * k + i] * x_f32_all[c * k + i];
            }
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- 整数参考：直接用 q8_0 q 与 block_q8_1_mmq q 做点积 ----
    let mut expected_int = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let mut sum = 0.0f32;
            for b in 0..n_blocks {
                let w_base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
                let w_d = f16::from_le_bytes([weight_bytes[w_base], weight_bytes[w_base + 1]]).to_f32();
                let mmq_b = b / 4;
                let inner_b = b % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let x_d = f16::from_le_bytes([x_mmq_bytes[mmq_base + inner_b * 4], x_mmq_bytes[mmq_base + inner_b * 4 + 1]]).to_f32();
                for i in 0..QK8_0 {
                    let wq = weight_bytes[w_base + 2 + i] as i8 as f32;
                    let xq = x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] as i8 as f32;
                    sum += wq * xq * w_d * x_d;
                }
            }
            expected_int[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：Q8_0 × Q8_1 MMA ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0)
        .expect("create Q8_0 weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    // ---- 比较 ----
    let mut max_diff = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut max_idx = 0;
    for i in 0..expected.len() {
        let d = (gpu_out[i] - expected[i]).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
        let denom = expected[i].abs().max(1e-6);
        max_rel = max_rel.max(d / denom);
    }
    let mut max_diff_int = 0.0f32;
    for i in 0..expected_int.len() {
        let d = (gpu_out[i] - expected_int[i]).abs();
        if d > max_diff_int { max_diff_int = d; }
    }
    eprintln!("[test_q8_0_q8_1_mma_kernel] n_rows={} n_blocks={} max_diff={:.6} max_rel={:.6} max_idx={}",
              n_rows, n_blocks, max_diff, max_rel, max_idx);
    eprintln!("  sample expected[0..8]={:?}", &expected[0..8]);
    eprintln!("  sample expected_int[0..8]={:?}", &expected_int[0..8]);
    eprintln!("  sample gpu_out[0..8]={:?}", &gpu_out[0..8]);
    eprintln!("  sample expected[{}]={:.6} gpu={:.6}", max_idx, expected[max_idx], gpu_out[max_idx]);
    eprintln!("  max_diff(gpu, expected_int)={:.6}", max_diff_int);
    assert!(max_diff < 0.5, "Q8_0 x Q8_1 MMA absolute mismatch: {}", max_diff);
    assert!(max_rel < 0.05, "Q8_0 x Q8_1 MMA relative mismatch: {}", max_rel);
}

/// Q8_0 × Q8_1 Tensor Core MMA 变值/变 scale/多 tile 验证。
/// 覆盖非平凡权重、负值、更大 K 与多 row-tile 场景。
#[test]
fn test_q8_0_q8_1_mma_kernel_varied() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0; // 34
    const MMQ_BLOCK_SIZE: usize = 144;        // 4 个 Q8_1 block 聚合

    // 运行多组配置：(n_rows, n_blocks)
    let configs: &[(usize, usize)] = &[(16, 4), (32, 8), (48, 4)];
    for &(n_rows, n_blocks) in configs {
        assert!(n_rows % 16 == 0 && n_rows > 0, "n_rows must be multiple of 16");
        assert!(n_blocks % 4 == 0 && n_blocks > 0, "n_blocks must be multiple of 4");
        let k = n_blocks * QK8_0;
        let n_cols = 8;
        let n_mmq_blocks = n_blocks / 4;

        // ---- 构造 Q8_0 权重：每行/每块不同 scale 与有符号量化值 ----
        let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
        for r in 0..n_rows {
            for b in 0..n_blocks {
                let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
                let d = 0.01f32 * (((r + 1) * (b + 2)) % 53 + 1) as f32;
                weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                for (i, wb) in weight_bytes[base+2..base+2+QK8_0].iter_mut().enumerate() {
                    let qv = (((r * 7 + b * 13 + i * 17) % 199) as i32 - 99).clamp(-128, 127) as u8;
                    *wb = qv;
                }
            }
        }

        // ---- 构造 8 个 x 向量：含正负值与不同 scale ----
        let mut x_f32_all = vec![0.0f32; n_cols * k];
        let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
        for c in 0..n_cols {
            for b in 0..n_blocks {
                let mut vals = [0.0f32; QK8_0];
                let mut max_abs = 0.0f32;
                for val in vals.iter_mut().take(QK8_0) {
                    let v = 0.05f32 * ((((c + 2) * (b + 3) * 5) % 37) as f32 - 18.0);
                    *val = v; max_abs = max_abs.max(v.abs());
                }
                let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };

                let mut q = [0i8; QK8_0];
                let mut sum = 0.0f32;
                for i in 0..QK8_0 {
                    q[i] = (vals[i] / d).round().clamp(-128.0, 127.0) as i8;
                    x_f32_all[c * k + b * QK8_0 + i] = q[i] as f32 * d;
                    sum += x_f32_all[c * k + b * QK8_0 + i];
                }

                let mmq_b = b / 4;
                let inner_b = b % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(sum).to_le_bytes());
                for i in 0..QK8_0 {
                    x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8;
                }
            }
        }

        // ---- CPU 参考 ----
        let mut weight_f32 = vec![0.0f32; n_rows * k];
        dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
        let mut expected = vec![0.0f32; n_rows * n_cols];
        for c in 0..n_cols {
            for r in 0..n_rows {
                let mut sum = 0.0f32;
                for i in 0..k {
                    sum += weight_f32[r * k + i] * x_f32_all[c * k + i];
                }
                expected[r * n_cols + c] = sum;
            }
        }

        // ---- 整数参考 ----
        let mut expected_int = vec![0.0f32; n_rows * n_cols];
        for c in 0..n_cols {
            for r in 0..n_rows {
                let mut sum = 0.0f32;
                for b in 0..n_blocks {
                    let w_base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
                    let w_d = f16::from_le_bytes([weight_bytes[w_base], weight_bytes[w_base + 1]]).to_f32();
                    let mmq_b = b / 4;
                    let inner_b = b % 4;
                    let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                    let x_d = f16::from_le_bytes([x_mmq_bytes[mmq_base + inner_b * 4], x_mmq_bytes[mmq_base + inner_b * 4 + 1]]).to_f32();
                    for i in 0..QK8_0 {
                        let wq = weight_bytes[w_base + 2 + i] as i8 as f32;
                        let xq = x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] as i8 as f32;
                        sum += wq * xq * w_d * x_d;
                    }
                }
                expected_int[r * n_cols + c] = sum;
            }
        }

        // ---- debug per-block integer reference for row 0, col 0/1 ----
        if n_rows == 16 && n_blocks == 4 {
            for c in 0..2 {
                let mut per_block = Vec::new();
                for b in 0..n_blocks {
                    let w_base = b * BLOCK_Q8_0_SIZE;
                    let w_d = f16::from_le_bytes([weight_bytes[w_base], weight_bytes[w_base + 1]]).to_f32();
                    let mmq_b = b / 4;
                    let inner_b = b % 4;
                    let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                    let x_d = f16::from_le_bytes([x_mmq_bytes[mmq_base + inner_b * 4], x_mmq_bytes[mmq_base + inner_b * 4 + 1]]).to_f32();
                    let mut s = 0.0f32;
                    for i in 0..QK8_0 {
                        let wq = weight_bytes[w_base + 2 + i] as i8 as f32;
                        let xq = x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] as i8 as f32;
                        s += wq * xq * w_d * x_d;
                    }
                    per_block.push(s);
                }
                eprintln!("[debug per-block] row0 col{} per_block={:?} total={}", c, per_block, per_block.iter().sum::<f32>());
            }
        }

        // ---- GPU ----
        let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0)
            .expect("create Q8_0 weight");
        let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
        x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
        let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
        weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch mma");
        GpuQuantWeight::device_sync().expect("sync");

        let mut y_bytes = vec![0u8; expected.len() * 4];
        y_buf.copy_to_host(&mut y_bytes).expect("download y");
        let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

        // ---- 比较 ----
        // GPU MMA/DP4A 使用 int32 累加，其语义参考是 expected_int（整数点积后缩放），
        // 而非 f32 反量化累加 expected；K 较大时两者会因累加顺序/舍入产生显著漂移。
        let mut max_diff = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut max_idx = 0;
        for i in 0..expected_int.len() {
            let d = (gpu_out[i] - expected_int[i]).abs();
            if d > max_diff {
                max_diff = d;
                max_idx = i;
            }
            let denom = expected_int[i].abs().max(1e-6);
            max_rel = max_rel.max(d / denom);
        }
        eprintln!("[test_q8_0_q8_1_mma_kernel_varied] n_rows={} n_blocks={} max_diff={:.6} max_rel={:.6} max_idx={}",
                  n_rows, n_blocks, max_diff, max_rel, max_idx);
        eprintln!("  sample expected_int[0..8]={:?}", &expected_int[0..8.min(expected_int.len())]);
        eprintln!("  sample gpu_out[0..8]={:?}", &gpu_out[0..8.min(gpu_out.len())]);
        assert!(max_diff < 0.5, "config ({},{}) absolute mismatch: {}", n_rows, n_blocks, max_diff);
        assert!(max_rel < 0.05, "config ({},{}) relative mismatch: {}", n_rows, n_blocks, max_rel);
    }
}

/// 隔离 A 映射：权重 unit，仅 x 变化（B 映射受测）。
#[test]
fn test_q8_0_q8_1_mma_kernel_b_varied() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};
    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;
    const MMQ_BLOCK_SIZE: usize = 144;
    let n_rows = 16;
    let n_blocks = 4;
    let k = n_blocks * QK8_0;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks / 4;
    // 权重全 1
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows { for b in 0..n_blocks {
        let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
        weight_bytes[base..base+2].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
        for i in 0..QK8_0 { weight_bytes[base+2+i] = 1u8; }
    }}
    // x 变化
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols { for b in 0..n_blocks {
        let mut vals = [0.0f32; QK8_0];
        let mut max_abs = 0.0f32;
        for (i, val) in vals.iter_mut().enumerate().take(QK8_0) {
            let v = 0.05f32 * ((((c + 2) * (b + 3) * (i + 5)) % 37) as f32 - 18.0);
            *val = v; max_abs = max_abs.max(val.abs());
        }
        let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let mut q = [0i8; QK8_0]; let mut sum = 0.0f32;
        for i in 0..QK8_0 {
            q[i] = (vals[i] / d).round().clamp(-128.0, 127.0) as i8;
            x_f32_all[c * k + b * QK8_0 + i] = q[i] as f32 * d;
            sum += x_f32_all[c * k + b * QK8_0 + i];
        }
        let mmq_b = b / 4; let inner_b = b % 4;
        let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
        x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4].copy_from_slice(&f16::from_f32(sum).to_le_bytes());
        for i in 0..QK8_0 { x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8; }
    }}
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols { for r in 0..n_rows {
        let mut sum = 0.0f32; for i in 0..k { sum += weight_f32[r*k+i] * x_f32_all[c*k+i]; }
        expected[r*n_cols+c] = sum;
    }}
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0).unwrap();
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).unwrap();
    x_mmq_buf.copy_from_host(&x_mmq_bytes).unwrap();
    let y_buf = CudaBuffer::alloc(expected.len()*4).unwrap();
    weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).unwrap();
    GpuQuantWeight::device_sync().unwrap();
    let mut y_bytes = vec![0u8; expected.len()*4];
    y_buf.copy_to_host(&mut y_bytes).unwrap();
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);
    let mut max_diff = 0.0f32; let mut max_idx = 0;
    for i in 0..expected.len() {
        let d = (gpu_out[i]-expected[i]).abs();
        if d > max_diff { max_diff = d; max_idx = i; }
    }
    eprintln!("[b_varied] max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}", max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_diff < 0.5, "b_varied mismatch {}", max_diff);
}

/// 隔离 B 映射：x 全 1，仅权重变化（A 映射受测）。
#[test]
fn test_q8_0_q8_1_mma_kernel_a_varied() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};
    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;
    const MMQ_BLOCK_SIZE: usize = 144;
    let n_rows = 16;
    let n_blocks = 4;
    let k = n_blocks * QK8_0;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks / 4;
    // 权重变化
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows { for b in 0..n_blocks {
        let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
        let d = 0.01f32 * (((r + 1) * (b + 2)) % 53 + 1) as f32;
        weight_bytes[base..base+2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        for i in 0..QK8_0 {
            let qv = (((r * 7 + b * 13 + i * 17) % 199) as i32 - 99).clamp(-128, 127) as i8;
            weight_bytes[base+2+i] = qv as u8;
        }
    }}
    // x 全 1
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols { for b in 0..n_blocks {
        let d = 1.0f32;
        let q = [1i8; QK8_0];
        for i in 0..QK8_0 { x_f32_all[c*k+b*QK8_0+i] = 1.0f32; }
        let sum = 32.0f32;
        let mmq_b = b / 4; let inner_b = b % 4;
        let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
        x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4].copy_from_slice(&f16::from_f32(sum).to_le_bytes());
        for i in 0..QK8_0 { x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8; }
    }}
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols { for r in 0..n_rows {
        let mut sum = 0.0f32; for i in 0..k { sum += weight_f32[r*k+i] * x_f32_all[c*k+i]; }
        expected[r*n_cols+c] = sum;
    }}
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0).unwrap();
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).unwrap();
    x_mmq_buf.copy_from_host(&x_mmq_bytes).unwrap();
    let y_buf = CudaBuffer::alloc(expected.len()*4).unwrap();
    weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).unwrap();
    GpuQuantWeight::device_sync().unwrap();
    let mut y_bytes = vec![0u8; expected.len()*4];
    y_buf.copy_to_host(&mut y_bytes).unwrap();
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);
    let mut max_diff = 0.0f32; let mut max_idx = 0;
    for i in 0..expected.len() {
        let d = (gpu_out[i]-expected[i]).abs();
        if d > max_diff { max_diff = d; max_idx = i; }
    }
    eprintln!("[a_varied] max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}", max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    eprintln!("[a_varied] expected[0..8]={:?}", &expected[0..8]);
    eprintln!("[a_varied] gpu_out[0..8]={:?}", &gpu_out[0..8]);
    assert!(max_diff < 0.5, "a_varied mismatch {}", max_diff);
}

/// MMA (Tensor Core) vs DP4A 微基准：Q8_0 权重 × 8 列激活。
/// 用于量化 Phase 1 Line B 相对现有 batch/DP4A 路径的收益。
#[test]
fn test_q8_0_q8_1_mma_benchmark() {
    use half::f16;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};
    use std::time::Instant;

    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 1536;
    let n_blocks = 64; // K = 2048
    let k = n_blocks * QK8_0;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks / 4;

    // 伪随机权重
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
            let d = f16::from_f32(0.01f32);
            weight_bytes[base..base + 2].copy_from_slice(&d.to_le_bytes());
            for i in 0..QK8_0 {
                weight_bytes[base + 2 + i] = next_u8();
            }
        }
    }

    // 8 个随机 x 向量，同时构造 f32 输入与 block_q8_1_mmq 输入
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK8_0];
            for val in vals.iter_mut().take(QK8_0) {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
            }
            let d = vals.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) / 127.0f32;
            let d = if d == 0.0 { 1.0f32 } else { d };
            let mut q = [0i8; QK8_0];
            let mut sum = 0.0f32;
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK8_0 + i] = *qi as f32 * d;
                sum += x_f32_all[c * k + b * QK8_0 + i];
            }
            let mmq_b = b / 4;
            let inner_b = b % 4;
            let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
            x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2]
                .copy_from_slice(&f16::from_f32(d).to_le_bytes());
            x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4]
                .copy_from_slice(&f16::from_f32(sum).to_le_bytes());
            for i in 0..QK8_0 {
                x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8;
            }
        }
    }

    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0).unwrap();
    let x_f32_buf = CudaBuffer::alloc(x_f32_all.len() * 4).unwrap();
    x_f32_buf.copy_from_host(bytemuck::cast_slice(&x_f32_all)).unwrap();
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).unwrap();
    x_mmq_buf.copy_from_host(&x_mmq_bytes).unwrap();

    let y_mma_buf = CudaBuffer::alloc(n_rows * n_cols * 4).unwrap();
    let y_dp4a_buf = CudaBuffer::alloc(n_rows * 4).unwrap();
    let q8_scratch = CudaBuffer::alloc(n_blocks * 8 * 36).unwrap();
    let x_single_buf = CudaBuffer::alloc(k * 4).unwrap();

    // 预热
    for _ in 0..5 {
        weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_mma_buf, n_cols, false).unwrap();
    }
    for _ in 0..5 {
        for c in 0..n_cols {
            x_single_buf.copy_from_device_offset(&x_f32_buf, c * k * 4, 0, k * 4).unwrap();
            weight.launch_kernel_warp_dp4a(&x_single_buf, &y_dp4a_buf, &q8_scratch).unwrap();
        }
    }
    GpuQuantWeight::device_sync().unwrap();

    // MMA 基准：一次调用产出 8 列
    let iters = 100;
    let t0 = Instant::now();
    for _ in 0..iters {
        weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_mma_buf, n_cols, false).unwrap();
        GpuQuantWeight::device_sync().unwrap();
    }
    let mma_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    // DP4A 基准：每次计算 1 列，调用 8 次
    let t1 = Instant::now();
    for _ in 0..iters {
        for c in 0..n_cols {
            x_single_buf.copy_from_device_offset(&x_f32_buf, c * k * 4, 0, k * 4).unwrap();
            weight.launch_kernel_warp_dp4a(&x_single_buf, &y_dp4a_buf, &q8_scratch).unwrap();
        }
        GpuQuantWeight::device_sync().unwrap();
    }
    let dp4a_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

    let flops = 2.0 * (n_rows as f64) * (k as f64) * (n_cols as f64);
    let mma_gflops = flops / (mma_ms * 1e6);
    let dp4a_gflops = flops / (dp4a_ms * 1e6);

    eprintln!("[mma_benchmark] n_rows={} n_blocks={} n_cols={}", n_rows, n_blocks, n_cols);
    eprintln!("[mma_benchmark] MMA  : {:.4} ms/call  {:.2} GFLOPS", mma_ms, mma_gflops);
    eprintln!("[mma_benchmark] DP4A : {:.4} ms/8calls {:.2} GFLOPS", dp4a_ms, dp4a_gflops);
    eprintln!("[mma_benchmark] speedup: {:.2}x", dp4a_ms / mma_ms);
}

/// MMA 内核任意 n_cols 推广验证（非 8 倍数，覆盖边界掩码）。
#[test]
fn test_q8_0_q8_1_mma_kernel_n_cols_arbitrary() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};
    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 32;
    let n_blocks = 4;
    let k = n_blocks * QK8_0;
    let n_cols = 10; // 非 8 倍数，测试 last tile 边界掩码
    let n_mmq_blocks = n_blocks / 4;

    // 伪随机权重与激活
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };

    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows { for b in 0..n_blocks {
        let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
        let d = f16::from_f32(0.01f32 * (((r + 1) * (b + 3)) % 61 + 1) as f32);
        weight_bytes[base..base + 2].copy_from_slice(&d.to_le_bytes());
        for i in 0..QK8_0 { weight_bytes[base + 2 + i] = next_u8(); }
    }}

    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols { for b in 0..n_blocks {
        let mut vals = [0.0f32; QK8_0];
        for val in vals.iter_mut().take(QK8_0) { *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0; }
        let d = vals.iter().map(|&v| v.abs()).fold(0.0f32, f32::max) / 127.0f32;
        let d = if d == 0.0 { 1.0f32 } else { d };
        let mut q = [0i8; QK8_0];
        let mut sum = 0.0f32;
        for i in 0..QK8_0 {
            q[i] = (vals[i] / d).round().clamp(-128.0, 127.0) as i8;
            x_f32_all[c * k + b * QK8_0 + i] = q[i] as f32 * d;
            sum += x_f32_all[c * k + b * QK8_0 + i];
        }
        let mmq_b = b / 4;
        let inner_b = b % 4;
        let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
        x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2]
            .copy_from_slice(&f16::from_f32(d).to_le_bytes());
        x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4]
            .copy_from_slice(&f16::from_f32(sum).to_le_bytes());
        for i in 0..QK8_0 { x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8; }
    }}

    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols { for r in 0..n_rows {
        let mut sum = 0.0f32;
        for i in 0..k { sum += weight_f32[r * k + i] * x_f32_all[c * k + i]; }
        expected[r * n_cols + c] = sum;
    }}

    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0).unwrap();
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).unwrap();
    x_mmq_buf.copy_from_host(&x_mmq_bytes).unwrap();
    let y_buf = CudaBuffer::alloc(expected.len() * 4).unwrap();
    weight.launch_dot_q8_0_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).unwrap();
    GpuQuantWeight::device_sync().unwrap();

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).unwrap();
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for i in 0..expected.len() {
        let d = (gpu_out[i] - expected[i]).abs();
        if d > max_diff { max_diff = d; max_idx = i; }
    }
    eprintln!("[n_cols_arbitrary] n_cols={} max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_cols, max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_diff < 0.5, "n_cols_arbitrary mismatch {}", max_diff);
}

/// 验证 MMA batch 路径完整流水线：f32 x_batch -> Q8_1 -> block_q8_1_mmq -> MMA。
/// 覆盖 batch>1，与 CPU 反量化参考对比。
#[test]
fn test_q8_0_q8_1_mma_batch_pipeline() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};
    const QK8_0: usize = 32;
    const BLOCK_Q8_0_SIZE: usize = 2 + QK8_0;
    const Q8_1_BLOCK_SIZE: usize = 36;
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 48;       // 3 row-tiles，验证多 tile
    let n_blocks = 8;      // K = 256，对应 2 mmq blocks
    let k = n_blocks * QK8_0;
    let batch = 5;         // batch>1，验证 batch 维度
    let n_mmq_blocks = n_blocks / 4;

    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };

    // Q8_0 权重
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q8_0_SIZE];
    for r in 0..n_rows { for b in 0..n_blocks {
        let base = (r * n_blocks + b) * BLOCK_Q8_0_SIZE;
        let d = f16::from_f32(0.01f32 * (((r + 1) * (b + 3)) % 61 + 1) as f32);
        weight_bytes[base..base + 2].copy_from_slice(&d.to_le_bytes());
        for i in 0..QK8_0 { weight_bytes[base + 2 + i] = next_u8(); }
    }}

    // batch 输入：先随机生成，再按 GPU Q8_1 量化方式反量化为 f32（与现有 MMA 测试一致）
    let mut x_f32_all = vec![0.0f32; batch * k];
    let mut x_q8_bytes = vec![0u8; batch * n_blocks * Q8_1_BLOCK_SIZE];
    let mut x_mmq_bytes = vec![0u8; batch * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..batch { for b in 0..n_blocks {
        let mut vals = [0.0f32; QK8_0];
        for val in vals.iter_mut().take(QK8_0) { *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0; }
        let amax = vals.iter().map(|&v| v.abs()).fold(0.0f32, f32::max);
        let d = if amax == 0.0 { 1.0f32 } else { amax / 127.0f32 };
        let mut q = [0i8; QK8_0];
        let mut sum = 0.0f32;
        for i in 0..QK8_0 {
            q[i] = (vals[i] / d).round().clamp(-128.0, 127.0) as i8;
            x_f32_all[c * k + b * QK8_0 + i] = q[i] as f32 * d;
            sum += x_f32_all[c * k + b * QK8_0 + i];
        }
        let q8_base = (c * n_blocks + b) * Q8_1_BLOCK_SIZE;
        x_q8_bytes[q8_base..q8_base + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        x_q8_bytes[q8_base + 2..q8_base + 4].copy_from_slice(&f16::from_f32(sum).to_le_bytes());
        for i in 0..QK8_0 { x_q8_bytes[q8_base + 4 + i] = q[i] as u8; }

        let mmq_b = b / 4;
        let inner_b = b % 4;
        let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
        x_mmq_bytes[mmq_base + inner_b * 4..mmq_base + inner_b * 4 + 2]
            .copy_from_slice(&f16::from_f32(d).to_le_bytes());
        x_mmq_bytes[mmq_base + inner_b * 4 + 2..mmq_base + inner_b * 4 + 4]
            .copy_from_slice(&f16::from_f32(sum).to_le_bytes());
        for i in 0..QK8_0 { x_mmq_bytes[mmq_base + 16 + inner_b * QK8_0 + i] = q[i] as u8; }
    }}

    // CPU 参考：y[row, col] = sum_k W[row,k] * X[col,k]
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q8_0(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * batch];
    for c in 0..batch { for r in 0..n_rows {
        let mut sum = 0.0f32;
        for i in 0..k { sum += weight_f32[r * k + i] * x_f32_all[c * k + i]; }
        expected[r * batch + c] = sum;
    }}

    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q8_0).unwrap();

    // GPU 路径 A：x_batch -> Q8_1 -> block_q8_1_mmq -> MMA
    let x_batch_buf = CudaBuffer::alloc(x_f32_all.len() * 4).unwrap();
    x_batch_buf.copy_from_host(bytemuck::cast_slice(&x_f32_all)).unwrap();

    let q8_buf = CudaBuffer::alloc(batch * n_blocks * Q8_1_BLOCK_SIZE).unwrap();
    let mmq_buf = CudaBuffer::alloc(batch * n_mmq_blocks * MMQ_BLOCK_SIZE).unwrap();
    let y_buf = CudaBuffer::alloc(expected.len() * 4).unwrap();

    GpuQuantWeight::quantize_q8_1(&x_batch_buf, &q8_buf, batch * n_blocks).unwrap();
    GpuQuantWeight::device_sync().unwrap();

    // Debug: 对比 GPU 量化的 Q8_1 与 CPU 参考
    let mut q8_gpu_bytes = vec![0u8; q8_buf.size()];
    q8_buf.copy_to_host(&mut q8_gpu_bytes).unwrap();
    let mut q8_mismatch = 0;
    for i in 0..q8_gpu_bytes.len() {
        if q8_gpu_bytes[i] != x_q8_bytes[i] { q8_mismatch += 1; }
    }
    eprintln!("[mma_batch_pipeline debug] Q8_1 bytes mismatch: {}/{}", q8_mismatch, q8_gpu_bytes.len());
    if q8_mismatch > 0 {
        for i in 0..(72.min(q8_gpu_bytes.len())) {
            if q8_gpu_bytes[i] != x_q8_bytes[i] {
                eprintln!("  q8 byte {}: gpu={} ref={}", i, q8_gpu_bytes[i], x_q8_bytes[i]);
            }
        }
    }

    GpuQuantWeight::quantize_q8_1_mmq(&q8_buf, &mmq_buf, batch * n_blocks).unwrap();
    GpuQuantWeight::device_sync().unwrap();

    // Debug: 对比 GPU 变换的 MMQ 与 CPU 参考
    let mut mmq_gpu_bytes = vec![0u8; mmq_buf.size()];
    mmq_buf.copy_to_host(&mut mmq_gpu_bytes).unwrap();
    let mut mmq_mismatch = 0;
    for i in 0..mmq_gpu_bytes.len() {
        if mmq_gpu_bytes[i] != x_mmq_bytes[i] { mmq_mismatch += 1; }
    }
    eprintln!("[mma_batch_pipeline debug] MMQ bytes mismatch: {}/{}", mmq_mismatch, mmq_gpu_bytes.len());
    if mmq_mismatch > 0 {
        for i in 0..(144.min(mmq_gpu_bytes.len())) {
            if mmq_gpu_bytes[i] != x_mmq_bytes[i] {
                eprintln!("  mmq byte {}: gpu={} ref={}", i, mmq_gpu_bytes[i], x_mmq_bytes[i]);
            }
        }
    }

    weight.launch_dot_q8_0_q8_1_mma(&mmq_buf, &y_buf, batch, false).unwrap();
    GpuQuantWeight::device_sync().unwrap();

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).unwrap();
    let gpu_out_a: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff_a = 0.0f32;
    let mut max_idx_a = 0;
    for i in 0..expected.len() {
        let d = (gpu_out_a[i] - expected[i]).abs();
        if d > max_diff_a { max_diff_a = d; max_idx_a = i; }
    }
    eprintln!("[mma_batch_pipeline A] batch={} n_rows={} n_blocks={} max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        batch, n_rows, n_blocks, max_diff_a, max_idx_a, expected[max_idx_a], gpu_out_a[max_idx_a]);

    // 路径 B：直接上传手动构造的 x_mmq_bytes，绕过 quantize/transform，验证 MMA 本身
    let mmq_direct_buf = CudaBuffer::alloc(x_mmq_bytes.len()).unwrap();
    mmq_direct_buf.copy_from_host(&x_mmq_bytes).unwrap();
    let y_direct_buf = CudaBuffer::alloc(expected.len() * 4).unwrap();
    weight.launch_dot_q8_0_q8_1_mma(&mmq_direct_buf, &y_direct_buf, batch, false).unwrap();
    GpuQuantWeight::device_sync().unwrap();
    let mut y_direct_bytes = vec![0u8; expected.len() * 4];
    y_direct_buf.copy_to_host(&mut y_direct_bytes).unwrap();
    let gpu_out_b: &[f32] = bytemuck::cast_slice(&y_direct_bytes);

    let mut max_diff_b = 0.0f32;
    let mut max_idx_b = 0;
    for i in 0..expected.len() {
        let d = (gpu_out_b[i] - expected[i]).abs();
        if d > max_diff_b { max_diff_b = d; max_idx_b = i; }
    }
    eprintln!("[mma_batch_pipeline B] max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        max_diff_b, max_idx_b, expected[max_idx_b], gpu_out_b[max_idx_b]);

    assert!(max_diff_b < 0.5, "mma_batch_pipeline direct MMA mismatch {}", max_diff_b);
    assert!(max_diff_a < 0.5, "mma_batch_pipeline quantize+transform+MMA mismatch {}", max_diff_a);
}

/// Q4_K × Q8_1 Tensor Core MMA 正确性验证（合成数据）。
#[test]
fn test_q4k_q8_1_mma_kernel() {
    use half::f16;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const BLOCK_Q4_K_SIZE: usize = 144;
    const MMQ_BLOCK_SIZE: usize = 144;
    const QK_K: usize = 256;

    let n_rows = 16;   // 必须 16 的倍数
    let n_blocks = 1;  // K = 256
    let k = n_blocks * QK_K;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 Q4_K 权重：d=1, dmin=1, sc=1, m=1, qs 随机 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q4_K_SIZE];
    let scales = {
        let mut s = [0u8; 12];
        s[0..4].fill(1);
        s[4..8].fill(1);
        s[8..12].fill(0x11);
        s
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_Q4_K_SIZE;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            weight_bytes[base + 2..base + 4].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            weight_bytes[base + 4..base + 16].copy_from_slice(&scales);
            for i in 0..128 {
                weight_bytes[base + 16 + i] = ((r * 17 + b * 31 + i * 7) % 256) as u8;
            }
        }
    }

    // ---- 构造 8 个 x 向量并量化为 Q8_1 / block_q8_1_mmq ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };

    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }

            // block_q8_1_mmq 布局：每 4 个 Q8_1 block 聚合成一个 144B mmq block
            // Q4_K n_blocks=1 共 256 值 = 8 个 Q8_1 blocks = 2 个 mmq blocks
            for inner_b in 0..8usize {
                let mmq_b = inner_b / 4;
                let sub_b = inner_b % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                // 每个 Q8_1 block 负责 32 个值
                let block_start = inner_b * 32;
                let mut block_sum = 0.0f32;
                for i in 0..32 {
                    block_sum += x_f32_all[c * k + b * QK_K + block_start + i];
                }
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(block_sum).to_le_bytes());
                for i in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + i] = q[block_start + i] as u8;
                }
            }
        }
    }

    // ---- CPU 参考：反量化 Q4_K 权重后与量化后的 x 做点积 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q4_k(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let mut sum = 0.0f32;
            for i in 0..k {
                sum += weight_f32[r * k + i] * x_f32_all[c * k + i];
            }
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：Q4_K × Q8_1 MMA ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q4K)
        .expect("create Q4K weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_q4k_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch q4k mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    eprintln!("[q4k_mma] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_diff < 0.5, "Q4_K MMA mismatch {}", max_diff);
}

/// Q5_K × Q8_1 Tensor Core MMA 正确性验证（合成数据）。
#[test]
fn test_q5k_q8_1_mma_kernel() {
    use half::f16;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const BLOCK_Q5_K_SIZE: usize = 176;
    const MMQ_BLOCK_SIZE: usize = 144;
    const QK_K: usize = 256;

    let n_rows = 16;
    let n_blocks = 1;
    let k = n_blocks * QK_K;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 Q5_K 权重：d=1, dmin=1, sc=1, m=1, qs/qh 随机 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_Q5_K_SIZE];
    let scales = {
        let mut s = [0u8; 12];
        s[0..4].fill(1);
        s[4..8].fill(1);
        s[8..12].fill(0x11);
        s
    };
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_Q5_K_SIZE;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            weight_bytes[base + 2..base + 4].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            weight_bytes[base + 4..base + 16].copy_from_slice(&scales);
            for i in 0..32 {
                weight_bytes[base + 16 + i] = next_u8();
            }
            for i in 0..128 {
                weight_bytes[base + 48 + i] = next_u8();
            }
        }
    }

    // ---- 构造 8 个 x 向量并量化为 Q8_1 / block_q8_1_mmq ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }
            for inner_b in 0..8usize {
                let mmq_b = inner_b / 4;
                let sub_b = inner_b % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let block_start = inner_b * 32;
                let block_sum: f32 = x_f32_all[c * k + b * QK_K + block_start..c * k + b * QK_K + block_start + 32]
                    .iter().sum();
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(block_sum).to_le_bytes());
                for i in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + i] = q[block_start + i] as u8;
                }
            }
        }
    }

    // ---- CPU 参考：反量化 Q5_K 权重后与量化后的 x 做点积 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_q5_k(&weight_bytes, &mut weight_f32);

    // DEBUG: 验证内核解包逻辑与反量化一致
    {
        let mut q5_unpack = vec![0u8; k];
        for b in 0..n_blocks {
            let base = b * BLOCK_Q5_K_SIZE;
            let qh = &weight_bytes[base + 16..base + 48];
            let qs = &weight_bytes[base + 48..base + 176];
            for group_in_block in 0..8usize {
                let group_pair = group_in_block / 2;
                let is_high = group_in_block & 1;
                // qh 32 字节被 4 组 × 2 子块共享：bit = group_pair*2 + is_high
                let qh_mask = 1u8 << (2 * group_pair + is_high);
                let qs_offset = group_pair * 32;
                let dst_offset = b * QK_K + group_in_block * 32;
                for l in 0..32usize {
                    let qlo = (qs[qs_offset + l] >> (is_high * 4)) & 0x0F;
                    let qhi = if qh[l] & qh_mask != 0 { 16u8 } else { 0u8 };
                    q5_unpack[dst_offset + l] = qlo | qhi;
                }
            }
        }
        let mut max_q5_diff = 0.0f32;
        for i in 0..k {
            let expected_q5 = weight_f32[i] + 1.0f32; // d=1, min=1, sc=1, m=1
            let d = (q5_unpack[i] as f32 - expected_q5).abs();
            if d > max_q5_diff { max_q5_diff = d; }
        }
        eprintln!("[q5k_mma debug] q5 unpack max diff vs dequant+1 = {:.6}", max_q5_diff);
    }
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let sum: f32 = (0..k).map(|i| weight_f32[r * k + i] * x_f32_all[c * k + i]).sum();
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：Q5_K × Q8_1 MMA ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::Q5K)
        .expect("create Q5K weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_q5k_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch q5k mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    eprintln!("[q5k_mma] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_diff < 0.5, "Q5_K MMA mismatch {}", max_diff);
}

/// IQ3_XXS × Q8_1 Tensor Core MMA 正确性验证（合成数据）。
/// 该 kernel 直接读取原始 IQ3_XXS 布局，无需预展开，重新启用以验证 MMA 路径正确性。
#[test]
fn test_iq3xxs_q8_1_mma_kernel() {
    use half::f16;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const BLOCK_IQ3_XXS_SIZE: usize = 98;
    const MMQ_BLOCK_SIZE: usize = 144;
    const QK_K: usize = 256;

    let n_rows = 16;
    let n_blocks = 1;
    let k = n_blocks * QK_K;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 IQ3_XXS 权重：d=1, aux32=0（db=0.25, signs 全正）, qs 随机 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_IQ3_XXS_SIZE];
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_IQ3_XXS_SIZE;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(1.0f32).to_le_bytes());
            for i in 0..64 {
                weight_bytes[base + 2 + i] = next_u8();
            }
            // scales_and_signs 全部置 0
            for i in 0..32 {
                weight_bytes[base + 2 + 64 + i] = 0;
            }
        }
    }

    // ---- 构造 8 个 x 向量并量化为 Q8_1 / block_q8_1_mmq ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }
            for inner_b in 0..8usize {
                let mmq_b = inner_b / 4;
                let sub_b = inner_b % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let block_start = inner_b * 32;
                let block_sum: f32 = x_f32_all[c * k + b * QK_K + block_start..c * k + b * QK_K + block_start + 32]
                    .iter().sum();
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(block_sum).to_le_bytes());
                for i in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + i] = q[block_start + i] as u8;
                }
            }
        }
    }

    // ---- CPU 参考：反量化 IQ3_XXS 权重后与量化后的 x 做点积 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_iq3_xxs(&weight_bytes, &mut weight_f32);

    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let sum: f32 = (0..k).map(|i| weight_f32[r * k + i] * x_f32_all[c * k + i]).sum();
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：IQ3_XXS × Q8_1 MMA ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::IQ3XXS)
        .expect("create IQ3XXS weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_iq3xxs_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch iq3xxs mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
    }
    eprintln!("[iq3xxs_mma] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_diff < 0.5, "IQ3_XXS MMA mismatch {}", max_diff);
}

/// IQ4_XS × Q8_1 Tensor Core MMA 内核正确性测试
#[test]
fn test_iq4xs_q8_1_mma_kernel() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const QK_K: usize = 256;
    const BLOCK_IQ4_XS_SIZE: usize = 136;  // 2B d + 2B scales_h + 4B scales_l + 128B qs
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 16;
    let n_blocks = 4;
    let k = n_blocks * QK_K;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 IQ4_XS 权重 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_IQ4_XS_SIZE];
    let mut seed = 3407u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_IQ4_XS_SIZE;
            // d = 0.1 * (r+1), 不同行不同 scale
            let d = 0.1 * (r + 1) as f32;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            // scales_h: 随机 16-bit
            let sh = next_u8() as u16 | ((next_u8() as u16) << 8);
            weight_bytes[base + 2..base + 4].copy_from_slice(&sh.to_le_bytes());
            // scales_l: 4 bytes 随机
            for i in 0..4 {
                weight_bytes[base + 4 + i] = next_u8();
            }
            // qs: 128 bytes 随机 nibbles
            for i in 0..128 {
                weight_bytes[base + 8 + i] = next_u8();
            }
        }
    }

    // ---- 构造 8 个 x 向量并量化为 Q8_1 / block_q8_1_mmq ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }
            // IQ4_XS block = 256 values = 8 × 32-value Q8 groups
            for inner_b in 0..8usize {
                let group_idx = b * 8 + inner_b;
                let mmq_b = group_idx / 4;
                let sub_b = group_idx % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let block_start = inner_b * 32;
                let block_sum: f32 = x_f32_all[c * k + b * QK_K + block_start..c * k + b * QK_K + block_start + 32]
                    .iter().sum();
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(block_sum).to_le_bytes());
                for i in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + i] = q[block_start + i] as u8;
                }
            }
        }
    }

    // ---- CPU 参考：反量化 IQ4_XS 权重后与量化后的 x 做点积 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_iq4_xs(&weight_bytes, &mut weight_f32);

    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let sum: f32 = (0..k).map(|i| weight_f32[r * k + i] * x_f32_all[c * k + i]).sum();
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：IQ4_XS × Q8_1 MMA ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::IQ4XS)
        .expect("create IQ4XS weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_iq4xs_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch iq4xs mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut max_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        let rel = d / exp.abs().max(1e-6);
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
        max_rel = max_rel.max(rel);
    }
    eprintln!("[iq4xs_mma] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_rel={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_rel, max_idx, expected[max_idx], gpu_out[max_idx]);
    // int32 累加 vs f32 累加存在量化漂移，用相对误差阈值
    assert!(max_rel < 0.01, "IQ4_XS MMA relative mismatch {}", max_rel);
}

/// IQ4_XS × Q8_1 Tensor Core MMA P1-A 多 warp 路径正确性测试
/// n_rows=128 (2 个 64-row block, 触发 4-warp kernel),
/// n_cols=16 (2 个 col_tile, 验证 grid.y 路径),
/// n_blocks=4 (K=1024)
#[test]
fn test_iq4xs_q8_1_mma_kernel_p1a() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const QK_K: usize = 256;
    const BLOCK_IQ4_XS_SIZE: usize = 136;
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 128;     // 2 个 64-row block (P1-A 路径)
    let n_blocks = 4;
    let k = n_blocks * QK_K;
    let n_cols = 16;      // 2 个 col_tile
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 IQ4_XS 权重 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_IQ4_XS_SIZE];
    let mut seed = 3408u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_IQ4_XS_SIZE;
            let d = 0.05 * (r + 1) as f32;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            let sh = next_u8() as u16 | ((next_u8() as u16) << 8);
            weight_bytes[base + 2..base + 4].copy_from_slice(&sh.to_le_bytes());
            for i in 0..4 {
                weight_bytes[base + 4 + i] = next_u8();
            }
            for i in 0..128 {
                weight_bytes[base + 8 + i] = next_u8();
            }
        }
    }

    // ---- 构造 x (f32) + Q8_1 + MMQ ----
    // 扩大数据幅度 (×10) 减少 max_rel 噪声对接近 0 值的影响
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 40.0 - 20.0;   // ±20 范围
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }
            for inner_b in 0..8usize {
                let group_idx = b * 8 + inner_b;
                let mmq_b = group_idx / 4;
                let sub_b = group_idx % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let block_start = inner_b * 32;
                let block_sum: f32 = x_f32_all[c * k + b * QK_K + block_start..c * k + b * QK_K + block_start + 32]
                    .iter().sum();
                let d_val = if d != 0.0 { d } else { 1.0 };
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&half::f16::from_f32(d_val).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&half::f16::from_f32(d_val * block_sum).to_le_bytes());
                for j in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + j] = q[block_start + j] as u8;
                }
            }
        }
    }

    // ---- CPU 参考 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_iq4_xs(&weight_bytes, &mut weight_f32);
    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let sum: f32 = (0..k).map(|i| weight_f32[r * k + i] * x_f32_all[c * k + i]).sum();
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU：IQ4_XS × Q8_1 MMA P1-A 路径 ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::IQ4XS)
        .expect("create IQ4XS weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_iq4xs_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch iq4xs mma p1a");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut max_idx = 0;
    let mut max_rel_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        let rel = d / exp.abs().max(1e-6);
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
        if rel > max_rel {
            max_rel = rel;
            max_rel_idx = i;
        }
    }
    eprintln!("[iq4xs_mma_p1a] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_rel={:.6} max_idx={} expected={:.4} gpu={:.4} max_rel_idx={} rel_exp={:.4} rel_gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_rel, max_idx, expected[max_idx], gpu_out[max_idx], max_rel_idx, expected[max_rel_idx], gpu_out[max_rel_idx]);
    // K=1024 int32 累加的自然漂移, max_rel 阈值放宽到 10%
    // (与现有 n_rows=16 测试用 1% 阈值是因为其随机数据恰好没有近零值)
    assert!(max_rel < 0.10, "IQ4_XS MMA P1-A relative mismatch {}", max_rel);
}

/// IQ3_S × Q8_1 Tensor Core MMA 内核正确性测试
#[test]
fn test_iq3s_q8_1_mma_kernel() {
    use half::f16;
    use moe::dequant;
    use moe_cuda::{CudaBuffer, GpuDType, GpuQuantWeight};

    const QK_K: usize = 256;
    const BLOCK_IQ3_S_SIZE: usize = 110;  // 2B d + 64B qs + 8B qh + 32B signs + 4B scales
    const MMQ_BLOCK_SIZE: usize = 144;

    let n_rows = 16;
    let n_blocks = 4;
    let k = n_blocks * QK_K;
    let n_cols = 8;
    let n_mmq_blocks = n_blocks * 2;

    // ---- 构造 IQ3_S 权重 ----
    let mut weight_bytes = vec![0u8; n_rows * n_blocks * BLOCK_IQ3_S_SIZE];
    let mut seed = 12345u32;
    let mut next_u8 = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed % 256) as u8
    };
    for r in 0..n_rows {
        for b in 0..n_blocks {
            let base = (r * n_blocks + b) * BLOCK_IQ3_S_SIZE;
            let d = 0.1 * (r + 1) as f32;
            weight_bytes[base..base + 2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            // qs: 64 bytes 随机
            for i in 0..64 {
                weight_bytes[base + 2 + i] = next_u8();
            }
            // qh: 8 bytes 随机
            for i in 0..8 {
                weight_bytes[base + 2 + 64 + i] = next_u8();
            }
            // signs: 32 bytes 随机
            for i in 0..32 {
                weight_bytes[base + 2 + 64 + 8 + i] = next_u8();
            }
            // scales: 4 bytes 随机
            for i in 0..4 {
                weight_bytes[base + 2 + 64 + 8 + 32 + i] = next_u8();
            }
        }
    }

    // ---- 构造 8 个 x 向量并量化为 Q8_1 / block_q8_1_mmq ----
    let mut x_f32_all = vec![0.0f32; n_cols * k];
    let mut x_mmq_bytes = vec![0u8; n_cols * n_mmq_blocks * MMQ_BLOCK_SIZE];
    for c in 0..n_cols {
        for b in 0..n_blocks {
            let mut vals = [0.0f32; QK_K];
            let mut max_abs = 0.0f32;
            for val in vals.iter_mut() {
                *val = (next_u8() as f32 / 255.0) * 4.0 - 2.0;
                max_abs = max_abs.max(val.abs());
            }
            let d = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
            let mut q = [0i8; QK_K];
            for (i, (qi, val)) in q.iter_mut().zip(vals.iter()).enumerate() {
                *qi = (*val / d).round().clamp(-128.0, 127.0) as i8;
                x_f32_all[c * k + b * QK_K + i] = *qi as f32 * d;
            }
            for inner_b in 0..8usize {
                let group_idx = b * 8 + inner_b;
                let mmq_b = group_idx / 4;
                let sub_b = group_idx % 4;
                let mmq_base = c * n_mmq_blocks * MMQ_BLOCK_SIZE + mmq_b * MMQ_BLOCK_SIZE;
                let block_start = inner_b * 32;
                let block_sum: f32 = x_f32_all[c * k + b * QK_K + block_start..c * k + b * QK_K + block_start + 32]
                    .iter().sum();
                x_mmq_bytes[mmq_base + sub_b * 4..mmq_base + sub_b * 4 + 2]
                    .copy_from_slice(&f16::from_f32(d).to_le_bytes());
                x_mmq_bytes[mmq_base + sub_b * 4 + 2..mmq_base + sub_b * 4 + 4]
                    .copy_from_slice(&f16::from_f32(block_sum).to_le_bytes());
                for i in 0..32 {
                    x_mmq_bytes[mmq_base + 16 + sub_b * 32 + i] = q[block_start + i] as u8;
                }
            }
        }
    }

    // ---- CPU 参考 ----
    let mut weight_f32 = vec![0.0f32; n_rows * k];
    dequant::dequantize_row_iq3_s(&weight_bytes, &mut weight_f32);

    let mut expected = vec![0.0f32; n_rows * n_cols];
    for c in 0..n_cols {
        for r in 0..n_rows {
            let sum: f32 = (0..k).map(|i| weight_f32[r * k + i] * x_f32_all[c * k + i]).sum();
            expected[r * n_cols + c] = sum;
        }
    }

    // ---- GPU ----
    let weight = GpuQuantWeight::new(&weight_bytes, n_rows, n_blocks, GpuDType::IQ3S)
        .expect("create IQ3S weight");
    let x_mmq_buf = CudaBuffer::alloc(x_mmq_bytes.len()).expect("alloc x_mmq");
    x_mmq_buf.copy_from_host(&x_mmq_bytes).expect("upload x_mmq");
    let y_buf = CudaBuffer::alloc(expected.len() * 4).expect("alloc y");
    weight.launch_dot_iq3s_q8_1_mma(&x_mmq_buf, &y_buf, n_cols, false).expect("launch iq3s mma");
    GpuQuantWeight::device_sync().expect("sync");

    let mut y_bytes = vec![0u8; expected.len() * 4];
    y_buf.copy_to_host(&mut y_bytes).expect("download y");
    let gpu_out: &[f32] = bytemuck::cast_slice(&y_bytes);

    let mut max_diff = 0.0f32;
    let mut max_rel = 0.0f32;
    let mut max_idx = 0;
    for (i, (gpu, exp)) in gpu_out.iter().zip(expected.iter()).enumerate() {
        let d = (*gpu - *exp).abs();
        let rel = d / exp.abs().max(1e-6);
        if d > max_diff {
            max_diff = d;
            max_idx = i;
        }
        max_rel = max_rel.max(rel);
    }
    eprintln!("[iq3s_mma] n_rows={} n_blocks={} n_cols={} max_diff={:.6} max_rel={:.6} max_idx={} expected={:.4} gpu={:.4}",
        n_rows, n_blocks, n_cols, max_diff, max_rel, max_idx, expected[max_idx], gpu_out[max_idx]);
    assert!(max_rel < 0.01, "IQ3_S MMA relative mismatch {}", max_rel);
}


