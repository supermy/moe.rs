//! P2 CUDA Graph 长 context 性能基准
//!
//! 对比 P2 集成后, 在不同 context 长度 (128, 512, 2048) 下的 decode 速度,
//! 验证 CUDA Graph 在 launch overhead 占比更大场景下的实际收益.
//!
//! 运行: cargo test --release --features cuda -p moe --test p2_long_ctx_bench -- --test-threads=1 --ignored --nocapture
//!
//! 对比: graph (默认) vs no_graph (MOE_NO_GRAPH=1)
//! 工作量: prefill 到 ctx_size 后, decode 32 tokens, 测量 t/s

#![cfg(feature = "cuda")]

use std::time::Instant;

use moe::gpu::{
    forward_batch_gpu_from_tokens, forward_token_hybrid, FitConfig, GpuModel,
};
use moe::{Model, Sampler};

const MODEL_PATH: &str = "/mnt/shared_data/models/GLM-4.7-Flash-UD-IQ3_XXS.gguf";

/// 重复 prefill 到目标 context 长度
fn prefill_to(
    gpu_model: &GpuModel, hp: &moe::DeepSeek2HParams, weights: &moe::ModelWeights,
    kv_caches: &mut [Vec<f32>], target_ctx: usize,
) -> Result<usize, String> {
    let n_embd = hp.embedding_length as usize;
    let max_bs = gpu_model.max_batch_size;
    // prefill 序列: 10 unique tokens 循环
    let prompt: Vec<u32> = (0..target_ctx).map(|i| 62u32.wrapping_add((i % 10) as u32)).collect();
    let mut cache_len = 0usize;
    let mut last_hidden = Vec::new();
    for chunk in prompt.chunks(max_bs) {
        last_hidden = forward_batch_gpu_from_tokens(weights, hp, gpu_model, chunk, kv_caches, cache_len)
            .map_err(|e| format!("prefill chunk error: {}", e))?;
        cache_len += chunk.len();
    }
    let _ = (last_hidden, n_embd);
    Ok(cache_len)
}

fn bench_decode(ctx_size: usize, n_predict: usize) -> Result<f64, String> {
    eprintln!("\n[bench] ctx={} n_predict={}", ctx_size, n_predict);
    let use_graph = std::env::var("MOE_NO_GRAPH").is_err();
    eprintln!("[bench]   use_graph = {}", use_graph);

    let _dev = moe_cuda::CudaDevice::new(0).map_err(|e| e.to_string())?;
    let model = Model::load(MODEL_PATH).map_err(|e| e.to_string())?;
    let hp = &model.hparams;
    let weights = model.weights().map_err(|e| e.to_string())?;

    let config = FitConfig { cache_capacity: 128, ..Default::default() };
    let mut gpu_model = GpuModel::from_weights(&weights, hp, &config)
        .map_err(|e| e.to_string())?;

    let total_len = ctx_size + n_predict + 16;
    let mut kv_caches: Vec<Vec<f32>> = (0..hp.block_count)
        .map(|_| vec![0.0f32; total_len * (hp.kv_lora_rank + hp.rope_dimension_count) as usize])
        .collect();

    // Prefill 到目标 context
    let t_prefill = Instant::now();
    let cache_len = prefill_to(&gpu_model, hp, &weights, &mut kv_caches, ctx_size)?;
    eprintln!("[bench]   prefill done in {}ms (cache_len={})",
        t_prefill.elapsed().as_millis(), cache_len);

    // 配置 GPU 采样器（仅 graph 路径有效）
    if use_graph {
        gpu_model.gpu_sampler = Some(moe::gpu::GpuSamplerConfig {
            temp: 1.0, top_k: 40, top_p: 0.95, min_p: 0.01,
        });
        let sample_token = 62u32;
        moe::gpu::capture_decode_graph(&mut gpu_model, &weights, hp, sample_token, &mut kv_caches, cache_len)
            .map_err(|e| format!("graph capture failed: {}", e))?;
        eprintln!("[bench]   CUDA Graph captured (graph_ready={})", gpu_model.graph_ready);
    }

    // Decode: 使用 hybrid 路径（无 graph）或 graph 路径
    let sampler = Sampler {
        temp: 1.0, top_p: 0.95, min_p: 0.01, top_k: 40, repeat_penalty: 1.0, seed: 3407,
    };
    let mut rng = sampler.new_rng();
    let mut pos = cache_len;
    let mut next_token = 62u32;

    // warmup 2 token
    for _ in 0..2 {
        if use_graph {
            let t = moe::gpu::forward_decode_gpu_sampled(
                &weights, hp, &gpu_model, next_token, &mut kv_caches, pos, pos,
            ).map_err(|e| e.to_string())?;
            next_token = t;
        } else {
            let _ = forward_token_hybrid(&weights, hp, &gpu_model, next_token, &mut kv_caches, pos, pos)
                .map_err(|e| e.to_string())?;
            // CPU sample (use last hidden to compute logits)
            let mut hidden = vec![0.0f32; hp.embedding_length as usize];
            // 简化: 使用 0 填充 (sample_token 输出对性能无影响)
            hidden[0] = 1.0;
            let logits = moe::gpu::compute_logits_hybrid(&gpu_model, hp, &hidden)
                .map_err(|e| e.to_string())?;
            next_token = sampler.sample(&logits);
        }
        pos += 1;
    }

    // 真实测量
    let t0 = Instant::now();
    for _ in 0..n_predict {
        if use_graph {
            let t = moe::gpu::forward_decode_gpu_sampled(
                &weights, hp, &gpu_model, next_token, &mut kv_caches, pos, pos,
            ).map_err(|e| e.to_string())?;
            next_token = t;
        } else {
            let _ = forward_token_hybrid(&weights, hp, &gpu_model, next_token, &mut kv_caches, pos, pos)
                .map_err(|e| e.to_string())?;
            let _ = next_token;
        }
        pos += 1;
    }
    let elapsed_ms = t0.elapsed().as_millis();
    let tps = n_predict as f64 / (elapsed_ms as f64 / 1000.0);
    eprintln!("[bench]   {} tokens in {}ms = {:.2} t/s", n_predict, elapsed_ms, tps);
    Ok(tps)
}

#[test]
#[ignore]
fn test_p2_long_context_graph_vs_no_graph() {
    eprintln!("\n========= P2 长 Context Decode 性能基准 (graph vs no_graph) =========");
    let ctxs = [128usize, 256, 512];
    let n_predict = 32usize;

    let mut results = vec![];
    for &ctx in &ctxs {
        eprintln!("\n----- ctx = {} -----", ctx);
        // 测两次 (graph + no_graph) 各自一次
        std::env::set_var("MOE_NO_GRAPH", "1");
        let no_graph_tps = match bench_decode(ctx, n_predict) {
            Ok(t) => t,
            Err(e) => { eprintln!("[bench] no_graph 失败: {}", e); continue; }
        };
        std::env::remove_var("MOE_NO_GRAPH");
        let graph_tps = match bench_decode(ctx, n_predict) {
            Ok(t) => t,
            Err(e) => { eprintln!("[bench] graph 失败: {}", e); continue; }
        };
        let speedup = graph_tps / no_graph_tps;
        eprintln!("[RESULT] ctx={} no_graph={:.2} t/s graph={:.2} t/s speedup={:.2}x",
            ctx, no_graph_tps, graph_tps, speedup);
        results.push((ctx, no_graph_tps, graph_tps, speedup));
    }

    eprintln!("\n========= P2 总结 =========");
    eprintln!("{:>6}  {:>10}  {:>10}  {:>8}", "ctx", "no_graph", "graph", "speedup");
    for (ctx, ng, g, sp) in &results {
        eprintln!("{:>6}  {:>8.2}  {:>8.2}  {:>6.2}x", ctx, ng, g, sp);
    }
}
