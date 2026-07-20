//! `moe` CLI — 命令行推理与交互式 REPL。
//!
//! 用法示例（对标 todos.md 中的 llama-cli 命令）：
//! ```text
//! moe -m /path/to/model.gguf -p "明月何曾是两乡" --temp 0.7 --top-p 0.95 --min-p 0.01 --seed 3407 -n 64
//! ```

use anyhow::Result;
use clap::Parser;
use moe::{cpu, Model, Sampler, Tokenizer};
#[cfg(feature = "cuda")]
use moe::gpu::{FitConfig, GpuModel, GpuSamplerConfig,
               forward_token_hybrid, forward_batch_gpu_from_tokens,
               forward_decode_gpu, forward_decode_gpu_sampled,
               compute_logits_hybrid, capture_decode_graph,
               upload_u32_to_buf};
use std::time::Instant;

/// DeepSeek-2 (GLM-4.7-Flash) 推理引擎 CLI。
#[derive(Parser, Debug)]
#[command(name = "moe", version, about)]
struct Args {
    /// 模型文件路径（GGUF）。
    #[arg(short = 'm', long)]
    model: String,

    /// 提示词。
    #[arg(short = 'p', long)]
    prompt: Option<String>,

    /// 温度。0 = 贪婪解码。
    #[arg(long, default_value_t = 1.0)]
    temp: f32,

    /// top-p 采样。
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,

    /// min-p 采样（llama.cpp 默认 0.05，GLM 建议 0.01）。
    #[arg(long, default_value_t = 0.01)]
    min_p: f32,

    /// top-k 采样。
    #[arg(long, default_value_t = 40)]
    top_k: u32,

    /// 重复惩罚（1.0 = 禁用）。
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,

    /// 随机种子。
    #[arg(long, default_value_t = 3407)]
    seed: u64,

    /// 上下文长度（KV cache 容量上限）。生成到 EOS 或上下文满。
    #[arg(long, default_value_t = 16384)]
    ctx_size: usize,

    /// GPU KV cache 预分配容量（token 数）。实际取 max(cache_capacity, ctx_size)。
    /// 减小不会降低显存（已被 ctx_size 覆盖），保留用于未来分片场景。
    #[arg(long, default_value_t = 128)]
    cache_capacity: usize,

    /// 最大生成 token 数。0 = 自动（生成到 EOS 或 ctx_size 满）。
    #[arg(short = 'n', long, default_value_t = 0)]
    n_predict: usize,

    /// 贪婪解码快捷方式（等价于 --temp 0）。
    #[arg(long)]
    greedy: bool,

    /// 禁用流式输出（仅打印最终结果）。
    #[arg(long, default_value_t = false)]
    no_stream: bool,

    /// 禁用 GPU 加速（纯 CPU 推理）。
    #[arg(long, default_value_t = false)]
    no_gpu: bool,
}

/// GLM-4.7-Flash chat template:
/// "明月何曾是两乡" 的 prompt token IDs（已验证与 llama-cli 一致）。
const GLM_PROMPT_TOKENS: &[u32] = &[
    154822, 154824, 154827, 111835, 98735, 118803, 98556, 99168, 154828, 154841,
];

/// 打印 top-5 logits 用于 CPU/GPU 推理结果对比。
/// 格式: `[moe] {tag} top5: id:logit:text | ...`
fn print_top5_logits(logits: &[f32], tokenizer: &Tokenizer, tag: &str) {
    let mut indexed: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top5: Vec<(usize, f32)> = indexed.iter().take(5).cloned().collect();
    let top5_text: Vec<String> = top5
        .iter()
        .map(|(id, v)| format!("{}:{:.3}:{}", id, v, tokenizer.decode(&[*id as u32], true)))
        .collect();
    eprintln!("[moe] {} top5: {}", tag, top5_text.join(" | "));
}

fn make_kv_caches(hp: &moe::DeepSeek2HParams, capacity: usize) -> Vec<Vec<f32>> {
    let row_width = (hp.kv_lora_rank + hp.rope_dimension_count) as usize;
    (0..hp.block_count)
        .map(|_| vec![0.0f32; capacity * row_width])
        .collect()
}

fn main() -> Result<()> {
    let args = Args::parse();

    eprintln!("[moe] 加载模型: {}", args.model);
    let t0 = Instant::now();
    let model = Model::load(&args.model)?;
    let load_ms = t0.elapsed().as_millis();
    eprintln!("[moe] 模型加载耗时: {}ms", load_ms);

    let hp = &model.hparams;
    let weights = model.weights()?;

    eprintln!(
        "[moe] 架构: deepseek2 | 层数: {} | 隐藏维度: {} | 词表: {} | 专家: {}x{}+{}",
        hp.block_count,
        hp.embedding_length,
        hp.vocab_size,
        hp.expert_count,
        hp.expert_used_count,
        hp.expert_shared_count,
    );

    eprintln!("[moe] 使用直接量化点积模式（无预反量化）");

    // Tokenizer: 支持 -p 参数动态 tokenize，否则回退到预定义 prompt
    let tokenizer = Tokenizer::from_gguf(&model.reader).map_err(|e| anyhow::anyhow!(e))?;
    let prompt_tokens_owned: Vec<u32>;
    let prompt_tokens: &[u32] = if let Some(ref p) = args.prompt {
        // 用户指定 prompt: 应用 GLM-4.7 chat template（与 llama-cli 对齐）
        // 生成结构: <gMASK><|sop|>问答<content>问答<|think|>
        prompt_tokens_owned =
            tokenizer.apply_chat_template(&[("user", p.as_str())], true, true);
        &prompt_tokens_owned
    } else {
        // 默认: 预定义 chat template prompt
        GLM_PROMPT_TOKENS
    };
    eprintln!("[moe] Prompt tokens ({}): {:?}", prompt_tokens.len(), prompt_tokens);
    eprintln!("[moe] Prompt text: {}", tokenizer.decode(prompt_tokens, false));

    // n_predict=0: 自动模式, 生成到 EOS 或 ctx_size 满
    // n_predict>0: 生成指定数量的 token
    let n_gen = if args.n_predict == 0 {
        args.ctx_size.saturating_sub(prompt_tokens.len())
    } else {
        args.n_predict
    };
    let total_len = prompt_tokens.len() + n_gen;

    // GPU 初始化：fit 机制自动分配 CPU/GPU 层
    // GPU KV cache 容量必须 >= prompt_len + n_gen，否则 decode 阶段 pos 超出
    // cache_capacity 时会越界写入下一层 KV cache，导致输出退化。
    // KV cache 开销很小（~0.1MB/token），自动扩展不会导致 OOM。
    #[cfg(feature = "cuda")]
    let mut gpu_model: Option<GpuModel> = if !args.no_gpu {
        eprintln!("[moe] 初始化 GPU（fit 机制）...");
        let t_gpu = Instant::now();
        let config = FitConfig {
            cache_capacity: args.cache_capacity.max(total_len),
            ..Default::default()
        };
        match GpuModel::from_weights(&weights, hp, &config) {
            Ok(gm) => {
                eprintln!("[moe] GPU 初始化完成: {}ms", t_gpu.elapsed().as_millis());
                Some(gm)
            }
            Err(e) => {
                eprintln!("[moe] GPU 不可用: {}，回退到纯 CPU", e);
                None
            }
        }
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_model: Option<()> = None;

    let temp = if args.greedy { 0.0 } else { args.temp };
    let sampler = Sampler {
        temp,
        top_p: args.top_p,
        min_p: args.min_p,
        top_k: args.top_k,
        repeat_penalty: args.repeat_penalty,
        seed: args.seed as u32,
    };

    eprintln!(
        "[moe] 采样: temp={} top_k={} top_p={} min_p={} seed={}",
        sampler.temp, sampler.top_k, sampler.top_p, sampler.min_p, sampler.seed
    );

    let mut kv_caches = make_kv_caches(hp, total_len);
    let mut rng = sampler.new_rng();

    // --- Prefill ---
    // GPU 路径使用 forward_batch_gpu 批量 prefill，利用 MMA Tensor Core 加速量化矩阵乘法。
    // CPU 回退路径仍使用逐 token forward_token_direct。
    eprintln!("[moe] Prefill {} tokens...", prompt_tokens.len());
    let t_prefill = Instant::now();
    let mut hidden = Vec::new();
    let n_embd = hp.embedding_length as usize;

    #[cfg(feature = "cuda")]
    {
        if let Some(ref gm) = gpu_model {
            // 批量 prefill：按 max_batch_size 分块处理长 prompt
            // GPU 批量 embedding lookup：单 kernel 完成全 chunk 反量化，消除 CPU dequant 瓶颈
            let max_bs = gm.max_batch_size;
            let mut cache_len = 0usize;
            let mut last_hidden = Vec::new();
            for chunk in prompt_tokens.chunks(max_bs) {
                last_hidden = forward_batch_gpu_from_tokens(&weights, hp, gm, chunk, &mut kv_caches, cache_len)
                    .map_err(|e| anyhow::anyhow!(e))?;
                cache_len += chunk.len();
            }
            // 返回最后一个 chunk 的全部 hidden states，取最后一个 token
            hidden = last_hidden[(last_hidden.len() / n_embd - 1) * n_embd..].to_vec();
        } else {
            for (i, &token_id) in prompt_tokens.iter().enumerate() {
                hidden = cpu::forward_token_direct(&weights, hp, token_id, &mut kv_caches, i, i)
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        for (i, &token_id) in prompt_tokens.iter().enumerate() {
            hidden = cpu::forward_token_direct(&weights, hp, token_id, &mut kv_caches, i, i)
                .map_err(|e| anyhow::anyhow!(e))?;
        }
    }
    let prefill_ms = t_prefill.elapsed().as_millis();
    let prefill_tps = prompt_tokens.len() as f64 / (prefill_ms as f64 / 1000.0);
    eprintln!(
        "[moe] Prefill 完成: {}ms ({:.1} t/s)",
        prefill_ms, prefill_tps
    );

    // 在 prefill 后捕获单 token decode 的 CUDA Graph，用于消除生成阶段的 kernel launch 开销。
    // 捕获位置为 prompt 末尾（pos = prompt_len），生成阶段从该位置开始复用图。
    // 配置 GPU 采样器：将采样内核加入 graph，消除 D2H logits 传输 (~606KB → 4B)。
    // 设置 MOE_NO_GRAPH=1 可跳过 graph 捕获，用于 nsys profiling per-kernel 耗时。
    #[cfg(feature = "cuda")]
    if let Some(ref mut gm) = gpu_model {
        if std::env::var("MOE_NO_GRAPH").is_ok() {
            eprintln!("[moe] MOE_NO_GRAPH=1: 跳过 CUDA Graph 捕获，使用 forward_token_hybrid 路径");
        } else {
        gm.gpu_sampler = Some(GpuSamplerConfig {
            temp: if args.greedy { 0.0 } else { args.temp },
            top_k: args.top_k as i32,
            top_p: args.top_p,
            min_p: args.min_p,
        });
        let sample_token = *prompt_tokens.last().unwrap_or(&0);
        let pos = prompt_tokens.len();
        match capture_decode_graph(gm, &weights, hp, sample_token, &mut kv_caches, pos) {
            Ok(()) => {}
            Err(e) => {
                eprintln!("[moe] CUDA Graph 捕获失败: {}，生成阶段回退到非 Graph 路径", e);
            }
        }
        }
    }

    // --- Generate ---
    eprintln!("[moe] 生成 {} tokens...", n_gen);
    let t_gen = Instant::now();
    let mut generated = Vec::with_capacity(n_gen);
    let mut stream_state = StreamState { in_think: false };

    // 若 prompt 已以 <|think|> (154841) 结尾, 生成开始即处于 thinking 段,
    // 需先输出 [Start thinking] 标签并切灰色, 与 llama-cli 行为一致。
    if !args.no_stream {
        if prompt_tokens.last() == Some(&154841) {
            println!();
            println!("[Start thinking]");
            print!("\x1b[2m"); // dim/gray
            stream_state.in_think = true;
        }
    }

    // 检查是否可用全 GPU decode 路径（CUDA Graph 已捕获）
    #[cfg(feature = "cuda")]
    let use_full_gpu_decode = gpu_model.as_ref().map(|gm| gm.graph_ready).unwrap_or(false);
    #[cfg(feature = "cuda")]
    let use_gpu_sampling = gpu_model.as_ref().map(|gm| gm.gpu_sampler.is_some()).unwrap_or(false);

    for step in 0..n_gen {
        #[cfg(feature = "cuda")]
        let next_token = if let Some(ref gm) = gpu_model {
            if step == 0 || !use_full_gpu_decode {
                // Step 0 或非 graph 路径: CPU logits + CPU 采样
                let logits = match compute_logits_hybrid(gm, hp, &hidden) {
                    Ok(l) => l,
                    Err(_) => {
                        eprintln!("[moe] GPU logits 失败，回退 CPU");
                        cpu::compute_logits_direct(&weights, hp, &hidden)
                            .map_err(|e| anyhow::anyhow!(e))?
                    }
                };
                if step == 0 {
                    let has_nan = logits.iter().any(|&v| v.is_nan());
                    let max_logit = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    eprintln!("[moe] logits: has_nan={} max={:.4} [0..3]={:?}", has_nan, max_logit, &logits[0..3.min(logits.len())]);
                    print_top5_logits(&logits, &tokenizer, "GPU");
                }
                let tok = sampler.sample_with_rng(&logits, &mut rng);
                // 将 CPU RNG 状态同步到 GPU, 供后续 GPU 采样使用
                if use_gpu_sampling {
                    let rng_state = rng.export_state();
                    upload_u32_to_buf(&gm.rng_state_buf, &rng_state)
                        .map_err(|e| anyhow::anyhow!(e))?;
                }
                tok
            } else if use_gpu_sampling {
                // Step 1+: 全 GPU decode + GPU 采样 (仅 D2H 4 字节 token_id)
                let pos = prompt_tokens.len() + step - 1;
                match forward_decode_gpu_sampled(&weights, hp, gm, generated[generated.len() - 1], &mut kv_caches, pos, pos) {
                    Ok(tok) => tok,
                    Err(e) => {
                        eprintln!("[moe] forward_decode_gpu_sampled 失败: {}，回退到 logits 路径", e);
                        let logits = forward_decode_gpu(&weights, hp, gm, generated[generated.len() - 1], &mut kv_caches, pos, pos)
                            .map_err(|e| anyhow::anyhow!(e))?;
                        sampler.sample_with_rng(&logits, &mut rng)
                    }
                }
            } else {
                // Step 1+: graph replay 但 CPU 采样 (D2H logits)
                let pos = prompt_tokens.len() + step - 1;
                let logits = match forward_decode_gpu(&weights, hp, gm, generated[generated.len() - 1], &mut kv_caches, pos, pos) {
                    Ok(l) => l,
                    Err(e) => {
                        eprintln!("[moe] forward_decode_gpu 失败: {}，回退到 hybrid 路径", e);
                        hidden = forward_token_hybrid(&weights, hp, gm, generated[generated.len() - 1], &mut kv_caches, pos, pos)
                            .map_err(|e| anyhow::anyhow!(e))?;
                        compute_logits_hybrid(gm, hp, &hidden).map_err(|e| anyhow::anyhow!(e))?
                    }
                };
                sampler.sample_with_rng(&logits, &mut rng)
            }
        } else {
            // 纯 CPU 路径
            let logits = cpu::compute_logits_direct(&weights, hp, &hidden)
                .map_err(|e| anyhow::anyhow!(e))?;
            if step == 0 {
                print_top5_logits(&logits, &tokenizer, "CPU");
            }
            sampler.sample_with_rng(&logits, &mut rng)
        };
        #[cfg(not(feature = "cuda"))]
        let next_token = {
            let logits = cpu::compute_logits_direct(&weights, hp, &hidden)
                .map_err(|e| anyhow::anyhow!(e))?;
            if step == 0 {
                print_top5_logits(&logits, &tokenizer, "CPU");
            }
            sampler.sample_with_rng(&logits, &mut rng)
        };

        generated.push(next_token);

        // 流式输出: 解析特殊 token,带颜色区分 thinking / answer / end
        // - <gMASK>/<|sop|>/问答: 静默（前缀）
        // -  think : 开始 thinking 段，灰色显示
        // - 问答: 结束 thinking，恢复正常显示
        // - <|end|> (154820): 生成结束，停止
        let stop = if args.no_stream {
            next_token == 154820
        } else {
            stream_token(&tokenizer, next_token, &mut stream_state)
        };
        if stop {
            break;
        }

        // 非 GPU decode 路径需要 forward 到下一 hidden state
        if step + 1 < n_gen {
            #[cfg(feature = "cuda")]
            {
                if !use_full_gpu_decode || step == 0 {
                    let pos = prompt_tokens.len() + step;
                    hidden = if let Some(ref gm) = gpu_model {
                        forward_token_hybrid(&weights, hp, gm, next_token, &mut kv_caches, pos, pos)
                            .map_err(|e| anyhow::anyhow!(e))?
                    } else {
                        cpu::forward_token_direct(&weights, hp, next_token, &mut kv_caches, pos, pos)
                            .map_err(|e| anyhow::anyhow!(e))?
                    };
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let pos = prompt_tokens.len() + step;
                hidden = cpu::forward_token_direct(&weights, hp, next_token, &mut kv_caches, pos, pos)
                    .map_err(|e| anyhow::anyhow!(e))?;
            }
        }
    }
    let gen_ms = t_gen.elapsed().as_millis();
    let gen_tps = n_gen as f64 / (gen_ms as f64 / 1000.0);

    // 流式输出收尾: 若以 thinking 段结尾，需要关闭灰色
    if stream_state.in_think {
        print!("\x1b[0m");
        println!();
    }
    println!();
    // 仅在 --no-stream 模式下输出完整 token 序列与文本（流式模式已逐 token 打印）
    if args.no_stream {
        eprintln!("--- 生成 token IDs ---");
        print!("{}", generated.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(", "));
        println!();
        eprintln!("--- 生成文本 ---");
        println!("{}", tokenizer.decode(&generated, true));
    }
    eprintln!("--- 性能统计 ---");
    eprintln!(
        "Prompt: {:.1} t/s ({} tokens in {}ms)",
        prefill_tps, prompt_tokens.len(), prefill_ms
    );
    eprintln!(
        "Generation: {:.1} t/s ({} tokens in {}ms)",
        gen_tps, n_gen, gen_ms
    );

    Ok(())
}

/// 流式输出状态: 跟踪当前是否处于 thinking 段
struct StreamState {
    in_think: bool,
}

/// 输出单个 token,根据特殊 token 切换显示模式。返回 true 表示遇到 EOS/`<|end|>`应停止生成。
/// 与 llama-cli 对齐: thinking 段两端输出 `[Start thinking]` / `[End thinking]` 标签,
/// thinking 内容以灰色 (ANSI \x1b[2m dim) 显示, 普通回复为默认颜色。
fn stream_token(tok: &Tokenizer, id: u32, state: &mut StreamState) -> bool {
    // GLM-4.7 特殊 token（与 llama-cli 对齐）
    // 154820: <|end|> (eos)
    // 154827: 问答 (user)
    // 154828: 问答 (assistant)
    // 154841: <think> (think 开始)
    // 154842: </think> (think 结束)
    match id {
        154820 => {
            // <|end|>: 生成结束
            if state.in_think {
                print!("\x1b[0m");
            }
            println!();
            return true;
        }
        154841 => {
            // <|think|>: 开始 thinking, 输出 [Start thinking] 标签 + 灰色
            if !state.in_think {
                println!();
                println!("[Start thinking]");
                print!("\x1b[2m"); // dim/gray
                state.in_think = true;
            }
        }
        154842 => {
            // </s>: 结束 thinking, 恢复正常颜色 + 输出 [End thinking] 标签
            if state.in_think {
                print!("\x1b[0m");
                println!();
                println!("[End thinking]");
                state.in_think = false;
            }
        }
        154827 | 154828 => {
            // 问答 / 问答: 通常是 prompt 末尾或消息边界,不输出
        }
        _ => {
            // 普通 token: 解码字节并打印
            // thinking 段已是灰色，正常段为默认颜色
            let bytes = tok.decode_bytes(id);
            use std::io::Write;
            std::io::stdout().write_all(&bytes).ok();
            std::io::stdout().flush().ok();
        }
    }
    false
}
