//! `moe-server` — 兼容 OpenAI/Anthropic 的 HTTP API。
//!
//! 步骤 4 完整实现流式传输、工具调用映射、磁盘 KV 缓存策略。

use axum::{routing::post, Router};
use std::sync::Arc;

#[derive(Clone)]
struct AppState {
    // 步骤 4: 持有 Model + Session pool
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let state = Arc::new(AppState {});

    let app = Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    eprintln!("[moe-server] 监听 http://0.0.0.0:8080");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn chat_completions() -> &'static str {
    // 步骤 4 实现
    "{\"error\": \"not implemented\"}"
}

async fn completions() -> &'static str {
    "{\"error\": \"not implemented\"}"
}
