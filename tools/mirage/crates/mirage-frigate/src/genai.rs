//! OpenAI-style chat completions for Frigate's `genai` (provider: openai, base_url: .../v1).
//! Frigate sends one user message: a text prompt plus JPEG images as data: URLs. We run Mirage on
//! the largest image and answer with a caption (or the raw JSON, see `mirage.format`).
use crate::caption::{caption, label_from_prompt};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use mirage::Mirage;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Ctx {
    pub engine: Arc<Mirage>,
    pub options: Value,
    pub model_id: String,
    pub served: AtomicU64,
}

pub fn router(ctx: Arc<Ctx>) -> Router {
    Router::new()
        .route("/healthz", get(|| async { "ok" }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/describe", post(describe))
        .with_state(ctx)
}

fn err(code: StatusCode, msg: impl ToString) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string(), "type": "invalid_request_error"}}))).into_response()
}

async fn models(State(ctx): State<Arc<Ctx>>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": ctx.model_id, "object": "model", "owned_by": "cactus-compute"}]}))
}

/// Pulls the prompt text and decoded images out of an OpenAI chat request.
fn parse_request(req: &Value) -> Result<(String, Vec<Vec<u8>>), String> {
    let messages = req.get("messages").and_then(|m| m.as_array()).ok_or("no messages")?;
    let mut prompt = String::new();
    let mut images = Vec::new();
    for m in messages.iter().filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user")) {
        match m.get("content") {
            Some(Value::String(s)) => prompt.push_str(s),
            Some(Value::Array(parts)) => {
                for p in parts {
                    match p.get("type").and_then(|t| t.as_str()) {
                        Some("text") => prompt.push_str(p.get("text").and_then(|t| t.as_str()).unwrap_or("")),
                        Some("image_url") => {
                            let url = p.pointer("/image_url/url").and_then(|u| u.as_str()).ok_or("image_url without url")?;
                            let b64 = url.split_once("base64,").map(|(_, b)| b).ok_or("only data: base64 image URLs are supported")?;
                            let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).map_err(|e| format!("base64: {e}"))?;
                            images.push(bytes);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok((prompt, images))
}

pub fn decode(bytes: &[u8]) -> Result<image::RgbImage, String> {
    image::load_from_memory(bytes).map(|i| i.to_rgb8()).map_err(|e| format!("image: {e}"))
}

async fn chat(State(ctx): State<Arc<Ctx>>, Json(req): Json<Value>) -> Response {
    let (prompt, images) = match parse_request(&req) {
        Ok(x) => x,
        Err(e) => return err(StatusCode::BAD_REQUEST, e),
    };
    if images.is_empty() {
        // Text-only requests (chat, review summaries) are not what Mirage does.
        return err(StatusCode::BAD_REQUEST, "mirage needs at least one image");
    }
    let mopt = req.get("mirage").cloned().unwrap_or(Value::Null);
    let format = mopt.get("format").and_then(|f| f.as_str()).unwrap_or("text").to_string();
    let mut options = ctx.options.clone();
    if let (Some(base), Some(extra)) = (options.as_object_mut(), mopt.get("options").and_then(|o| o.as_object())) {
        for (k, v) in extra {
            base.insert(k.clone(), v.clone());
        }
    }
    let label = label_from_prompt(&prompt);
    let engine = ctx.engine.clone();
    let n_images = images.len();
    let res = tokio::task::spawn_blocking(move || -> Result<(String, Value, u128, (u32, u32)), String> {
        // Largest image wins (snapshot crop or the biggest thumbnail); ties -> the middle one.
        let mut decoded: Vec<image::RgbImage> = images.iter().map(|b| decode(b)).collect::<Result<_, _>>()?;
        let best = decoded.iter().map(|i| i.width() as u64 * i.height() as u64).max().unwrap_or(0);
        let candidates: Vec<usize> = (0..decoded.len()).filter(|&i| decoded[i].width() as u64 * decoded[i].height() as u64 == best).collect();
        let img = decoded.swap_remove(candidates[candidates.len() / 2]);
        let (w, h) = img.dimensions();
        let (d, took) = engine.describe(img.as_raw(), w, h, &options).map_err(|e| e.to_string())?;
        let raw = serde_json::to_value(&d).unwrap_or(Value::Null);
        Ok((caption(&d, label), raw, took.as_millis(), (w, h)))
    })
    .await;
    let (text, raw, ms, (w, h)) = match res {
        Ok(Ok(x)) => x,
        Ok(Err(e)) => return err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    let n = ctx.served.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(n, label = label.unwrap_or("-"), images = n_images, w, h, ms, "{text}");
    let content = match format.as_str() {
        "json" => raw.to_string(),
        "both" => format!("{text}\n{raw}"),
        _ => text,
    };
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Json(json!({
        "id": format!("chatcmpl-mirage-{n}"),
        "object": "chat.completion",
        "created": created,
        "model": ctx.model_id,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "mirage": {"ms": ms, "width": w, "height": h, "label": label},
    }))
    .into_response()
}

/// POST an image (JPEG/PNG body) -> Mirage JSON plus caption. Query-free; for scripts and HA.
async fn describe(State(ctx): State<Arc<Ctx>>, body: Bytes) -> Response {
    let engine = ctx.engine.clone();
    let options = ctx.options.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let img = decode(&body)?;
        let (w, h) = img.dimensions();
        let (d, took) = engine.describe(img.as_raw(), w, h, &options).map_err(|e| e.to_string())?;
        Ok(json!({"caption": caption(&d, None), "ms": took.as_millis() as u64, "width": w, "height": h, "mirage": d}))
    })
    .await;
    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => err(StatusCode::UNPROCESSABLE_ENTITY, e),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}
