//! Frigate `zmq` detector backend (frigate/detectors/plugins/zmq_ipc.py, REQ/REP).
//! Request: [header_json, tensor] with header {shape, dtype, model_type}; model management
//! requests are a single [header_json] with model_request / model_data.
//! Reply: one frame of 20x6 float32 rows [class_id, score, y_min, x_min, y_max, x_max] (0..1).
use crate::labels::{canonical, id_of};
use bytes::Bytes;
use mirage::Mirage;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use zeromq::{Socket, SocketRecv, SocketSend, ZmqMessage};

pub struct Config {
    pub listen: String,
    pub conf: f32,
    pub max_objects: u32,
}

fn json_reply(v: Value) -> ZmqMessage {
    ZmqMessage::from(Bytes::from(v.to_string()))
}

/// Converts the input tensor to packed RGB. Frigate sends [1,H,W,3] (nhwc) or [1,3,H,W] (nchw),
/// uint8, or float32 0..1/0..255 when input_dtype is float.
fn to_rgb(header: &Value, data: &[u8]) -> Result<(Vec<u8>, u32, u32), String> {
    let shape: Vec<usize> = header
        .get("shape")
        .and_then(|s| s.as_array())
        .ok_or("no shape")?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as usize)
        .collect();
    let dims: Vec<usize> = shape.iter().copied().filter(|&d| d != 1 || shape.len() == 3).collect();
    let dims = if shape.len() == 4 { shape[1..].to_vec() } else { dims };
    if dims.len() != 3 {
        return Err(format!("unsupported shape {shape:?}"));
    }
    let dtype = header.get("dtype").and_then(|d| d.as_str()).unwrap_or("uint8");
    let vals: Vec<u8> = match dtype {
        "uint8" => data.to_vec(),
        "float32" => {
            let f: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let max = f.iter().copied().fold(0.0f32, f32::max);
            let scale = if max <= 1.0 { 255.0 } else { 1.0 };
            f.iter().map(|v| (v * scale).clamp(0.0, 255.0) as u8).collect()
        }
        other => return Err(format!("unsupported dtype {other}")),
    };
    let (nchw, h, w) = if dims[2] == 3 { (false, dims[0], dims[1]) } else if dims[0] == 3 { (true, dims[1], dims[2]) } else {
        return Err(format!("no channel axis of 3 in {shape:?}"));
    };
    if vals.len() != w * h * 3 {
        return Err(format!("tensor has {} values for {shape:?}", vals.len()));
    }
    let rgb = if nchw {
        let mut out = vec![0u8; w * h * 3];
        for c in 0..3 {
            for i in 0..w * h {
                out[i * 3 + c] = vals[c * w * h + i];
            }
        }
        out
    } else {
        vals
    };
    Ok((rgb, w as u32, h as u32))
}

pub async fn run(engine: Arc<Mirage>, cfg: Config) -> anyhow::Result<()> {
    let mut sock = zeromq::RepSocket::new();
    sock.bind(&cfg.listen).await?;
    tracing::info!(listen = cfg.listen, conf = cfg.conf, "zmq detector ready");
    let options = json!({
        "sections": ["objects"],
        "fields": ["bbox", "score"],
        "max_objects": cfg.max_objects,
        "conf": cfg.conf,
    });
    let (mut frames, mut total_ms, mut window) = (0u64, 0u128, Instant::now());
    loop {
        let msg = sock.recv().await?;
        let parts: Vec<Bytes> = msg.into_vec();
        let header: Value = parts.first().and_then(|h| serde_json::from_slice(h).ok()).unwrap_or(Value::Null);
        if header.get("model_request").is_some() {
            sock.send(json_reply(json!({"model_available": true, "model_loaded": true}))).await?;
            continue;
        }
        if header.get("model_data").is_some() {
            // Frigate wants to push its model file; Mirage is already loaded, so accept and ignore.
            sock.send(json_reply(json!({"model_saved": true, "model_loaded": true}))).await?;
            continue;
        }
        let mut rows = [0f32; 20 * 6];
        let started = Instant::now();
        match parts.get(1).ok_or_else(|| "no tensor frame".to_string()).and_then(|t| to_rgb(&header, t)) {
            Ok((rgb, w, h)) => {
                let engine = engine.clone();
                let options = options.clone();
                let res = tokio::task::spawn_blocking(move || engine.describe(&rgb, w, h, &options)).await;
                match res {
                    Ok(Ok((d, _))) => {
                        let mut dets: Vec<(usize, f32, [f32; 4])> = d
                            .objects
                            .iter()
                            .filter_map(|o| {
                                let id = canonical(&o.name).and_then(id_of)?;
                                Some((id, o.score.unwrap_or(0.0), o.bbox?))
                            })
                            .collect();
                        dets.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for (i, (id, score, b)) in dets.into_iter().take(20).enumerate() {
                            // Mirage: [x1, y1, x2, y2] on 0..1000. Frigate: [y1, x1, y2, x2] on 0..1.
                            rows[i * 6..i * 6 + 6].copy_from_slice(&[id as f32, score, b[1] / 1000.0, b[0] / 1000.0, b[3] / 1000.0, b[2] / 1000.0]);
                        }
                    }
                    Ok(Err(e)) => tracing::warn!("mirage: {e}"),
                    Err(e) => tracing::warn!("worker: {e}"),
                }
            }
            Err(e) => tracing::warn!("bad request: {e}"),
        }
        let bytes: Vec<u8> = rows.iter().flat_map(|f| f.to_le_bytes()).collect();
        sock.send(ZmqMessage::from(Bytes::from(bytes))).await?;
        frames += 1;
        total_ms += started.elapsed().as_millis();
        if window.elapsed().as_secs() >= 60 {
            tracing::info!(frames, avg_ms = (total_ms / frames.max(1) as u128) as u64, "detector stats");
            (frames, total_ms, window) = (0, 0, Instant::now());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nchw() {
        let h = json!({"shape": [1, 3, 1, 2], "dtype": "uint8"});
        let (rgb, w, hh) = to_rgb(&h, &[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!((w, hh), (2, 1));
        assert_eq!(rgb, vec![1, 3, 5, 2, 4, 6]);
        let h = json!({"shape": [1, 1, 2, 3], "dtype": "uint8"});
        assert_eq!(to_rgb(&h, &[1, 2, 3, 4, 5, 6]).unwrap().0, vec![1, 2, 3, 4, 5, 6]);
    }
}
