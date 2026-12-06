//! mirage-frigate: Mirage (Cactus-Compute) for Frigate.
//!   describe  run Mirage on image files (timing, caption, raw JSON)
//!   genai     OpenAI-style server for Frigate's genai (object descriptions)
//!   detector  ZMQ server for Frigate's `zmq` detector
//!   labelmap  print the labelmap the detector uses
//!   health    container healthcheck (TCP connect)
mod caption;
mod detector;
mod genai;
mod labels;

use clap::{Parser, Subcommand};
use mirage::Mirage;
use serde_json::Value;
use std::sync::Arc;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    /// Mirage .cact weights.
    #[arg(long, env = "MIRAGE_MODEL", default_value = "/models/mirage.cact", global = true)]
    model: String,
    /// Engine worker threads (0 = engine default: fast cores, at most 4).
    #[arg(long, env = "MIRAGE_THREADS", default_value_t = 0, global = true)]
    threads: u32,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Describe {
        /// cactus_describe options as JSON.
        #[arg(long, default_value = "{}")]
        options: String,
        /// Frigate label to focus the caption on.
        #[arg(long)]
        label: Option<String>,
        /// Print only "<ms> <file> <caption>" lines.
        #[arg(long)]
        brief: bool,
        /// Print one JSON object per file: {file, w, h, ms, caption, mirage}.
        #[arg(long)]
        jsonl: bool,
        files: Vec<String>,
    },
    Genai {
        #[arg(long, env = "MIRAGE_GENAI_LISTEN", default_value = "0.0.0.0:8099")]
        listen: String,
        #[arg(long, env = "MIRAGE_GENAI_OPTIONS", default_value = r#"{"max_objects":16,"fields":["bbox","score","position","description"]}"#)]
        options: String,
        #[arg(long, env = "MIRAGE_MODEL_ID", default_value = "mirage")]
        model_id: String,
    },
    Detector {
        #[arg(long, env = "MIRAGE_ZMQ_LISTEN", default_value = "tcp://0.0.0.0:5555")]
        listen: String,
        /// Mirage confidence floor (Frigate filters again with its own min_score/threshold).
        #[arg(long, env = "MIRAGE_CONF", default_value_t = 0.25)]
        conf: f32,
        #[arg(long, env = "MIRAGE_MAX_OBJECTS", default_value_t = 20)]
        max_objects: u32,
    },
    Labelmap,
    /// Exit 0 if something listens on ADDR (container healthcheck; the image has no shell tools).
    Health {
        #[arg(default_value = "127.0.0.1:8099")]
        addr: String,
    },
}

fn parse_json(s: &str) -> anyhow::Result<Value> {
    let v: Value = serde_json::from_str(s)?;
    anyhow::ensure!(v.is_object(), "options must be a JSON object");
    Ok(v)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let cli = Cli::parse();
    if let Cmd::Health { addr } = &cli.cmd {
        let a: std::net::SocketAddr = addr.parse()?;
        std::net::TcpStream::connect_timeout(&a, std::time::Duration::from_secs(3))?;
        return Ok(());
    }
    if let Cmd::Labelmap = cli.cmd {
        for (i, l) in labels::LABELS.iter().enumerate() {
            println!("{i} {l}");
        }
        return Ok(());
    }
    let t = std::time::Instant::now();
    let engine = Arc::new(Mirage::load(&cli.model, cli.threads)?);
    tracing::info!(model = cli.model, threads = cli.threads, ms = t.elapsed().as_millis() as u64, "mirage loaded");
    match cli.cmd {
        Cmd::Describe { options, label, brief, jsonl, files } => {
            let options = parse_json(&options)?;
            for f in files {
                let bytes = std::fs::read(&f)?;
                let img = genai::decode(&bytes).map_err(anyhow::Error::msg)?;
                let (w, h) = img.dimensions();
                let d = engine.describe_raw(img.as_raw(), w, h, &options)?;
                let parsed: mirage::Description = serde_json::from_str(&d.raw)?;
                let cap = caption::caption(&parsed, label.as_deref());
                if jsonl {
                    let v = serde_json::json!({"file": f, "w": w, "h": h, "ms": d.elapsed.as_millis() as u64, "caption": cap, "mirage": parsed});
                    println!("{v}");
                } else if brief {
                    println!("{} {f} {cap}", d.elapsed.as_millis());
                } else {
                    println!("== {f} {w}x{h} {} ms\n{cap}\n{}", d.elapsed.as_millis(), d.raw);
                }
            }
        }
        Cmd::Genai { listen, options, model_id } => {
            let ctx = Arc::new(genai::Ctx { engine, options: parse_json(&options)?, model_id, served: Default::default() });
            let l = tokio::net::TcpListener::bind(&listen).await?;
            tracing::info!(listen, "genai server ready");
            axum::serve(l, genai::router(ctx)).with_graceful_shutdown(async { tokio::signal::ctrl_c().await.ok(); }).await?;
        }
        Cmd::Detector { listen, conf, max_objects } => {
            tokio::select! {
                r = detector::run(engine, detector::Config { listen, conf, max_objects }) => r?,
                _ = tokio::signal::ctrl_c() => {}
            }
        }
        Cmd::Labelmap | Cmd::Health { .. } => unreachable!(),
    }
    Ok(())
}
