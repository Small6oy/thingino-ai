//! Mirage (Cactus-Compute/mirage, 51.3M params, 2-bit .cact) through the Cactus engine.
//!
//! The engine holds one model in process-global state, so there is exactly one [`Mirage`] per
//! process ([`Mirage::load`] fails the second time) and every call takes a lock.
mod output;

pub use output::*;

use std::ffi::{CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

static LOADED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("reading {0}: {1}")]
    Io(String, std::io::Error),
    #[error("a Mirage engine is already loaded in this process")]
    AlreadyLoaded,
    #[error("cactus: {0}")]
    Engine(String),
    #[error("{0} is not a Mirage (vision) model")]
    NotVision(String),
    #[error("bad input: {0}")]
    Input(String),
    #[error("bad engine output: {0}")]
    Output(String),
}

pub struct Mirage {
    out: Mutex<Vec<u8>>,
}

/// One result with the time the engine took.
pub struct Described {
    pub raw: String,
    pub elapsed: Duration,
}

impl Mirage {
    /// Loads a `.cact` file. `threads` = 0 keeps the engine default (fast cores, at most 4).
    pub fn load(path: impl AsRef<Path>, threads: u32) -> Result<Self, Error> {
        let path = path.as_ref();
        let data = std::fs::read(path).map_err(|e| Error::Io(path.display().to_string(), e))?;
        if LOADED.swap(true, Ordering::SeqCst) {
            return Err(Error::AlreadyLoaded);
        }
        let rc = unsafe { cactus_sys::cactus_load(data.as_ptr(), data.len() as u64) };
        if rc < 0 {
            LOADED.store(false, Ordering::SeqCst);
            return Err(Error::Engine(last_error()));
        }
        if unsafe { cactus_sys::cactus_models() } & cactus_sys::CACTUS_VISION == 0 {
            LOADED.store(false, Ordering::SeqCst);
            return Err(Error::NotVision(path.display().to_string()));
        }
        if threads > 0 {
            unsafe { cactus_sys::cactus_set_threads(threads as i32) };
        }
        // The Python client uses 16 MiB; masks as polygons stay well under that.
        Ok(Mirage { out: Mutex::new(vec![0u8; 16 << 20]) })
    }

    /// Runs Mirage on packed RGB (width*height*3 bytes) and returns the engine's JSON text.
    /// `options` is the JSON object cactus_describe takes: sections, fields, conf (0..1),
    /// mask_format (largest|merged|polygons|bitmap), max_objects, max_tokens, agnostic_nms, form.
    pub fn describe_raw(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        options: &serde_json::Value,
    ) -> Result<Described, Error> {
        if width == 0 || height == 0 || rgb.len() != width as usize * height as usize * 3 {
            return Err(Error::Input(format!("rgb is {} bytes for {width}x{height}", rgb.len())));
        }
        let opts = CString::new(options.to_string()).map_err(|e| Error::Input(e.to_string()))?;
        let mut out = self.out.lock().unwrap_or_else(|p| p.into_inner());
        out[0] = 0;
        let start = Instant::now();
        let rc = unsafe {
            cactus_sys::cactus_describe(
                rgb.as_ptr(),
                width as i32,
                height as i32,
                opts.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                out.as_mut_ptr() as *mut _,
                out.len() as i32,
            )
        };
        let elapsed = start.elapsed();
        if rc < 0 {
            return Err(Error::Engine(last_error()));
        }
        let end = out.iter().position(|&b| b == 0).unwrap_or(out.len());
        let raw = String::from_utf8_lossy(&out[..end]).into_owned();
        Ok(Described { raw, elapsed })
    }

    /// Like [`describe_raw`](Self::describe_raw), parsed into [`Description`].
    pub fn describe(
        &self,
        rgb: &[u8],
        width: u32,
        height: u32,
        options: &serde_json::Value,
    ) -> Result<(Description, Duration), Error> {
        let d = self.describe_raw(rgb, width, height, options)?;
        let parsed = serde_json::from_str(&d.raw).map_err(|e| Error::Output(format!("{e}: {}", head(&d.raw))))?;
        Ok((parsed, d.elapsed))
    }
}

fn head(s: &str) -> &str {
    let mut n = s.len().min(200);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    &s[..n]
}

fn last_error() -> String {
    let p = unsafe { cactus_sys::cactus_last_error() };
    if p.is_null() {
        return "unknown error".into();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}
