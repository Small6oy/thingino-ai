//! Raw bindings to `cactus.h` (Cactus engine 4.2.2, Apache-2.0).
//!
//! The engine keeps one loaded model set in process-global state and is not documented as
//! thread-safe: callers must serialise every call (the `mirage` crate does this).
#![allow(non_camel_case_types)]
use std::os::raw::{c_char, c_float, c_int, c_uchar, c_ulonglong};

pub const CACTUS_TEXT: c_int = 1;
pub const CACTUS_SPEECH: c_int = 2;
pub const CACTUS_VISION: c_int = 4;

extern "C" {
    pub fn cactus_load(cact: *const c_uchar, n: c_ulonglong) -> c_int;
    pub fn cactus_models() -> c_int;
    pub fn cactus_last_error() -> *const c_char;
    pub fn cactus_set_threads(threads: c_int);
    pub fn cactus_reset();
    pub fn cactus_describe(
        rgb: *const c_uchar,
        width: c_int,
        height: c_int,
        options: *const c_char,
        language: *const c_char,
        keywords: *const c_char,
        out: *mut c_char,
        out_capacity: c_int,
    ) -> c_int;
    pub fn cactus_embed(
        input: *const c_char,
        pcm: *const c_float,
        samples: c_int,
        out: *mut c_float,
        out_capacity: c_int,
    ) -> c_int;
}
