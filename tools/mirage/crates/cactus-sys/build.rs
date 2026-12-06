// Links the prebuilt Cactus engine. The static libcactus.a needs LLVM libc++, so we link the
// self-contained libcactus.so from the runtime wheel instead (only libc/libm/libpthread/libdl).
// CACTUS_LIB_DIR points at the folder holding libcactus.so (default: <repo>/vendor/cactus,
// filled by tools/engine/fetch.sh).
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CACTUS_LIB_DIR");
    let dir = match std::env::var("CACTUS_LIB_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../../vendor/cactus"),
    };
    let lib = dir.join("libcactus.so");
    if !lib.exists() {
        panic!("{} not found: run tools/engine/fetch.sh or set CACTUS_LIB_DIR", lib.display());
    }
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=dylib=cactus");
    // Exposed to dependants as DEP_CACTUS_LIB_DIR (used for the rpath in tests/examples).
    println!("cargo:lib_dir={}", dir.display());
}
