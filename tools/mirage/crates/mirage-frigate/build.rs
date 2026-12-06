// The binary finds libcactus.so next to itself ($ORIGIN) or in ../lib.
fn main() {
    println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN:$ORIGIN/../lib");
}
