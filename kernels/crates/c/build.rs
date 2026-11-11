//! Compiles the hand-written Wasm SIMD kernels with clang and archives them. `links` metadata makes
//! the archive reach the final artifact of any crate that depends on `glev-kernels-c`.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../simd/c/gemv4.c");
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.starts_with("wasm32") {
        return;
    }
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let object = out_dir.join("gemv4.o");
    let clang = std::env::var("CLANG").unwrap_or_else(|_| "clang".into());
    let status = Command::new(&clang)
        .args([
            "--target=wasm32",
            "-msimd128",
            "-O3",
            "-c",
            "../simd/c/gemv4.c",
            "-o",
        ])
        .arg(&object)
        .status()
        .expect("failed to run clang");
    assert!(status.success(), "clang failed to build the wasm kernels");
    // The object is passed to the final wasm link by the consuming canister's build script:
    // `ar` on macOS produces a BSD archive that wasm-ld cannot index reliably.
    println!("cargo:object={}", object.display());
}
