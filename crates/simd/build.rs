//! Compiles the packed INT8 GEMV kernel with clang for wasm32 and links the object into the
//! crate. Enabled only for wasm32 builds with the `c-kernel` feature.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=c/gemv4.c");
    let target = std::env::var("TARGET").unwrap_or_default();
    let enabled = std::env::var("CARGO_FEATURE_C_KERNEL").is_ok() && target.starts_with("wasm32");
    if !enabled {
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
            "c/gemv4.c",
            "-o",
        ])
        .arg(&object)
        .status()
        .expect("failed to run clang");
    assert!(status.success(), "clang failed to build the wasm kernel");
    // Static archive so downstream crates link the symbol too (a bare link-arg does not
    // propagate through an rlib dependency).
    let archive = out_dir.join("libgleaphgemv.a");
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed to archive the wasm kernel");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=gleaphgemv");
}
