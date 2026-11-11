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
    let archive = out_dir.join("libglevgemv.a");
    let status = Command::new("ar")
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .status()
        .expect("failed to run ar");
    assert!(status.success(), "ar failed to archive the wasm kernels");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=glevgemv");
    // `links` metadata for direct dependents that must add the archive to their own final link.
    println!("cargo:lib_dir={}", out_dir.display());
    println!("cargo:lib=glevgemv");
}
