//! Links the Clang-built wasm kernel object when `c-kernel` is on. `glev-kernels-c` exports the
//! object path as `links` metadata, but a wasm rlib dependency does not carry it into the final
//! link, so the consuming crate passes it explicitly (kernels/INTEGRATION.md).

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_GLEV_KERNELS_C_OBJECT");
    if std::env::var_os("CARGO_FEATURE_C_KERNEL").is_none() {
        return;
    }
    if let Ok(object) = std::env::var("DEP_GLEV_KERNELS_C_OBJECT") {
        println!("cargo:rustc-link-arg={object}");
    }
}
