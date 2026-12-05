//! Transcendental functions with one implementation on every target.
//!
//! `f32::exp` and friends call the platform libm on native targets but the compiler-builtins
//! port of musl libm on wasm32, so the canister and a native client disagree in the last ulp.
//! INT8 activation quantization can amplify that into visible embedding differences, so all
//! inference code goes through the `libm` crate here instead.

#[inline]
pub fn exp(value: f32) -> f32 {
    libm::expf(value)
}

#[inline]
pub fn exp_f64(value: f64) -> f64 {
    libm::exp(value)
}

#[inline]
pub fn tanh(value: f32) -> f32 {
    libm::tanhf(value)
}

#[inline]
pub fn powf(base: f32, exponent: f32) -> f32 {
    libm::powf(base, exponent)
}

#[inline]
pub fn sin(value: f32) -> f32 {
    libm::sinf(value)
}

#[inline]
pub fn cos(value: f32) -> f32 {
    libm::cosf(value)
}
