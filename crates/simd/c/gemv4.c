// Packed INT8 GEMV: 4 output rows per pass, weights interleaved
// packed[block][chunk][row_in_block][16].
#include <wasm_simd128.h>
#include <stdint.h>

__attribute__((visibility("default")))
void gleaph_gemv4(const int8_t *packed, const int8_t *x, const float *scales,
                  float *out, const int rows, const int cols, const float x_scale) {
    const int chunks = cols / 16;
    int row = 0;
    for (; row + 4 <= rows; row += 4) {
        v128_t acc0 = wasm_i32x4_splat(0), acc1 = wasm_i32x4_splat(0);
        v128_t acc2 = wasm_i32x4_splat(0), acc3 = wasm_i32x4_splat(0);
        const int8_t *p = packed + (int64_t)(row / 4) * chunks * 64;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            v128_t xv = wasm_v128_load(x + chunk * 16);
            v128_t xlo = wasm_i16x8_extend_low_i8x16(xv);
            v128_t xhi = wasm_i16x8_extend_high_i8x16(xv);
            v128_t w0 = wasm_v128_load(p + chunk * 64);
            v128_t w1 = wasm_v128_load(p + chunk * 64 + 16);
            v128_t w2 = wasm_v128_load(p + chunk * 64 + 32);
            v128_t w3 = wasm_v128_load(p + chunk * 64 + 48);
            acc0 = wasm_i32x4_add(acc0, wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0), xlo),
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0), xhi)));
            acc1 = wasm_i32x4_add(acc1, wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1), xlo),
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1), xhi)));
            acc2 = wasm_i32x4_add(acc2, wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w2), xlo),
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w2), xhi)));
            acc3 = wasm_i32x4_add(acc3, wasm_i32x4_add(
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w3), xlo),
                wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w3), xhi)));
        }
        v128_t accs[4] = {acc0, acc1, acc2, acc3};
        for (int lane = 0; lane < 4; ++lane) {
            int32_t sum = wasm_i32x4_extract_lane(accs[lane], 0)
                        + wasm_i32x4_extract_lane(accs[lane], 1)
                        + wasm_i32x4_extract_lane(accs[lane], 2)
                        + wasm_i32x4_extract_lane(accs[lane], 3);
            out[row + lane] = (float)sum * scales[row + lane] * x_scale;
        }
    }
}

// Four tokens x four output rows: weight loads are shared by all four token rows.
__attribute__((visibility("default")))
void gleaph_gemv4x4(const int8_t *packed, const int8_t *x, const float *x_scales,
                    const float *scales, float *out, const int rows, const int cols) {
    const int chunks = cols / 16;
    int row = 0;
    for (; row + 4 <= rows; row += 4) {
        v128_t acc[4][4];
        for (int t = 0; t < 4; ++t)
            for (int r = 0; r < 4; ++r) acc[t][r] = wasm_i32x4_splat(0);
        const int8_t *p = packed + (int64_t)(row / 4) * chunks * 64;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            v128_t w[4];
            for (int r = 0; r < 4; ++r) w[r] = wasm_v128_load(p + chunk * 64 + r * 16);
            v128_t wlo[4], whi[4];
            for (int r = 0; r < 4; ++r) {
                wlo[r] = wasm_i16x8_extend_low_i8x16(w[r]);
                whi[r] = wasm_i16x8_extend_high_i8x16(w[r]);
            }
            for (int t = 0; t < 4; ++t) {
                v128_t xv = wasm_v128_load(x + t * cols + chunk * 16);
                v128_t xlo = wasm_i16x8_extend_low_i8x16(xv);
                v128_t xhi = wasm_i16x8_extend_high_i8x16(xv);
                for (int r = 0; r < 4; ++r) {
                    acc[t][r] = wasm_i32x4_add(acc[t][r], wasm_i32x4_add(
                        wasm_i32x4_dot_i16x8(wlo[r], xlo),
                        wasm_i32x4_dot_i16x8(whi[r], xhi)));
                }
            }
        }
        for (int t = 0; t < 4; ++t) {
            for (int r = 0; r < 4; ++r) {
                int32_t sum = wasm_i32x4_extract_lane(acc[t][r], 0)
                            + wasm_i32x4_extract_lane(acc[t][r], 1)
                            + wasm_i32x4_extract_lane(acc[t][r], 2)
                            + wasm_i32x4_extract_lane(acc[t][r], 3);
                out[t * rows + row + r] = (float)sum * scales[row + r] * x_scales[t];
            }
        }
    }
}

// Eight tokens x four output rows.
__attribute__((visibility("default")))
void gleaph_gemv8x4(const int8_t *packed, const int8_t *x, const float *x_scales,
                    const float *scales, float *out, const int rows, const int cols) {
    const int chunks = cols / 16;
    int row = 0;
    for (; row + 4 <= rows; row += 4) {
        v128_t acc[8][4];
        for (int t = 0; t < 8; ++t)
            for (int r = 0; r < 4; ++r) acc[t][r] = wasm_i32x4_splat(0);
        const int8_t *p = packed + (int64_t)(row / 4) * chunks * 64;
        for (int chunk = 0; chunk < chunks; ++chunk) {
            v128_t wlo[4], whi[4];
            for (int r = 0; r < 4; ++r) {
                v128_t w = wasm_v128_load(p + chunk * 64 + r * 16);
                wlo[r] = wasm_i16x8_extend_low_i8x16(w);
                whi[r] = wasm_i16x8_extend_high_i8x16(w);
            }
            for (int t = 0; t < 8; ++t) {
                v128_t xv = wasm_v128_load(x + t * cols + chunk * 16);
                v128_t xlo = wasm_i16x8_extend_low_i8x16(xv);
                v128_t xhi = wasm_i16x8_extend_high_i8x16(xv);
                for (int r = 0; r < 4; ++r) {
                    acc[t][r] = wasm_i32x4_add(acc[t][r], wasm_i32x4_add(
                        wasm_i32x4_dot_i16x8(wlo[r], xlo),
                        wasm_i32x4_dot_i16x8(whi[r], xhi)));
                }
            }
        }
        for (int t = 0; t < 8; ++t)
            for (int r = 0; r < 4; ++r) {
                int32_t sum = wasm_i32x4_extract_lane(acc[t][r], 0)
                            + wasm_i32x4_extract_lane(acc[t][r], 1)
                            + wasm_i32x4_extract_lane(acc[t][r], 2)
                            + wasm_i32x4_extract_lane(acc[t][r], 3);
                out[t * rows + row + r] = (float)sum * scales[row + r] * x_scales[t];
            }
    }
}
