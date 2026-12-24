// SPDX-License-Identifier: Apache-2.0
// Standalone test for mg_q4_gemv_bf16_g32 (gs=32 GEMV) vs host reference.
// Usage: test_g32_gemv KERNELS_DIR [K] [N] [M]
#include "l0_runtime.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)((u >> 16) + ((u >> 16) & 1u));
}
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    int exp = (int)((u >> 23) & 0xFF) - 112;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp >= 16) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) return (uint16_t)(sign | (uint16_t)((mant >> 13) & 0x3FFu));
    return (uint16_t)(sign | ((uint16_t)(exp << 10)) | (uint16_t)((mant >> 13) & 0x3FFu));
}
static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u) << 16);
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) u = sign | (mant << 13);
    else if (exp == 31) u = sign | 0x7F800000u | (mant << 13);
    else u = sign | ((uint32_t)(exp + 112) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s KERNELS_DIR [K] [N] [M]\n", argv[0]);
        return 2;
    }
    const int K = argc > 2 ? std::atoi(argv[2]) : 6656;
    const int N = argc > 3 ? std::atoi(argv[3]) : 64;
    const int M = argc > 4 ? std::atoi(argv[4]) : 1;
    const int GS = 32;
    const int G = K / GS;
    std::fprintf(stderr, "test: K=%d N=%d M=%d GS=%d G=%d\n", K, N, M, GS, G);

    // Deterministic pseudo-random data.
    uint32_t rng = 12345;
    auto rnd = [&]() { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xFFFFFFu; };
    auto rndf = [&]() { return ((int)rnd() % 2001 - 1000) / 1000.0f; }; // [-1, 1]

    // x[M, K] bf16
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& v : x) v = f32_to_bf16(rndf());
    // Wp[N, K/2] packed nibbles, low nibble first
    std::vector<uint8_t> wp((size_t)N * (K / 2));
    for (auto& v : wp) v = (uint8_t)(rnd() & 0xFFu);
    // scales/offsets [G, N] transposed (as loader uploads)
    std::vector<uint16_t> sc((size_t)G * N), off((size_t)G * N);
    for (int g = 0; g < G; ++g)
        for (int n = 0; n < N; ++n) {
            sc[(size_t)g * N + n] = f32_to_f16(0.001f + 0.0001f * (rnd() % 10));
            off[(size_t)g * N + n] = f32_to_f16(-7.0f + 0.1f * (rnd() % 10));
        }

    // Host reference: y[m, n] = sum_g sc[g,n] * (sum_{k in group} x[m,k] * (q + off[g,n]))
    std::vector<float> ref((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int g = 0; g < G; ++g) {
                float s = f16_to_f32(sc[(size_t)g * N + n]);
                float o = f16_to_f32(off[(size_t)g * N + n]);
                float dot = 0.0f, sx = 0.0f;
                for (int k = 0; k < GS; ++k) {
                    int kk = g * GS + k;
                    uint8_t byte = wp[(size_t)n * (K / 2) + kk / 2];
                    float q = (k % 2 == 0) ? (float)(byte & 0xF) : (float)((byte >> 4) & 0xF);
                    float xv = bf16_to_f32(x[(size_t)m * K + kk]);
                    dot += xv * q;
                    sx += xv;
                }
                acc += (dot + o * sx) * s;
            }
            ref[(size_t)m * N + n] = acc;
        }

    xe2::L0Runtime rt(0);
    auto mod = rt.load_module(argv[1], "muse_glimmer_ops_decode128",
                              "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -DMG_DECODE128_ONLY");
    auto kern = rt.get_kernel(mod, "mg_q4_gemv_bf16_g32");
    void* dx = rt.alloc_device(x.size() * 2);
    void* dw = rt.alloc_device(wp.size());
    void* dsc = rt.alloc_device(sc.size() * 2);
    void* doff = rt.alloc_device(off.size() * 2);
    void* dy = rt.alloc_device((size_t)M * N * 2);
    rt.h2d(dx, x.data(), x.size() * 2);
    rt.h2d(dw, wp.data(), wp.size());
    rt.h2d(dsc, sc.data(), sc.size() * 2);
    rt.h2d(doff, off.data(), off.size() * 2);
    rt.launch(kern, (uint32_t)((N + 7) / 8), 1, 1, 128, 1, 1,
              dx, dw, dsc, doff, dy, M, K, N);
    rt.sync();
    std::vector<uint16_t> got((size_t)M * N);
    rt.d2h(got.data(), dy, got.size() * 2);

    double max_abs = 0.0, max_rel = 0.0;
    int bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        float gv = bf16_to_f32(got[i]);
        double d = std::fabs((double)gv - (double)ref[i]);
        if (d > max_abs) max_abs = d;
        if (std::fabs(ref[i]) > 1e-6) max_rel = std::max(max_rel, d / std::fabs((double)ref[i]));
        if (d > 0.02) ++bad;
    }
    std::printf("M=%d K=%d N=%d: max_abs_err=%.6f max_rel_err=%.6f bad=%d/%zu\n",
                M, K, N, max_abs, max_rel, bad, got.size());
    if (bad > 0) {
        std::printf("first 8 got vs ref:\n");
        for (size_t i = 0; i < std::min<size_t>(8, got.size()); ++i)
            std::printf("  [%zu] got=%.5f ref=%.5f\n", i, bf16_to_f32(got[i]), ref[i]);
        return 1;
    }
    return 0;
}
