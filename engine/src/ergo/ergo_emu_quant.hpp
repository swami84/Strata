// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_emu_quant.hpp - emulate 3-bit or 2-bit routed experts inside the MXFP4 container.
//
// This is a measuring tool, not a storage format: it answers "how much would the model lose if these experts
// were stored with fewer bits" without writing a converter or new kernels. After an expert is read, the 4-bit
// codes of every block of 32 weights are replaced by the nearest value of a small codebook, picked per block
// from a fixed set to minimise the squared error. Every codebook value is itself an FP4 value, so the result
// is ordinary MXFP4 data and the existing kernels run it unchanged. The block scales are not touched.
// A weight that is exactly zero in the 4-bit data has lost its sign; when its block's codebook has no zero it
// gets a pseudo-random sign (from its position), as rounding the original weight would have given, so that
// the emulation adds noise and not a one-sided bias.
//
//   3 bits: sign + one of 4 magnitudes, 8 codebooks  (a real format: 3 b/weight + 3 b/block ~ 3.34 bits)
//   2 bits: sign + one of 2 magnitudes, 8 codebooks  (a real format: 2 b/weight + 3 b/block ~ 2.34 bits)
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::ergo {

namespace emu_detail {

inline constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

struct EmuTables {
    float    err[8][8];        // [codebook][magnitude index] squared error of the nearest codebook value
    uint8_t  bytemap[8][4][256];  // [codebook][signs for a zero in the low / high nibble][packed byte] -> new byte
    uint64_t count[256];       // packed byte -> its two magnitude indices as 8-bit counters (one byte per index)
};

// The codebooks (magnitudes in units of the block scale). The 2-bit ones are also the real Q2 format's.
inline constexpr float kBooks3[8][4] = {
    {0.0f, 1.0f, 2.0f, 3.0f}, {0.0f, 2.0f, 4.0f, 6.0f}, {0.0f, 0.5f, 1.0f, 2.0f}, {0.0f, 1.0f, 2.0f, 4.0f},
    {0.0f, 1.5f, 3.0f, 6.0f}, {0.5f, 1.5f, 3.0f, 6.0f}, {0.5f, 1.0f, 2.0f, 4.0f}, {0.5f, 1.0f, 1.5f, 3.0f}};
inline constexpr float kBooks2[8][4] = {
    {0.5f, 2.0f}, {1.0f, 4.0f}, {0.5f, 3.0f}, {1.0f, 3.0f}, {0.5f, 4.0f}, {1.5f, 4.0f}, {1.5f, 3.0f}, {0.5f, 1.5f}};

inline EmuTables make_tables(const float (*books)[4], int n_mag) {
    EmuTables t{};
    for (int j = 0; j < 8; ++j) {
        uint8_t map8[8];
        for (int m = 0; m < 8; ++m) {
            int best = 0;
            float be = 1e30f;
            for (int c = 0; c < n_mag; ++c) {
                const float d = kMag[m] - books[j][c];
                if (d * d < be) { be = d * d; best = c; }
            }
            t.err[j][m] = be;
            int code = 0;
            for (int q = 0; q < 8; ++q) if (kMag[q] == books[j][best]) code = q;
            map8[m] = static_cast<uint8_t>(code);
        }
        for (int v = 0; v < 4; ++v) {
            for (int b = 0; b < 256; ++b) {
                const int lo = b & 15, hi = b >> 4;
                const int slo = ((lo & 7) == 0 && map8[0] != 0) ? ((v & 1) << 3) : (lo & 8);
                const int shi = ((hi & 7) == 0 && map8[0] != 0) ? ((v & 2) << 2) : (hi & 8);
                t.bytemap[j][v][b] = static_cast<uint8_t>((slo | map8[lo & 7]) | ((shi | map8[hi & 7]) << 4));
            }
        }
    }
    for (int b = 0; b < 256; ++b) {
        t.count[b] = (1ULL << (8 * (b & 7))) + (1ULL << (8 * ((b >> 4) & 7)));
    }
    return t;
}

inline const EmuTables& tables(int bits) {
    static const EmuTables t3 = make_tables(kBooks3, 4);
    static const EmuTables t2 = make_tables(kBooks2, 2);
    return bits == 3 ? t3 : t2;
}

// Rewrite one block (16 bytes = 32 weights); returns the codebook that was picked.
inline int requant_block(uint8_t* p, const EmuTables& t, uint64_t block_index) {
    uint64_t h = 0;
    for (int i = 0; i < 16; ++i) h += t.count[p[i]];
    float cnt[8];
    for (int m = 0; m < 8; ++m) cnt[m] = static_cast<float>((h >> (8 * m)) & 0xFFu);
    int best = 0;
    float be = 1e30f;
    for (int j = 0; j < 8; ++j) {
        float e = 0.0f;
        for (int m = 0; m < 8; ++m) e += cnt[m] * t.err[j][m];
        if (e < be) { be = e; best = j; }
    }
    const uint32_t mask = static_cast<uint32_t>((block_index * 0x9E3779B97F4A7C15ULL) >> 32);
    for (int i = 0; i < 16; ++i) p[i] = t.bytemap[best][(mask >> (2 * i)) & 3u][p[i]];
    return best;
}

}  // namespace emu_detail

// Replace the 4-bit codes of `n_bytes` of packed MXFP4 data (blocks of 16 bytes = 32 weights) by their
// `bits`-bit emulation (bits = 2 or 3). Other values of `bits` leave the data unchanged. `block0` is the index
// of the first block inside its tensor, so that a tensor may be processed in several calls.
inline void ergo_emu_requant(uint8_t* packed, size_t n_bytes, int bits, uint64_t block0 = 0) {
    if (bits != 2 && bits != 3) return;
    const emu_detail::EmuTables& t = emu_detail::tables(bits);
    for (size_t off = 0; off + 16 <= n_bytes; off += 16) {
        emu_detail::requant_block(packed + off, t, block0 + static_cast<uint64_t>(off >> 4));
    }
}

}  // namespace strata::ergo
