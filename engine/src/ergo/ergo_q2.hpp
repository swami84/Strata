// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_q2.hpp - "Q2" routed experts: 2 bits per weight plus one byte per block of 32 weights.
//
// A block of 32 weights (the MXFP4 block) is stored as
//   32 sign bits       (uint32, bit i = column i of the block, 1 = negative)
//   32 magnitude bits  (uint32, bit i = column i, 0 = the block's small magnitude, 1 = its large one)
//   1 meta byte        (index into the layer's table of 256 {small, large} float pairs)
// which is 2.25 bits per weight (MXFP4 is 4.25). A weight is never zero. The table belongs to the layer and
// is stored in the file, so the kernels do not know how the pairs were chosen. The converter fills it with
// {scale * a, scale * b} for the block scales of the layer and the eight 2-bit codebooks of ergo_emu_quant.hpp:
// meta = (scale exponent - base exponent) + 32 * codebook.
//
// One expert is a record of five 4096-aligned parts (the same five as an MXFP4 expert slot):
//   0 up bits    [I, H/32] blocks of 8 bytes {sign, magnitude}
//   1 up meta    [I, H/32] bytes
//   2 down bits  [H, I/32] blocks of 8 bytes
//   3 down meta  [H, I/32] bytes
//   4 output norm scale [H] float
// A layer's experts are one file, "experts_L<layer>.eq2": a 4096-byte header, the table in the next 4096
// bytes, then the records of experts 0..E-1.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "ergo_emu_quant.hpp"
#include "ergo_mxfp4.hpp"

namespace strata::ergo {

inline constexpr char kQ2Magic[8] = {'E', 'R', 'G', 'O', 'E', 'Q', '2', '\0'};
inline constexpr uint64_t kQ2DataStart = 8192;

struct ErgoQ2Header {
    char     magic[8];
    uint32_t version;       // 1
    uint32_t layer;
    uint32_t num_experts;   // E
    uint32_t hidden;        // H
    uint32_t intermediate;  // I
    uint32_t base_exp;      // informational: the UE8M0 exponent of meta & 31 == 0
    uint64_t record_bytes;
    uint64_t part_off[5];   // inside a record
    uint64_t part_bytes[5];
};

inline uint64_t q2_part_bytes(int part, uint64_t H, uint64_t I) noexcept {
    switch (part) {
        case 0: return I * (H / 32) * 8;
        case 1: return I * (H / 32);
        case 2: return H * (I / 32) * 8;
        case 3: return H * (I / 32);
        default: return H * sizeof(float);
    }
}

inline std::string q2_layer_file(const std::string& dir, int il) {
    char name[64];
    std::snprintf(name, sizeof(name), "/experts_L%02d.eq2", il);
    return dir + name;
}

// The converter's table: entry m = {scale * a, scale * b} of codebook m >> 5 at exponent base_exp + (m & 31).
inline void q2_fill_table(int base_exp, float* table /* [256 * 2] */) noexcept {
    for (int m = 0; m < 256; ++m) {
        const int e = base_exp + (m & 31);
        const float sc = e > 255 ? 0.0f : ue8m0_to_float(static_cast<uint8_t>(e));
        table[2 * m]     = sc * emu_detail::kBooks2[m >> 5][0];
        table[2 * m + 1] = sc * emu_detail::kBooks2[m >> 5][1];
    }
}

// Pack one MXFP4 block (16 bytes) that already holds only the two magnitudes of codebook `book`.
// Returns false when a weight is not one of them.
inline bool q2_pack_block(const uint8_t* p, int book, uint32_t& sign, uint32_t& mag) noexcept {
    const float a = emu_detail::kBooks2[book][0];
    const float b = emu_detail::kBooks2[book][1];
    uint32_t s = 0, g = 0;
    bool ok = true;
    for (int c = 0; c < 32; ++c) {
        const uint32_t nib = (static_cast<uint32_t>(p[c >> 1]) >> (4 * (c & 1))) & 15u;
        const float v = emu_detail::kMag[nib & 7u];
        s |= (nib >> 3) << c;
        if (v == b) g |= 1u << c;
        else if (v != a) ok = false;
    }
    sign = s;
    mag = g;
    return ok;
}

// Weight of column c of a block.
inline float q2_weight(uint32_t sign, uint32_t mag, const float* pair, int c) noexcept {
    const float m = pair[(mag >> c) & 1u];
    return ((sign >> c) & 1u) ? -m : m;
}

// Dot product of one Q2 row with x[cols] (cols a multiple of 32): the reference for the kernels.
inline float q2_dot_row_f32(const uint8_t* bits, const uint8_t* meta, const float* table, const float* x, int cols) noexcept {
    const int n_blocks = cols / 32;
    float sum = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        uint32_t w[2];
        std::memcpy(w, bits + static_cast<size_t>(b) * 8, 8);
        const float* pair = table + 2 * static_cast<size_t>(meta[b]);
        const float* xb = x + static_cast<size_t>(b) * 32;
        float sa = 0.0f, sb = 0.0f;
        for (int c = 0; c < 32; ++c) {
            const float xs = ((w[0] >> c) & 1u) ? -xb[c] : xb[c];
            if ((w[1] >> c) & 1u) sb += xs; else sa += xs;
        }
        sum += pair[0] * sa + pair[1] * sb;
    }
    return sum;
}

}  // namespace strata::ergo
