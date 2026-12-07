// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/ergo_q2_convert.cpp - strata-ergo-q2: rewrite the routed MXFP4 experts of an Ergo checkpoint
// as 2-bit Q2 expert files (ergo_q2.hpp), one file per MoE layer, for strata-ergo --q2-experts.
//
// The weights are rounded exactly as strata-ergo --emu-experts <layers>:2 rounds them (ergo_emu_quant.hpp):
// every block of 32 weights keeps its scale and takes the one of eight {small, large} magnitude pairs with
// the least squared error. The trunk, the shared experts and everything else stay in the model directory.
//
//   strata-ergo-q2 --model <dir> [--mirror <dir>]... --out <dir> [--out <dir>]... [--layers A-B] [--threads N]
//
// Every --out directory gets the same files (copies on several drives are read in parallel by the engine).
// A layer whose files are complete is skipped, so an interrupted run can be started again.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ergo_q2.hpp"
#include "ergo_weight_store.hpp"

using namespace strata::ergo;

namespace {

struct PackLut {
    uint8_t sign2[256];    // packed byte -> sign bits of its two weights
    uint8_t mag2[8][256];  // [codebook][packed byte] -> magnitude bits of its two weights, 0x80 = not in the codebook
    PackLut() {
        for (int b = 0; b < 256; ++b) {
            sign2[b] = static_cast<uint8_t>(((b >> 3) & 1) | (((b >> 7) & 1) << 1));
            for (int j = 0; j < 8; ++j) {
                uint8_t v = 0;
                for (int h = 0; h < 2; ++h) {
                    const float m = emu_detail::kMag[(b >> (4 * h)) & 7];
                    if (m == emu_detail::kBooks2[j][1]) v |= static_cast<uint8_t>(1u << h);
                    else if (m != emu_detail::kBooks2[j][0]) v |= 0x80u;
                }
                mag2[j][b] = v;
            }
        }
    }
};
const PackLut kPack;

bool pwrite_all(int fd, const uint8_t* p, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// Round one MXFP4 matrix part (`n_bytes` of packed codes with one scale per 16 bytes) to Q2.
// Returns the number of weights that did not fit (must be 0).
uint64_t convert_part(uint8_t* packed, const uint8_t* scales, size_t n_bytes, int base_exp, uint8_t* bits_out, uint8_t* meta_out) {
    const emu_detail::EmuTables& t = emu_detail::tables(2);
    const size_t n_blocks = n_bytes / 16;
    uint64_t bad = 0;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = packed + b * 16;
        const int book = emu_detail::requant_block(p, t, static_cast<uint64_t>(b));
        uint32_t w[2] = {0, 0};
        uint32_t flag = 0;
        for (int i = 0; i < 16; ++i) {
            const uint32_t m = kPack.mag2[book][p[i]];
            w[0] |= static_cast<uint32_t>(kPack.sign2[p[i]]) << (2 * i);
            w[1] |= (m & 3u) << (2 * i);
            flag |= m;
        }
        if (flag & 0x80u) ++bad;
        std::memcpy(bits_out + b * 8, w, 8);
        meta_out[b] = static_cast<uint8_t>((static_cast<int>(scales[b]) - base_exp) | (book << 5));
    }
    return bad;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::string model;
    std::vector<std::string> mirrors, outs;
    int la = -1, lb = -1;
    int threads = static_cast<int>(std::max(2u, std::thread::hardware_concurrency())) - 2;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
            return argv[++i];
        };
        if (a == "--model") model = need();
        else if (a == "--mirror") mirrors.push_back(need());
        else if (a == "--out") outs.push_back(need());
        else if (a == "--threads") threads = std::max(1, std::atoi(need()));
        else if (a == "--layers") {
            const std::string v = need();
            if (std::sscanf(v.c_str(), "%d-%d", &la, &lb) != 2) { la = lb = std::atoi(v.c_str()); }
        } else {
            std::fprintf(stderr, "Usage: %s --model <dir> [--mirror <dir>]... --out <dir> [--out <dir>]... [--layers A-B] [--threads N]\n", argv[0]);
            return 1;
        }
    }
    if (model.empty() || outs.empty()) {
        std::fprintf(stderr, "Usage: %s --model <dir> [--mirror <dir>]... --out <dir> [--out <dir>]... [--layers A-B] [--threads N]\n", argv[0]);
        return 1;
    }

    ErgoWeightStore store;
    std::string err;
    store.set_direct_io(true);
    for (const std::string& m : mirrors) store.add_mirror(m);
    if (!store.open(model, 16, err)) { std::fprintf(stderr, "Failed to open model: %s\n", err.c_str()); return 1; }
    const ErgoConfig& cfg = store.config();
    if (!cfg.is_mxfp4) { std::fprintf(stderr, "The model's routed experts are not MXFP4\n"); return 1; }
    const uint64_t slot_bytes = store.max_expert_slot_bytes(err);
    if (slot_bytes == 0) { std::fprintf(stderr, "Failed to read the expert layout: %s\n", err.c_str()); return 1; }
    const int L = cfg.num_hidden_layers, E = cfg.num_experts;
    const uint64_t H = static_cast<uint64_t>(cfg.hidden_size), I = static_cast<uint64_t>(cfg.moe_intermediate_size);
    if (la < 0) { la = cfg.num_dense_blocks; lb = L - 1; }
    la = std::max(la, cfg.num_dense_blocks);
    lb = std::min(lb, L - 1);

    ErgoQ2Header hdr{};
    std::memcpy(hdr.magic, kQ2Magic, 8);
    hdr.version = 1;
    hdr.num_experts = static_cast<uint32_t>(E);
    hdr.hidden = static_cast<uint32_t>(H);
    hdr.intermediate = static_cast<uint32_t>(I);
    uint64_t off = 0;
    for (int p = 0; p < 5; ++p) {
        hdr.part_off[p] = off;
        hdr.part_bytes[p] = q2_part_bytes(p, H, I);
        if (hdr.part_bytes[p] % 4096ULL) { std::fprintf(stderr, "Unsupported expert size\n"); return 1; }
        off += hdr.part_bytes[p];
    }
    hdr.record_bytes = off;
    const uint64_t file_bytes = kQ2DataStart + hdr.record_bytes * static_cast<uint64_t>(E);

    for (const std::string& o : outs) {
        std::error_code ec;
        std::filesystem::create_directories(o, ec);
    }

    struct Work {
        uint8_t* slot = nullptr;
        uint8_t* rec = nullptr;
    };
    std::vector<Work> work(static_cast<size_t>(threads));
    for (Work& w : work) {
        void* a = nullptr;
        void* b = nullptr;
        if (::posix_memalign(&a, 4096, slot_bytes) != 0 || ::posix_memalign(&b, 4096, hdr.record_bytes) != 0) {
            std::fprintf(stderr, "Out of memory\n");
            return 1;
        }
        w.slot = static_cast<uint8_t*>(a);
        w.rec = static_cast<uint8_t*>(b);
    }
    void* head_raw = nullptr;
    if (::posix_memalign(&head_raw, 4096, kQ2DataStart) != 0) return 1;
    uint8_t* head = static_cast<uint8_t*>(head_raw);

    std::printf("Q2 conversion: layers %d..%d, %d experts per layer, %.2f MiB per expert (MXFP4: %.2f MiB), %d threads, %zu output directories\n",
                la, lb, E, static_cast<double>(hdr.record_bytes) / 1048576.0, static_cast<double>(slot_bytes) / 1048576.0, threads, outs.size());
    const double t_all = now_s();
    int done_layers = 0;
    for (int il = la; il <= lb; ++il) {
        const double t0 = now_s();
        const ErgoExpertLayout* layp = store.expert_layout(il, err);
        if (!layp) { std::fprintf(stderr, "Layer %d: %s\n", il, err.c_str()); return 1; }
        const ErgoExpertLayout lay = *layp;

        // Complete already? (the header is written last)
        bool complete = true;
        for (const std::string& o : outs) {
            const std::string path = q2_layer_file(o, il);
            struct stat sb{};
            ErgoQ2Header h{};
            std::FILE* f = std::fopen(path.c_str(), "rb");
            const bool ok = f && ::stat(path.c_str(), &sb) == 0 && static_cast<uint64_t>(sb.st_size) == file_bytes &&
                            std::fread(&h, sizeof(h), 1, f) == 1 && std::memcmp(h.magic, kQ2Magic, 8) == 0 &&
                            h.layer == static_cast<uint32_t>(il) && h.record_bytes == hdr.record_bytes;
            if (f) std::fclose(f);
            complete = complete && ok;
        }
        if (complete) { std::printf("layer %2d: already converted\n", il); std::fflush(stdout); continue; }

        // Pass 1: the range of block scales of the layer (the meta byte holds exponent - base in 5 bits).
        std::atomic<int> next{0};
        std::atomic<int> emin{255}, emax{0};
        std::atomic<bool> failed{false};
        std::mutex err_mu;
        std::string werr;
        auto fail = [&](const std::string& m) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (werr.empty()) werr = m;
            failed.store(true);
        };
        {
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t) {
                th.emplace_back([&, t] {
                    Work& w = work[static_cast<size_t>(t)];
                    std::string e2;
                    int lo = 255, hi = 0;
                    for (;;) {
                        const int e = next.fetch_add(1);
                        if (e >= E || failed.load()) break;
                        if (!store.read_expert_part(il, e, 1, w.slot, e2) || !store.read_expert_part(il, e, 3, w.slot, e2)) { fail(e2); break; }
                        for (int which = 0; which < 2; ++which) {
                            const uint8_t* s = w.slot + (which == 0 ? lay.up_scale_off : lay.down_scale_off);
                            const size_t n = static_cast<size_t>(lay.bytes[which == 0 ? 1 : 3]);
                            uint8_t mn = 255, mx = 0;
                            for (size_t k = 0; k < n; ++k) { mn = std::min(mn, s[k]); mx = std::max(mx, s[k]); }
                            lo = std::min<int>(lo, mn);
                            hi = std::max<int>(hi, mx);
                        }
                    }
                    int cur = emin.load();
                    while (lo < cur && !emin.compare_exchange_weak(cur, lo)) {}
                    cur = emax.load();
                    while (hi > cur && !emax.compare_exchange_weak(cur, hi)) {}
                });
            }
            for (auto& x : th) x.join();
        }
        if (failed.load()) { std::fprintf(stderr, "Layer %d: %s\n", il, werr.c_str()); return 1; }
        const int base_exp = emin.load();
        if (emax.load() - base_exp > 31) {
            std::fprintf(stderr, "Layer %d: block scales span exponents %d..%d, more than the 32 a Q2 meta byte holds\n", il, base_exp, emax.load());
            return 1;
        }

        std::vector<int> fds;
        for (const std::string& o : outs) {
            const std::string path = q2_layer_file(o, il);
            const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0644);
            if (fd < 0) { std::fprintf(stderr, "Cannot write %s\n", path.c_str()); return 1; }
            if (::posix_fallocate(fd, 0, static_cast<off_t>(file_bytes)) != 0) { std::fprintf(stderr, "Cannot allocate %s\n", path.c_str()); return 1; }
            fds.push_back(fd);
        }

        // Pass 2: convert and write every expert.
        next.store(0);
        std::atomic<uint64_t> bad{0};
        {
            std::vector<std::thread> th;
            for (int t = 0; t < threads; ++t) {
                th.emplace_back([&, t] {
                    Work& w = work[static_cast<size_t>(t)];
                    std::string e2;
                    for (;;) {
                        const int e = next.fetch_add(1);
                        if (e >= E || failed.load()) break;
                        bool ok = true;
                        for (int part = 0; ok && part < 5; ++part) ok = store.read_expert_part(il, e, part, w.slot, e2);
                        if (!ok) { fail(e2); break; }
                        uint64_t b = convert_part(w.slot + lay.up_packed_off, w.slot + lay.up_scale_off, static_cast<size_t>(lay.bytes[0]),
                                                  base_exp, w.rec + hdr.part_off[0], w.rec + hdr.part_off[1]);
                        b += convert_part(w.slot + lay.down_packed_off, w.slot + lay.down_scale_off, static_cast<size_t>(lay.bytes[2]),
                                          base_exp, w.rec + hdr.part_off[2], w.rec + hdr.part_off[3]);
                        bad.fetch_add(b);
                        std::memcpy(w.rec + hdr.part_off[4], w.slot + lay.out_norm_off, static_cast<size_t>(hdr.part_bytes[4]));
                        const uint64_t at = kQ2DataStart + static_cast<uint64_t>(e) * hdr.record_bytes;
                        for (size_t d = 0; d < fds.size(); ++d) {
                            if (!pwrite_all(fds[d], w.rec, static_cast<size_t>(hdr.record_bytes), at)) { fail("write failed in " + outs[d]); break; }
                        }
                    }
                });
            }
            for (auto& x : th) x.join();
        }
        if (failed.load()) { std::fprintf(stderr, "Layer %d: %s\n", il, werr.c_str()); return 1; }
        if (bad.load() != 0) {
            std::fprintf(stderr, "Layer %d: %llu blocks hold a weight outside their codebook\n", il, static_cast<unsigned long long>(bad.load()));
            return 1;
        }

        // The header and the table go last: a file with a valid header is complete.
        std::memset(head, 0, static_cast<size_t>(kQ2DataStart));
        hdr.layer = static_cast<uint32_t>(il);
        hdr.base_exp = static_cast<uint32_t>(base_exp);
        std::memcpy(head, &hdr, sizeof(hdr));
        q2_fill_table(base_exp, reinterpret_cast<float*>(head + 4096));
        for (size_t d = 0; d < fds.size(); ++d) {
            if (!pwrite_all(fds[d], head, static_cast<size_t>(kQ2DataStart), 0) || ::fsync(fds[d]) != 0 || ::close(fds[d]) != 0) {
                std::fprintf(stderr, "Cannot finish %s\n", q2_layer_file(outs[d], il).c_str());
                return 1;
            }
        }
        ++done_layers;
        const double dt = now_s() - t0;
        const int left = lb - il;
        std::printf("layer %2d: scales 2^%d..2^%d, %.1f s (%.1f experts/s); about %.0f min left\n", il, base_exp - 127, emax.load() - 127,
                    dt, static_cast<double>(E) / dt, (now_s() - t_all) / static_cast<double>(done_layers) * left / 60.0);
        std::fflush(stdout);
    }
    std::printf("Done in %.1f min\n", (now_s() - t_all) / 60.0);
    return 0;
}
