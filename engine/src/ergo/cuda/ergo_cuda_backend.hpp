// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Strata Contributors
//
// engine/src/ergo/cuda/ergo_cuda_backend.hpp - 12 GB VRAM-bounded CUDA streaming engine interface for Amazon Ergo.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "../ergo_config.hpp"
#include "../ergo_weight_store.hpp"

namespace strata::ergo {

struct ErgoCudaTelemetry {
    std::string device_name;
    int         sm_major              = 0;
    int         sm_minor              = 0;
    uint64_t    device_total_bytes    = 0;
    uint64_t    vram_budget_bytes     = 0;
    uint64_t    vram_allocated_bytes  = 0;
    uint64_t    vram_measured_used    = 0;  // Actual cudaMemGetInfo delta + baseline
    uint64_t    vram_cache_hits       = 0;
    uint64_t    vram_cache_misses     = 0;
    int         vram_expert_slots     = 0;
    double      last_step_ms          = 0.0;

    int         n_devices             = 1;
    int         resident_layers       = 0;    // layers whose trunk stays in VRAM
    bool        lm_head_resident      = false;
    int         ram_expert_slots      = 0;
    bool        ram_pinned            = false;
    uint64_t    ram_cache_hits        = 0;    // expert found in the host RAM tier
    uint64_t    ram_cache_misses      = 0;    // expert read from disk
    uint64_t    expert_h2d_bytes      = 0;
    double      init_ms               = 0.0;
    double      last_io_wait_ms       = 0.0;  // time the last step waited for expert reads (GPU experts)
    double      last_cpu_wait_ms      = 0.0;  // time the last step waited for CPU experts (incl. their reads)
    double      last_trunk_ms         = 0.0;  // last step: attention, router and shared expert of the MoE layers
    double      last_expert_ms        = 0.0;  // last step: routed experts (all devices and the CPU)
    bool        cpu_experts           = false;
    uint64_t    profile_tokens        = 0;    // tokens covered by the expert profile that was loaded
    int         preload_vram          = 0;    // experts loaded into VRAM from the profile before the first token
    int         preload_ram           = 0;    // same, host RAM tier
    double      preload_ms            = 0.0;
    uint64_t    emu_experts           = 0;    // experts rewritten by the low-bit emulation
    std::string layout;                       // per-device summary, one line each
};

class ErgoCudaEngine {
public:
    ErgoCudaEngine();
    ~ErgoCudaEngine();

    ErgoCudaEngine(const ErgoCudaEngine&) = delete;
    ErgoCudaEngine& operator=(const ErgoCudaEngine&) = delete;

    bool init(ErgoWeightStore* store, const ErgoRuntimeOpts& opts, std::string& err);
    bool forward_token(int token_id, int pos, std::vector<float>& logits, std::string& err);
    void reset_kv();
    // Writes the expert use counts (earlier profile plus this run) to opts.expert_profile; no-op without one.
    bool save_expert_profile(std::string& err);

    const ErgoVramPlan& plan() const noexcept;
    ErgoCudaTelemetry telemetry() const noexcept;

    // Allocates the FULL 1.1T Amazon Ergo VRAM layout (H=8192, L=64, E=256, K=8, V=262144)
    // within `opts.vram_budget_mib`, executes real CUDA kernels for full-size dense + MoE +
    // SWA/Global attention + chunked 262K LM head, and verifies actual peak VRAM <= budget.
    static bool run_full_scale_vram_benchmark(const ErgoConfig& cfg,
                                              const ErgoRuntimeOpts& opts,
                                              ErgoCudaTelemetry& out_tel,
                                              std::string& report,
                                              std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::ergo
