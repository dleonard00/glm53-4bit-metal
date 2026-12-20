#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <atomic>
#include <thread>
#include <vector>
#include "metal_bridge.h"
#include "weights.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

namespace glm53 {

struct EngineConfig {
    uint32_t max_ctx = 20480;
    uint32_t max_slots = 64;
    uint32_t max_batch = 8448;
    uint32_t mtp_k = 3;       // Single-CB K=3 for greedy T=0 (hardware DRAM sweet spot); Early-Stop Bayes K_max=4 for T>0!
    uint32_t c4_mtp_k = 3;    // Move 37 R3: max per-stream MTP draft depth for multi-stream Bayes R* Pruner!
    int bayes_prune_mode = 2; // 0=off, 1=2-CB Bayes for all, 2=Adaptive Single-CB K in {2..4} for T=0 + Early-Stop Bayes for T>0 & multi-slot R* (default!)
    bool use_draft_head = false; // Full 154,880-vocab lm_head on MTP (eliminates OOV misses on IDs >=65536!)
    bool use_pld = true;      // Move 37 R6: Prompt-Only 8-Gram Escalating PLD (7->11, <=3072 guard -> zero haystack overhead!)
    uint32_t c1_max_k = 3;    // Adaptive c1 Single-CB max K (stays on lean B<=4 kernels!)
    bool r5_bk128 = true;     // Move 37 R5: Zero-spill 2x4 SG BQ=32 BK=128 9KB FlashMLA (3 TGs/core!)
    uint32_t r5_nonabs_max = 4352u; // Non-Absorbed FlashMLA optimal cap (4K optimal; 16K absorbed wins by +2.4%!)
    bool r6_idx_nax = false;  // Optional 16-row NAX indexer (R5 1-row L2-hot indexer tied at 1063 vs 1062 tok/s!)
    int r6_moe_split_th = 2;  // Move 37 R6: Count-Split MoE threshold for B=17..64 (c<=2 GEMV, c>2 BM=16 NAX16 -> -21..25%!)
    bool sync_bank = false;
    bool enable_prefix_cache = true;
    bool profile = false;
    bool nax_use_bm64 = false; // Move 37 R3: 8-SG zero-spill m128 for M>256!
    bool moe_pf_use_bn32 = true;
    bool moe_pf_stacked = true; // Move 37 R3: 8-SG Stacked Gate+Up BM=128 + 8-SG BM=128 Down!
    uint32_t nax_m16_min = 8;   // Move 37 R3: Use BM=16 BN=32 (+Split-K SK=4/8) NAX for M=8..16 (optimal crossover: B=5 stays on fast GEMV!)
    bool r4_dense = true;       // Move 37 R4: BM=128 BK=128 Ws[64*136] 0x4300 direct-coop dense Q4 GEMM
    bool r4_mla_proj = true;    // Move 37 R4: 8-SG BM=128 zero-smQ embed_q & unembed_out
    bool r4_moe = true;         // Move 37 R4: Direct-gather BM=128 BK=128 MoE Up+SwiGLU & Down (zero gather_x!)
    bool r4_idx = true;         // Move 37 R4: 8-bit 256-bin byte-radix top-k
    int r4_sdpa_mode = 1;       // 0=R3 half*bf, 1=bf*bf (winner: -19%, 8/8 parity!), 2=fp16*fp16
    bool r4_non_abs = true;     // Move 37 R4: Non-Absorbed Masked FlashMLA (D=256+256) for L_kv <= 4096
    uint32_t r7_dec_b_cap = 256u;   // Move 37 R8: B_tot cap for multi-slot Bayes verify (up to 256 for c64!)
    bool r8_dense_bm64 = true;      // Move 37 R8: 8.5 KiB 3-TG BM=64 BN=32 BK=128 Split-K Q4 NAX (M=17..256)
    bool r8_sdpa_nax33 = true;      // Move 37 R8: 8-SG Lockstep NAX FlashMLA + head-major unembed for B > 32
    bool r8_moe_3way = true;        // Move 37 R8: 3-Way Concurrent Wave MoE for B > 64 (GEMV + BM16 DB + BM64 3-TG)
    int  r8_c1_chain_mode = 1;      // Move 37 R8: c1 greedy 3-bank GPU chaining (0=4-CB, 1=2-CB Bank2-Chain+Bayes, 2=1-CB Full Bank2->0->1)
    bool r8_batch_chain = true;     // Move 37 R8: Single-CB Batched Multi-Stream Greedy Draft (c2..c64, 1 submit vs 3!)
    uint32_t r8_moe_split_hi = 16u; // Move 37 R8: c > split_hi routed to BM64 3-TG wave
    bool r8_exact_cache = true;     // Move 37 R8: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (<3ms warm TTFT!)
    bool defer_prefix_save = false; // Emit-before-save for HTTP SSE server
};

struct StreamState {
    bool active = false;
    uint32_t pos = 0;         // next position to write in main KV cache
    uint32_t mtp_pos = 0;     // next position to write in MTP KV cache
    int32_t last_tok = -1;
    bool has_last_h = false;
    uint32_t mtp_pend_n = 0;  // pending target (h_norm, tok, pos) pairs for fused Sync+Draft0!
    int32_t mtp_pend_toks[16] = {};
    uint32_t mtp_pend_pos[16] = {};
    // Unbiased Martingale / Wald's-identity draft confidence calibration (zero stopping-time bias!)
    float acc_num = 1.8f;
    float conf_den = 2.0f;
    float cal = 0.90f;
    float acc_ema = 0.85f; // Per-stream online geometric acceptance rate for zero-waste Single-CB Adaptive-K!
    uint32_t pending_prefix_save_len = 0; // Emit-before-save: prompt_len queued for deferred prefix snapshot!
    uint32_t pending_mtp_cur = 0;
    uint32_t pending_mtp_chunk = 0;
    uint32_t saved_prefix_len = 0;
    std::vector<uint8_t> saved_prefix_h;
    uint32_t exact_prompt_len = 0;
    int32_t exact_first_tok = -1;
    bool exact_mtp_primed = false;
    std::vector<uint8_t> exact_last_h;
    std::vector<int32_t> tokens;
    PromptLookupDrafter pld;
    SampleParams sp;
    SplitMix64 rng;
};

struct StepStats {
    uint64_t total_steps = 0;
    uint64_t total_tokens = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_saved_toks = 0;
};

class Glm53Engine {
public:
    MMContext* ctx = nullptr;
    MMArgTable* at = nullptr;
    MMArgTable* at2 = nullptr;
    MMArgTable* at3 = nullptr;
    uint64_t prefix_save_ticket = 0;
    Weights weights;
    EngineConfig ecfg;
    PrefixCache prefix_cache;
    std::vector<StreamState> streams;
    StepStats stats;

    // Pipelines
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_embed = nullptr;
    MMPipeline* p_rms = nullptr;
    MMPipeline* p_add_rms = nullptr;
    MMPipeline* p_vec_add = nullptr;
    MMPipeline* p_swiglu_fused = nullptr;
    MMPipeline* p_mtp_prep = nullptr;
    MMPipeline* p_mtp_chain_prep = nullptr;
    MMPipeline* p_mtp_verify_prep = nullptr;

    MMPipeline* p_gemv4_b1 = nullptr;
    MMPipeline* p_gemv4_mb = nullptr;
    MMPipeline* p_gemv4_mb2 = nullptr;
    MMPipeline* p_gemv4_mb2_hi = nullptr;
    MMPipeline* p_gemm4_m16_bn32 = nullptr;
    MMPipeline* p_gemm4_m16_bn32_sk = nullptr;
    MMPipeline* p_sk_reduce = nullptr;
    MMPipeline* p_gemm4_m32 = nullptr;
    MMPipeline* p_gemm4_m64 = nullptr;
    MMPipeline* p_gemm4_m128 = nullptr;

    MMPipeline* p_mla_prep = nullptr;
    MMPipeline* p_mla_absorb = nullptr;
    MMPipeline* p_mla_absorb_dec = nullptr;
    MMPipeline* p_mla_absorb_dec_hi = nullptr;
    MMPipeline* p_mla_absorb_nax = nullptr;
    MMPipeline* p_mla_unembed = nullptr;
    MMPipeline* p_mla_unembed_dec = nullptr;
    MMPipeline* p_mla_unembed_dec_hi = nullptr;
    MMPipeline* p_mla_unembed_nax = nullptr;
    MMPipeline* p_mla_idx_qrope = nullptr;
    MMPipeline* p_mla_idx_score = nullptr;
    MMPipeline* p_mla_idx_topk = nullptr;
    MMPipeline* p_mla_sdpa_split = nullptr;
    MMPipeline* p_mla_sdpa_comb = nullptr;
    MMPipeline* p_mla_sdpa_direct = nullptr;
    MMPipeline* p_mla_sdpa_nax = nullptr;

    MMPipeline* p_router_mb = nullptr;
    MMPipeline* p_router_nax = nullptr;
    MMPipeline* p_route_sel = nullptr;
    MMPipeline* p_route_sel_warp = nullptr;
    MMPipeline* p_moe_dedup = nullptr;
    MMPipeline* p_moe_up_b1 = nullptr;
    MMPipeline* p_moe_dn_b1 = nullptr;
    MMPipeline* p_moe_up_dedup = nullptr;
    MMPipeline* p_moe_up_dedup_hi = nullptr;
    MMPipeline* p_moe_dn_dedup = nullptr;
    MMPipeline* p_moe_dn_dedup_hi = nullptr;
    MMPipeline* p_moe_comb_norm = nullptr;

    MMPipeline* p_moe_pf_sort = nullptr;
    MMPipeline* p_moe_pf_gather = nullptr;
    MMPipeline* p_moe_pf_up = nullptr;
    MMPipeline* p_moe_pf_up_bn32 = nullptr;
    MMPipeline* p_moe_pf_up_stacked = nullptr;
    MMPipeline* p_moe_pf_dn = nullptr;
    MMPipeline* p_moe_pf_dn_m128 = nullptr;
    MMPipeline* p_moe_pf_comb = nullptr;

    MMPipeline* p_argmax1 = nullptr;
    MMPipeline* p_argmax2 = nullptr;
    MMPipeline* p_argmax_prob1 = nullptr;
    MMPipeline* p_argmax_prob2 = nullptr;
    MMPipeline* p_mtp_chain_prep_prob = nullptr;
    MMPipeline* p_gather_rows = nullptr;
    MMPipeline* p_extract_cand = nullptr;
    MMPipeline* p_gemm4_seg128 = nullptr;
    MMPipeline* p_mla_absorb_seg128 = nullptr;
    MMPipeline* p_mla_unembed_seg128 = nullptr;
    MMPipeline* p_mla_idx_score_4r = nullptr;
    MMPipeline* p_mla_idx_topk_r8 = nullptr;
    MMPipeline* p_moe_pf_up_seg128 = nullptr;
    MMPipeline* p_moe_pf_dn_seg128 = nullptr;
    MMPipeline* p_mla_sdpa_bf = nullptr;
    MMPipeline* p_mla_sdpa_fp16 = nullptr;
    MMPipeline* p_mla_q_rope_ip = nullptr;
    MMPipeline* p_mla_kv_proj_k = nullptr;
    MMPipeline* p_mla_kv_proj_v = nullptr;
    MMPipeline* p_mla_build_mask = nullptr;
    MMPipeline* p_mla_sdpa_256 = nullptr;
    MMPipeline* p_mla_q_rope_head = nullptr;
    MMPipeline* p_mla_sdpa_bk128 = nullptr;
    MMPipeline* p_mla_idx_score_r6 = nullptr;
    MMPipeline* p_moe_dedup_split_r6 = nullptr;
    MMPipeline* p_moe_up_dedup_r6 = nullptr;
    MMPipeline* p_moe_dn_dedup_r6 = nullptr;
    MMPipeline* p_moe_up_nax16_db_r6 = nullptr;
    MMPipeline* p_moe_dn_nax16_db_r6 = nullptr;
    MMPipeline* p_gemm4_bm64_sk_r8 = nullptr;
    MMPipeline* p_moe_dedup_split3_r8 = nullptr;
    MMPipeline* p_mtp_batch_chain_r8 = nullptr;
    MMPipeline* p_moe_up_nax64_3tg_r8 = nullptr;
    MMPipeline* p_moe_dn_nax64_3tg_r8 = nullptr;

    // Move 37 R8: Concave Per-B Verify Timing Table (ms, B=1..256, calibrated to R8 L6!) + Online Per-Bucket EMA!
    float t_ver_ms[257] = {
        31.2f, // 0
        31.2f, 36.2f, 48.5f, 56.5f, 69.5f, 78.5f, 87.0f, 95.5f,
        98.2f, 100.8f, 103.2f, 105.5f, 112.2f, 119.0f, 125.8f, 129.0f,
        131.5f, 134.0f, 136.4f, 138.8f, 141.1f, 143.4f, 145.6f, 147.8f,
        149.9f, 152.0f, 154.0f, 156.0f, 158.0f, 159.9f, 161.8f, 163.6f,
        165.4f, 167.2f, 168.9f, 170.6f, 172.3f, 174.0f, 175.6f, 177.2f,
        178.8f, 180.4f, 181.9f, 183.4f, 184.9f, 186.4f, 187.8f, 189.2f,
        190.6f, 192.0f, 193.3f, 194.6f, 195.9f, 197.2f, 198.5f, 199.7f,
        201.0f, 202.2f, 203.4f, 204.6f, 205.8f, 207.0f, 208.1f, 209.2f,
        210.4f, 211.6f, 212.8f, 214.0f, 215.2f, 216.4f, 217.6f, 218.8f,
        220.0f, 221.2f, 222.4f, 223.6f, 224.8f, 226.0f, 227.2f, 228.4f,
        229.6f, 230.8f, 232.0f, 233.2f, 234.4f, 235.6f, 236.8f, 238.0f,
        239.2f, 240.4f, 241.6f, 242.8f, 244.0f, 245.2f, 246.4f, 247.5f,
        248.6f, 249.7f, 250.8f, 251.9f, 253.0f, 254.1f, 255.2f, 256.3f,
        257.4f, 258.5f, 259.6f, 260.7f, 261.8f, 262.9f, 264.0f, 265.1f,
        266.2f, 267.3f, 268.4f, 269.5f, 270.6f, 271.7f, 272.8f, 273.9f,
        275.0f, 276.1f, 277.2f, 278.3f, 279.4f, 280.5f, 281.6f, 282.7f,
        283.6f, 284.5f, 285.4f, 286.3f, 287.2f, 288.1f, 289.0f, 289.9f,
        290.8f, 291.7f, 292.6f, 293.5f, 294.4f, 295.3f, 296.2f, 297.1f,
        298.0f, 298.9f, 299.8f, 300.7f, 301.6f, 302.5f, 303.4f, 304.3f,
        305.2f, 306.1f, 307.0f, 307.9f, 308.8f, 309.7f, 310.6f, 311.5f,
        312.4f, 313.3f, 314.2f, 315.1f, 316.0f, 316.9f, 317.8f, 318.7f,
        319.6f, 320.5f, 321.4f, 322.3f, 323.2f, 324.1f, 325.0f, 325.9f,
        326.8f, 327.7f, 328.6f, 329.5f, 330.4f, 331.3f, 332.2f, 333.1f,
        334.0f, 334.9f, 335.8f, 336.7f, 337.6f, 338.5f, 339.4f, 340.3f,
        341.2f, 342.1f, 343.0f, 343.9f, 344.8f, 345.7f, 346.6f, 347.5f,
        348.4f, 349.3f, 350.2f, 351.1f, 352.0f, 352.9f, 353.8f, 354.7f,
        355.6f, 356.5f, 357.4f, 358.3f, 359.2f, 360.1f, 361.0f, 361.9f,
        362.8f, 363.7f, 364.6f, 365.5f, 366.4f, 367.3f, 368.2f, 369.1f,
        370.0f, 370.9f, 371.8f, 372.7f, 373.6f, 374.5f, 375.4f, 376.3f,
        377.2f, 378.1f, 379.0f, 379.9f, 380.8f, 381.7f, 382.6f, 383.5f,
        384.4f, 385.3f, 386.2f, 387.1f, 388.0f, 388.9f, 389.8f, 390.7f,
        391.6f, 392.5f, 393.4f, 394.3f, 395.2f, 396.1f, 397.0f, 397.9f
    };
    float t_draft_step_ema = 1.25f;
    static constexpr uint32_t MAX_CAND = 2048u;
    static constexpr uint32_t MAX_SLOTS_CAP = 64u;
    static constexpr uint32_t KV_UNIT_CTX = 2048u;
    static constexpr uint32_t KV_POOL_UNITS = 64u; // 64 x 2K = 128K lazy elastic pool (c64@2K / c32@4K / c16@8K / c8@16K / c4@32K!)
    static constexpr uint32_t LAZY_INIT_CTX = 2048u;
    static constexpr uint32_t SYNC_CAP = 16u;

    float t_c1_ver[8] = {31.2f, 31.2f, 36.2f, 48.5f, 56.5f, 69.5f, 78.5f, 87.0f};
    inline float pred_c1_verify_ms(int B) const {
        int b = std::clamp(B, 1, 7);
        return t_c1_ver[b];
    }
    inline float pred_c4_verify_ms(uint32_t M_tot, uint32_t /*n_act*/) const {
        int b = std::clamp((int)M_tot, 1, (int)MAX_DEC_B);
        return t_ver_ms[b];
    }
    inline void update_c1_verify_ema(int B, double ver_ms) {
        if (ver_ms <= 5.0 || ver_ms >= 500.0) return;
        int b = std::clamp(B, 1, 7);
        t_c1_ver[b] = 0.85f * t_c1_ver[b] + 0.15f * (float)ver_ms;
    }
    inline void update_c4_verify_ema(uint32_t M_tot, uint32_t /*n_act*/, double ver_ms) {
        if (ver_ms <= 5.0 || ver_ms >= 600.0) return;
        int b = std::clamp((int)M_tot, 1, (int)MAX_DEC_B);
        t_ver_ms[b] = 0.85f * t_ver_ms[b] + 0.15f * (float)ver_ms;
    }

    // Move 37 R7: Single Lazy Elastic Contiguous KV Pool (32 x 4K = 128K tokens, 0 runtime MetalArena/residency stalls!)
    // Supports c32@4K (span=1), c16@8K (span=2), c8@16K (span=4), c4@32K (span=8) at flat <=395.5 GiB peak RSS!
    struct KvSlotAlloc {
        uint32_t unit_start = UINT32_MAX;
        uint32_t unit_span = 0;
        uint32_t cap_ctx = 0;
    };
    ergo::MetalArena* kv_pool_arena = nullptr;
    std::vector<ergo::Slice> kv_pool_kv;  // [n_kv], each KV_POOL_UNITS * unit_kv_bytes
    std::vector<ergo::Slice> kv_pool_idx; // [n_idx], each KV_POOL_UNITS * unit_idx_bytes
    size_t unit_kv_bytes = 0;
    size_t unit_idx_bytes = 0;
    uint8_t kv_unit_owner[KV_POOL_UNITS] = {};
    std::vector<KvSlotAlloc> kv_slots;
    ergo::Slice b_kv_ptrs;  // [n_kv, MAX_SLOTS_CAP] U64
    ergo::Slice b_idx_ptrs; // [n_idx, MAX_SLOTS_CAP] U64
    ergo::MetalArena* scratch_arena = nullptr;

    inline uint64_t kv_ptrs_addr(uint32_t layer_idx) const {
        return b_kv_ptrs.gpu_addr + (uint64_t)layer_idx * MAX_SLOTS_CAP * sizeof(uint64_t);
    }
    inline uint64_t idx_ptrs_addr(uint32_t idx_slot) const {
        return b_idx_ptrs.gpu_addr + (uint64_t)idx_slot * MAX_SLOTS_CAP * sizeof(uint64_t);
    }
    inline uint64_t kv_slot_addr(uint32_t layer_idx, uint32_t slot) const {
        return kv_pool_kv[layer_idx].gpu_addr + (uint64_t)kv_slots[slot].unit_start * unit_kv_bytes;
    }
    inline size_t kv_slot_offset(uint32_t layer_idx, uint32_t slot) const {
        return kv_pool_kv[layer_idx].offset + (size_t)kv_slots[slot].unit_start * unit_kv_bytes;
    }
    inline size_t idx_slot_offset(uint32_t idx_layer, uint32_t slot) const {
        return kv_pool_idx[idx_layer].offset + (size_t)kv_slots[slot].unit_start * unit_idx_bytes;
    }

    void update_slot_kv_ptrs(uint32_t slot) {
        uint64_t* kvp = (uint64_t*)b_kv_ptrs.cpu_ptr;
        uint64_t* idxp = (uint64_t*)b_idx_ptrs.cpu_ptr;
        const auto& ks = kv_slots[slot];
        if (ks.unit_start == UINT32_MAX || ks.unit_span == 0u) {
            for (size_t l = 0; l < kv_pool_kv.size(); ++l) kvp[l * MAX_SLOTS_CAP + slot] = 0ull;
            for (size_t l = 0; l < kv_pool_idx.size(); ++l) idxp[l * MAX_SLOTS_CAP + slot] = 0ull;
            return;
        }
        uint64_t ko = (uint64_t)ks.unit_start * unit_kv_bytes;
        uint64_t io = (uint64_t)ks.unit_start * unit_idx_bytes;
        for (size_t l = 0; l < kv_pool_kv.size(); ++l) kvp[l * MAX_SLOTS_CAP + slot] = kv_pool_kv[l].gpu_addr + ko;
        for (size_t l = 0; l < kv_pool_idx.size(); ++l) idxp[l * MAX_SLOTS_CAP + slot] = kv_pool_idx[l].gpu_addr + io;
    }

    void release_slot_units(uint32_t slot) {
        if (slot >= kv_slots.size()) return;
        auto& ks = kv_slots[slot];
        if (ks.unit_start != UINT32_MAX) {
            for (uint32_t u = ks.unit_start; u < ks.unit_start + ks.unit_span && u < KV_POOL_UNITS; ++u) {
                if (kv_unit_owner[u] == (uint8_t)slot) kv_unit_owner[u] = 0xFFu;
            }
        }
        ks.unit_start = UINT32_MAX;
        ks.unit_span = 0u;
        ks.cap_ctx = 0u;
        update_slot_kv_ptrs(slot);
        if (slot < streams.size()) {
            streams[slot].tokens.clear();
            streams[slot].saved_prefix_len = 0u;
            streams[slot].saved_prefix_h.clear();
            streams[slot].exact_prompt_len = 0u;
            streams[slot].exact_first_tok = -1;
            streams[slot].exact_mtp_primed = false;
            streams[slot].exact_last_h.clear();
            streams[slot].pos = 0u;
            streams[slot].mtp_pos = 0u;
        }
    }

    void mark_slot_idle(uint32_t slot) {
        if (slot < streams.size()) streams[slot].active = false;
    }

    // Zero-Copy Live-Slot prefix match check (read-only, used by HTTP slot picker & prefill!)
    uint32_t live_prefix_match_len(uint32_t slot, const int32_t* prompt_ids, uint32_t prompt_len, bool allow_full_exact = false) const {
        if (slot >= kv_slots.size() || slot >= streams.size() || prompt_len < 64u) return 0u;
        const auto& ks = kv_slots[slot];
        const auto& st = streams[slot];
        if (ks.unit_start == UINT32_MAX || ks.unit_span == 0u || st.pos < 64u || st.tokens.empty()) return 0u;
        bool can_exact = allow_full_exact && ecfg.r8_exact_cache && st.exact_prompt_len == prompt_len &&
                         st.exact_first_tok >= 0 && st.exact_mtp_primed && !st.exact_last_h.empty();
        uint32_t lim = std::min<uint32_t>({(uint32_t)st.tokens.size(), st.pos, ks.cap_ctx, can_exact ? prompt_len : (prompt_len - 1u)});
        uint32_t m = 0u;
        while (m < lim && st.tokens[m] == prompt_ids[m]) ++m;
        return (m >= 64u) ? m : 0u;
    }

    void ensure_slot_kv(uint32_t slot, uint32_t need_ctx, bool allow_shrink = false) {
        if (slot >= kv_slots.size()) return;
        auto& ks = kv_slots[slot];
        uint32_t max_u = std::min<uint32_t>(KV_POOL_UNITS, (ecfg.max_ctx + KV_UNIT_CTX - 1u) / KV_UNIT_CTX);
        uint32_t need_u = std::clamp<uint32_t>((need_ctx + KV_UNIT_CTX - 1u) / KV_UNIT_CTX, 1u, max_u);

        // Shrink trailing units in-place when starting a shorter fresh request (keeps c32 100% fragmentation-free!)
        if (allow_shrink && ks.unit_start != UINT32_MAX && ks.unit_span > need_u) {
            for (uint32_t u = ks.unit_start + need_u; u < ks.unit_start + ks.unit_span && u < KV_POOL_UNITS; ++u) {
                if (kv_unit_owner[u] == (uint8_t)slot) kv_unit_owner[u] = 0xFFu;
            }
            ks.unit_span = need_u;
            ks.cap_ctx = need_u * KV_UNIT_CTX;
            return;
        }
        if (ks.unit_start != UINT32_MAX && ks.unit_span >= need_u) return;

        // 1. Try in-place right extension (zero copy!)
        if (ks.unit_start != UINT32_MAX && ks.unit_start + need_u <= KV_POOL_UNITS) {
            bool can_ext = true;
            for (uint32_t u = ks.unit_start + ks.unit_span; u < ks.unit_start + need_u; ++u) {
                uint8_t ow = kv_unit_owner[u];
                if (ow != 0xFFu && (ow >= streams.size() || streams[ow].active)) { can_ext = false; break; }
            }
            if (can_ext) {
                for (uint32_t u = ks.unit_start + ks.unit_span; u < ks.unit_start + need_u; ++u) {
                    uint8_t ow = kv_unit_owner[u];
                    if (ow != 0xFFu) release_slot_units(ow);
                    kv_unit_owner[u] = (uint8_t)slot;
                }
                ks.unit_span = need_u;
                ks.cap_ctx = need_u * KV_UNIT_CTX;
                return;
            }
        }

        auto find_free_run = [&](uint32_t n) -> uint32_t {
            uint32_t run = 0u;
            for (uint32_t u = 0u; u < KV_POOL_UNITS; ++u) {
                if (kv_unit_owner[u] == 0xFFu) {
                    if (++run == n) return u + 1u - n;
                } else {
                    run = 0u;
                }
            }
            return UINT32_MAX;
        };

        // 2. Find a contiguous free run, evicting idle slots lazily if needed
        uint32_t new_start = find_free_run(need_u);
        while (new_start == UINT32_MAX) {
            int victim = -1;
            uint32_t best_span = 0u;
            for (uint32_t s = 0u; s < kv_slots.size(); ++s) {
                if (s == slot) continue;
                if (s < streams.size() && !streams[s].active && kv_slots[s].unit_span > best_span) {
                    best_span = kv_slots[s].unit_span;
                    victim = (int)s;
                }
            }
            if (victim < 0) break;
            release_slot_units((uint32_t)victim);
            new_start = find_free_run(need_u);
        }

        bool preserve_rows = (!allow_shrink && ks.unit_start != UINT32_MAX && slot < streams.size() && streams[slot].pos > 0u);
        if (new_start == UINT32_MAX && !preserve_rows && ks.unit_start != UINT32_MAX) {
            release_slot_units(slot);
            new_start = find_free_run(need_u);
        }
        if (new_start == UINT32_MAX) {
            fprintf(stderr, "[engine] WARN: elastic KV pool exhausted for slot=%u need_u=%u (clamping to existing)\n", slot, need_u);
            return;
        }

        // 3. If growing an active slot with live rows, preserve existing KV/idx via 1 single-CB GPU DMA blit!
        if (preserve_rows) {
            const auto& c = weights.cfg;
            uint32_t old_pos = std::min(streams[slot].pos, ks.cap_ctx);
            uint32_t old_mtp = std::min(streams[slot].mtp_pos, ks.cap_ctx);
            uint32_t n_kv = (uint32_t)kv_pool_kv.size();
            uint32_t n_idx = (uint32_t)kv_pool_idx.size();
            mm_cmd_set_bank(ctx, 0);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            for (uint32_t l = 0; l < n_kv; ++l) {
                uint32_t rows = (l == c.num_layers) ? old_mtp : old_pos;
                if (rows > 0u) {
                    mm_enc_copy_buf(ctx,
                        kv_pool_kv[l].buf, kv_pool_kv[l].offset + (size_t)ks.unit_start * unit_kv_bytes,
                        kv_pool_kv[l].buf, kv_pool_kv[l].offset + (size_t)new_start * unit_kv_bytes,
                        (size_t)rows * (c.kv_lora_rank + c.qk_rope_dim) * 2ull);
                }
            }
            for (uint32_t l = 0; l < n_idx; ++l) {
                uint32_t rows = (l == c.num_full_indexers) ? old_mtp : old_pos;
                if (rows > 0u) {
                    mm_enc_copy_buf(ctx,
                        kv_pool_idx[l].buf, kv_pool_idx[l].offset + (size_t)ks.unit_start * unit_idx_bytes,
                        kv_pool_idx[l].buf, kv_pool_idx[l].offset + (size_t)new_start * unit_idx_bytes,
                        (size_t)rows * c.idx_head_dim * 2ull);
                }
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        }

        if (ks.unit_start != UINT32_MAX) {
            for (uint32_t u = ks.unit_start; u < ks.unit_start + ks.unit_span && u < KV_POOL_UNITS; ++u) {
                if (kv_unit_owner[u] == (uint8_t)slot) kv_unit_owner[u] = 0xFFu;
            }
        }
        for (uint32_t u = new_start; u < new_start + need_u; ++u) kv_unit_owner[u] = (uint8_t)slot;
        ks.unit_start = new_start;
        ks.unit_span = need_u;
        ks.cap_ctx = need_u * KV_UNIT_CTX;
        update_slot_kv_ptrs(slot);
    }

    ergo::Slice b_inv_freq;     // [32] F32
    ergo::Slice b_tok_ids;      // [max_batch] I32
    ergo::Slice b_pos_ids;      // [max_batch] U32
    ergo::Slice b_slot_ids;     // [max_batch] U32

    ergo::Slice b_h_res;        // [max_batch, H] BF16
    ergo::Slice b_x_norm;       // [max_batch, H] BF16
    ergo::Slice b_h_norm;       // [max_batch, H] BF16 (post-final-norm)
    ergo::Slice b_slot_last_h;  // [max_slots, H] BF16
    ergo::Slice b_slot_sync_h;  // [max_slots, MAX_DEC_B, H] BF16
    ergo::Slice b_mtp_chain_h;  // [max_slots, H] BF16
    ergo::Slice b_mtp_eh;       // [max_batch, 2*H] BF16
    ergo::Slice b_draft_out;    // [MAX_SLOTS_CAP * 4] I32
    ergo::Slice b_base_pos;     // [MAX_SLOTS_CAP] U32
    ergo::Slice b_base_slot;    // [MAX_SLOTS_CAP] U32

    ergo::Slice b_x_proj;       // [max_batch, 2784] BF16
    ergo::Slice b_qr;           // [max_batch, 2048] BF16
    ergo::Slice b_q_full;       // [max_batch, 16384] BF16
    ergo::Slice b_q_lat;        // [max_batch, 64, 576] BF16
    ergo::Slice b_o_lat;        // [max_batch, 64, 512] BF16
    ergo::Slice b_o_full;       // [max_batch, 16384] BF16
    ergo::Slice b_attn_y;       // [max_batch, H] BF16

    ergo::Slice b_iq;           // [max_batch, 32, 128] BF16
    ergo::Slice b_idx_scores;   // [max_batch, max_ctx] F32
    ergo::Slice b_sel_idx;      // [max_batch, 2048] I32
    ergo::Slice b_sparse_mask;  // [4096, 128] U32 (2 MiB, persists across shared layers!)
    ergo::Slice b_k_full;       // [64, 4096, 256] BF16 (aliased in pool_a)
    ergo::Slice b_v_full;       // [64, 4096, 256] BF16 (aliased in pool_a)

    static constexpr uint32_t MAX_DEC_B = 256;
    static constexpr uint32_t MAX_SPLITS = 16;
    static constexpr uint32_t MAX_SDPA_SLICES = 256; // B * n_splits <= 256 (32 MiB exact, zero extra RAM!)
    ergo::Slice b_sdpa_po;      // [MAX_SDPA_SLICES, 64, 512] F32
    ergo::Slice b_sdpa_pm;      // [MAX_SDPA_SLICES, 64] F32
    ergo::Slice b_sdpa_pl;      // [MAX_SDPA_SLICES, 64] F32
    ergo::Slice b_sk_part;      // [8, 16, 6144] F32 (~3.2 MiB, padded to 8 MiB for Split-K NAX!)

    ergo::Slice b_mlp_gu;       // [max_batch, 24576] BF16 (Pool A, Dense FFN)
    ergo::Slice b_mlp_act;      // [max_batch, 12288] BF16 (Pool A, Dense FFN)
    ergo::Slice b_moe_sh_gu;    // [max_batch, 4096] BF16 (Pool B, MoE shared)
    ergo::Slice b_moe_sh_act;   // [max_batch, 2048] BF16 (Pool B, MoE shared)
    ergo::Slice b_mtp_h_in;     // [max_batch, H] BF16 (Pool B, MTP input hidden)
    ergo::Slice b_sh_out;       // [max_batch, H] BF16

    ergo::Slice b_router_logits;// [max_batch, 256] F32
    ergo::Slice b_moe_idx;      // [max_batch, 8] U32
    ergo::Slice b_moe_wts;      // [max_batch, 8] BF16
    ergo::Slice b_u_exp, b_u_cnt, b_u_rows, b_u_slots, b_u_scores, b_u_num, b_ind_up, b_ind_dn;
    ergo::Slice b_hi_exp, b_hi_m0, b_hi_mc, b_ind_hi_up, b_ind_hi_dn;
    ergo::Slice b_moe_act_dec;  // [MAX_DEC_B * 8, 2048] BF16
    ergo::Slice b_moe_yslot;    // [MAX_DEC_B, H, 8] F32

    ergo::Slice b_pf_sorted_tok, b_pf_inv_pos, b_pf_tile_exp, b_pf_tile_m0, b_pf_tile_mc;
    ergo::Slice b_pf_x_packed;  // [max_batch * 8, H] BF16
    ergo::Slice b_pf_act_packed;// [max_batch * 8, 2048] BF16
    ergo::Slice b_pf_y_packed;  // [max_batch * 8, H] BF16

    ergo::Slice b_logits;       // [MAX_DEC_B, V] F32
    ergo::Slice b_am_val;       // [MAX_DEC_B, 256] F32
    ergo::Slice b_am_idx;       // [MAX_DEC_B, 256] I32
    ergo::Slice b_am_sum;       // [MAX_DEC_B, 256] F32
    ergo::Slice b_am_out;       // [MAX_DEC_B] I32
    ergo::Slice b_am_prob;      // [MAX_DEC_B] F32
    ergo::Slice b_am_max;       // [MAX_DEC_B] F32
    ergo::Slice b_draft_prob;   // [16] F32
    ergo::Slice b_gather_idx;   // [16] U32
    ergo::Slice b_cand_cut;     // [MAX_DEC_B] F32
    ergo::Slice b_cand_val;     // [MAX_DEC_B, MAX_CAND] F32
    ergo::Slice b_cand_idx;     // [MAX_DEC_B, MAX_CAND] I32
    ergo::Slice b_cand_cnt;     // [MAX_DEC_B] U32

    std::vector<std::pair<float, int32_t>> sample_scratch;

    ~Glm53Engine() { shutdown(); }

    void shutdown() {
        if (!ctx) return;
        mm_residency_release(ctx);
        prefix_cache.release(ctx);
        delete scratch_arena; scratch_arena = nullptr;
        delete kv_pool_arena; kv_pool_arena = nullptr;
        kv_pool_kv.clear(); kv_pool_idx.clear();
        kv_slots.clear();
        delete weights.weight_arena; weights.weight_arena = nullptr;
        delete weights.shared_arena; weights.shared_arena = nullptr;
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed); dp(p_rms); dp(p_add_rms); dp(p_vec_add); dp(p_swiglu_fused);
        dp(p_mtp_prep); dp(p_mtp_chain_prep); dp(p_mtp_verify_prep);
        dp(p_gemv4_b1); dp(p_gemv4_mb); dp(p_gemv4_mb2); dp(p_gemv4_mb2_hi); dp(p_gemm4_m16_bn32); dp(p_gemm4_m16_bn32_sk); dp(p_sk_reduce); dp(p_gemm4_m32); dp(p_gemm4_m64); dp(p_gemm4_m128);
        dp(p_mla_prep); dp(p_mla_absorb); dp(p_mla_absorb_dec); dp(p_mla_absorb_dec_hi); dp(p_mla_absorb_nax);
        dp(p_mla_unembed); dp(p_mla_unembed_dec); dp(p_mla_unembed_dec_hi); dp(p_mla_unembed_nax); dp(p_mla_idx_qrope);
        dp(p_mla_idx_score); dp(p_mla_idx_topk); dp(p_mla_sdpa_split); dp(p_mla_sdpa_comb); dp(p_mla_sdpa_direct); dp(p_mla_sdpa_nax);
        dp(p_router_mb); dp(p_router_nax); dp(p_route_sel); dp(p_route_sel_warp); dp(p_moe_dedup);
        dp(p_moe_up_b1); dp(p_moe_dn_b1); dp(p_moe_up_dedup); dp(p_moe_up_dedup_hi); dp(p_moe_dn_dedup); dp(p_moe_dn_dedup_hi); dp(p_moe_comb_norm);
        dp(p_moe_pf_sort); dp(p_moe_pf_gather); dp(p_moe_pf_up); dp(p_moe_pf_up_bn32); dp(p_moe_pf_up_stacked); dp(p_moe_pf_dn); dp(p_moe_pf_dn_m128); dp(p_moe_pf_comb);
        dp(p_argmax1); dp(p_argmax2);
        dp(p_argmax_prob1); dp(p_argmax_prob2);
        dp(p_mtp_chain_prep_prob); dp(p_gather_rows); dp(p_extract_cand);
        dp(p_gemm4_seg128); dp(p_mla_absorb_seg128); dp(p_mla_unembed_seg128);
        dp(p_mla_idx_score_4r); dp(p_mla_idx_topk_r8); dp(p_moe_pf_up_seg128); dp(p_moe_pf_dn_seg128);
        dp(p_mla_sdpa_bf); dp(p_mla_sdpa_fp16);
        dp(p_mla_q_rope_ip); dp(p_mla_kv_proj_k); dp(p_mla_kv_proj_v); dp(p_mla_build_mask); dp(p_mla_sdpa_256);
        dp(p_mla_q_rope_head); dp(p_mla_sdpa_bk128);
        dp(p_mla_idx_score_r6); dp(p_moe_dedup_split_r6); dp(p_moe_up_dedup_r6); dp(p_moe_dn_dedup_r6);
        dp(p_moe_up_nax16_db_r6); dp(p_moe_dn_nax16_db_r6);
        dp(p_gemm4_bm64_sk_r8); dp(p_moe_dedup_split3_r8); dp(p_mtp_batch_chain_r8);
        dp(p_moe_up_nax64_3tg_r8); dp(p_moe_dn_nax64_3tg_r8);
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        if (at2) { mm_argtable_destroy(at2); at2 = nullptr; }
        if (at3) { mm_argtable_destroy(at3); at3 = nullptr; }
        mm_destroy(ctx); ctx = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& metallib_path, const EngineConfig& cfg_in = EngineConfig{}) {
        mm_set_qos_interactive();
        ecfg = cfg_in;
        if (const char* v = getenv("GLM53_MAX_CTX")) { int x = atoi(v); if (x >= 2048 && x <= 131072) ecfg.max_ctx = (uint32_t)x; }
        if (const char* v = getenv("GLM53_MAX_BATCH")) { int x = atoi(v); if (x >= 128 && x <= 8704) ecfg.max_batch = (uint32_t)x; }
        if (const char* v = getenv("GLM53_MTP_K")) { int x = atoi(v); if (x >= 0 && x <= 6) ecfg.mtp_k = (uint32_t)x; }
        if (const char* v = getenv("GLM53_C4_MTP_K")) { int x = atoi(v); if (x >= 0 && x <= 3) ecfg.c4_mtp_k = (uint32_t)x; }
        if (const char* v = getenv("GLM53_BAYES_PRUNE")) ecfg.bayes_prune_mode = atoi(v);
        if (const char* v = getenv("GLM53_DRAFT_FULL")) ecfg.use_draft_head = (atoi(v) == 0);
        if (const char* v = getenv("GLM53_SYNC_BANK")) ecfg.sync_bank = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_PLD")) ecfg.use_pld = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_C1_MAX_K")) { int x = atoi(v); if (x >= 2 && x <= 4) ecfg.c1_max_k = (uint32_t)x; }
        if (const char* v = getenv("GLM53_PROFILE")) ecfg.profile = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_NAX_BM64")) ecfg.nax_use_bm64 = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_MOE_BN32")) ecfg.moe_pf_use_bn32 = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_MOE_STACKED")) ecfg.moe_pf_stacked = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_NAX_M16_MIN")) { int x = atoi(v); if (x >= 2 && x <= 32) ecfg.nax_m16_min = (uint32_t)x; }
        if (const char* v = getenv("GLM53_R4_DENSE")) ecfg.r4_dense = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R4_MLA_PROJ")) ecfg.r4_mla_proj = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R4_MOE")) ecfg.r4_moe = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R4_IDX")) ecfg.r4_idx = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R4_SDPA")) ecfg.r4_sdpa_mode = atoi(v);
        if (const char* v = getenv("GLM53_R4_NONABS")) ecfg.r4_non_abs = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R5_BK128")) ecfg.r5_bk128 = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R5_NONABS_MAX")) ecfg.r5_nonabs_max = (uint32_t)atoi(v);
        if (const char* v = getenv("GLM53_R6_IDX")) ecfg.r6_idx_nax = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R6_MOE_SPLIT_TH")) ecfg.r6_moe_split_th = atoi(v);
        if (const char* v = getenv("GLM53_R7_DEC_B_CAP")) ecfg.r7_dec_b_cap = (uint32_t)atoi(v);
        if (const char* v = getenv("GLM53_R8_DENSE_BM64")) ecfg.r8_dense_bm64 = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R8_SDPA_NAX33")) ecfg.r8_sdpa_nax33 = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R8_MOE_3WAY")) ecfg.r8_moe_3way = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R8_C1_CHAIN")) ecfg.r8_c1_chain_mode = atoi(v);
        if (const char* v = getenv("GLM53_R8_BATCH_CHAIN")) ecfg.r8_batch_chain = (atoi(v) != 0);
        if (const char* v = getenv("GLM53_R8_MOE_SPLIT_HI")) ecfg.r8_moe_split_hi = (uint32_t)atoi(v);
        if (const char* v = getenv("GLM53_R8_EXACT_CACHE")) ecfg.r8_exact_cache = (atoi(v) != 0);
        ecfg.max_slots = std::clamp(ecfg.max_slots, 1u, MAX_SLOTS_CAP);

        auto t0 = std::chrono::steady_clock::now();
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) return false;

        MMDeviceInfo info{};
        mm_get_device_info(ctx, &info);
        fprintf(stderr, "[engine] Device: %s | RAM=%.1f GiB | maxWS=%.1f GiB | Metal4=%u\n",
                info.device_name, info.memory_size / 1073741824.0,
                info.max_recommended_working_set_size / 1073741824.0, info.supports_metal4);

        at = mm_argtable_create(ctx, 16);
        at2 = mm_argtable_create(ctx, 16);
        at3 = mm_argtable_create(ctx, 16);
        auto cp = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) { fprintf(stderr, "[engine] FATAL: pipeline '%s' failed\n", name); std::abort(); }
            return p;
        };
        // Move 37 R7: Create p_first_touch synchronously (<5ms), then compile ALL 76 Metal PSOs on 4 threads
        // IN PARALLEL with weights.load() -> 0.0 ms PSO join wait!
        p_first_touch = cp("first_touch_stripe");
        struct PsoSpec { MMPipeline** dst; const char* name; };
        PsoSpec pso_specs[] = {
            {&p_embed, "embed_gather_mlx4"}, {&p_rms, "rms_norm_bf16"}, {&p_add_rms, "add_rms_norm_bf16"},
            {&p_vec_add, "vec_add_bf16"}, {&p_swiglu_fused, "swiglu_fused_bf16"},
            {&p_mtp_prep, "mtp_norm_concat_mlx4"}, {&p_mtp_chain_prep, "mtp_chain_prep"}, {&p_mtp_verify_prep, "mtp_verify_prep"},
            {&p_gemv4_b1, "gemv_mlx4_b1_g64"}, {&p_gemv4_mb, "gemv_mlx4_mb"}, {&p_gemv4_mb2, "gemv_mlx4_mb_2r"}, {&p_gemv4_mb2_hi, "gemv_mlx4_mb_2r_hi"},
            {&p_gemm4_m16_bn32, "gemm_mlx4_nax_m16_bn32"}, {&p_gemm4_m16_bn32_sk, "gemm_mlx4_nax_m16_bn32_sk"}, {&p_sk_reduce, "sk_reduce_out"},
            {&p_gemm4_m32, "gemm_mlx4_nax_m32"}, {&p_gemm4_m64, "gemm_mlx4_nax_m64"}, {&p_gemm4_m128, "gemm_mlx4_nax_m128"},
            {&p_mla_prep, "mla_prep_kv_idx_write"},
            {&p_mla_absorb, "mla_absorb_q_rope_mlx4"}, {&p_mla_absorb_dec, "mla_absorb_q_rope_dec_mlx4"},
            {&p_mla_absorb_dec_hi, "mla_absorb_q_rope_dec_hi_mlx4"}, {&p_mla_absorb_nax, "mla_absorb_q_rope_nax_mlx4"},
            {&p_mla_unembed, "mla_unembed_out_mlx4"}, {&p_mla_unembed_dec, "mla_unembed_out_dec_mlx4"},
            {&p_mla_unembed_dec_hi, "mla_unembed_out_dec_hi_mlx4"}, {&p_mla_unembed_nax, "mla_unembed_out_nax_mlx4"},
            {&p_mla_idx_qrope, "mla_index_q_rope"}, {&p_mla_idx_score, "mla_index_score_nax"}, {&p_mla_idx_topk, "mla_index_topk"},
            {&p_mla_sdpa_split, "mla_latent_sdpa_split"}, {&p_mla_sdpa_comb, "mla_latent_sdpa_combine"},
            {&p_mla_sdpa_direct, "mla_latent_sdpa_direct"}, {&p_mla_sdpa_nax, "mla_sdpa_mpp_pf"},
            {&p_router_mb, "moe_router_bf16_mb"}, {&p_router_nax, "moe_router_bf16_nax"},
            {&p_route_sel, "moe_route_select_noaux"}, {&p_route_sel_warp, "moe_route_select_warp"},
            {&p_moe_dedup, "moe_dedup_experts"}, {&p_moe_up_b1, "moe_up_swiglu_b1_mlx4"}, {&p_moe_dn_b1, "moe_dn_b1_mlx4"},
            {&p_moe_up_dedup, "moe_up_swiglu_mlx4_dedup"}, {&p_moe_up_dedup_hi, "moe_up_swiglu_mlx4_dedup_hi"},
            {&p_moe_dn_dedup, "moe_dn_mlx4_dedup"}, {&p_moe_dn_dedup_hi, "moe_dn_mlx4_dedup_hi"},
            {&p_moe_comb_norm, "moe_combine_add_norm_bf16"},
            {&p_moe_pf_sort, "moe_pf_sort"}, {&p_moe_pf_gather, "moe_pf_gather_x"},
            {&p_moe_pf_up, "moe_pf_up_nax_mlx4"}, {&p_moe_pf_up_bn32, "moe_pf_up_nax_bn32_mlx4"}, {&p_moe_pf_up_stacked, "moe_pf_up_stacked_nax_mlx4"},
            {&p_moe_pf_dn, "moe_pf_dn_nax_mlx4"}, {&p_moe_pf_dn_m128, "moe_pf_dn_nax_m128_mlx4"}, {&p_moe_pf_comb, "moe_pf_combine_add_norm"},
            {&p_argmax1, "argmax_f32_stage1"}, {&p_argmax2, "argmax_f32_stage2"},
            {&p_argmax_prob1, "argmax_prob_f32_stage1"}, {&p_argmax_prob2, "argmax_prob_f32_stage2"},
            {&p_mtp_chain_prep_prob, "mtp_chain_prep_prob"}, {&p_gather_rows, "gather_rows_bf16"}, {&p_extract_cand, "extract_cand_f32"},
            {&p_gemm4_seg128, "gemm_mlx4_nax_seg128"}, {&p_mla_absorb_seg128, "mla_absorb_q_rope_seg128_mlx4"},
            {&p_mla_unembed_seg128, "mla_unembed_out_seg128_mlx4"}, {&p_mla_idx_score_4r, "mla_index_score_nax_4r"},
            {&p_mla_idx_topk_r8, "mla_index_topk_r8"}, {&p_moe_pf_up_seg128, "moe_pf_up_seg128_mlx4"},
            {&p_moe_pf_dn_seg128, "moe_pf_dn_seg128_mlx4"}, {&p_mla_sdpa_bf, "mla_sdpa_mpp_pf_bf"},
            {&p_mla_sdpa_fp16, "mla_sdpa_mpp_pf_fp16"}, {&p_mla_q_rope_ip, "mla_q_rope_inplace"},
            {&p_mla_kv_proj_k, "mla_kv_proj_k_seg128_mlx4"}, {&p_mla_kv_proj_v, "mla_kv_proj_v_seg128_mlx4"},
            {&p_mla_build_mask, "mla_build_sparse_mask"}, {&p_mla_sdpa_256, "mla_sdpa_dense_nax_256"},
            {&p_mla_q_rope_head, "mla_q_rope_head_inplace"}, {&p_mla_sdpa_bk128, "mla_sdpa_dense_nax_256_bk128"},
            {&p_mla_idx_score_r6, "mla_index_score_nax_r6"}, {&p_moe_dedup_split_r6, "moe_dedup_split_r6"},
            {&p_moe_up_dedup_r6, "moe_up_dedup_r6"}, {&p_moe_dn_dedup_r6, "moe_dn_dedup_r6"},
            {&p_moe_up_nax16_db_r6, "moe_up_nax16_db_r6"}, {&p_moe_dn_nax16_db_r6, "moe_dn_nax16_db_r6"},
            {&p_gemm4_bm64_sk_r8, "gemm_mlx4_nax_bm64_bn32_sk_r8"}, {&p_moe_dedup_split3_r8, "moe_dedup_split3_r8"},
            {&p_mtp_batch_chain_r8, "mtp_batch_chain_prep_r8"},
            {&p_moe_up_nax64_3tg_r8, "moe_up_nax64_3tg_r8"}, {&p_moe_dn_nax64_3tg_r8, "moe_dn_nax64_3tg_r8"},
        };
        constexpr size_t N_PSO = sizeof(pso_specs) / sizeof(pso_specs[0]);
        std::atomic<size_t> pso_next{0};
        std::thread pso_threads[4];
        for (int ti = 0; ti < 4; ++ti) {
            pso_threads[ti] = std::thread([&]() {
                while (true) {
                    size_t idx = pso_next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= N_PSO) break;
                    *(pso_specs[idx].dst) = cp(pso_specs[idx].name);
                }
            });
        }

        bool w_ok = weights.load(ctx, p_first_touch, model_dir);
        auto t_join0 = std::chrono::steady_clock::now();
        for (int ti = 0; ti < 4; ++ti) pso_threads[ti].join();
        double pso_join_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_join0).count();
        if (!w_ok) return false;

        // Allocate scratch buffers with mutually-exclusive Pool A & Pool B aliasing
        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        uint32_t MB = ecfg.max_batch;
        uint32_t H = c.hidden_size;
        auto sub_slice = [](const ergo::Slice& base, size_t off, size_t sz) -> ergo::Slice {
            return ergo::Slice{base.buf, base.offset + off, sz, (uint8_t*)base.cpu_ptr + off, base.gpu_addr + off};
        };
        size_t pool_a_bytes = std::max<size_t>((size_t)MB * 8 * H * 2, (size_t)MB * 64 * 576 * 2);
        pool_a_bytes = std::max<size_t>(pool_a_bytes, (size_t)MB * (3 * c.dense_inter) * 2);
        size_t pool_b_bytes = std::max<size_t>((size_t)MB * 64 * 512 * 2,
                                               (size_t)MB * 8 * c.moe_inter * 2 + (size_t)MB * (3 * c.moe_inter) * 2);
        size_t est_scratch = pool_a_bytes + pool_b_bytes + (size_t)MB * (6 * H * 2 + 2784 * 2 + 2048 * 2 + 32 * 128 * 2 + 2048 * 4 + 256 * 4)
                           + (size_t)512 * ecfg.max_ctx * 4 + (size_t)MAX_DEC_B * (c.vocab_size * 4 + H * 8 * 4) + (size_t)MAX_SDPA_SLICES * 64 * 512 * 4 + (64ull << 20);
        scratch_arena = new ergo::MetalArena(ctx, 2ull << 30, est_scratch, false, false);
        auto A = [&](size_t bytes) { return scratch_arena->alloc(bytes); };

        b_kv_ptrs      = A((size_t)n_kv * MAX_SLOTS_CAP * sizeof(uint64_t));
        b_idx_ptrs     = A((size_t)n_idx * MAX_SLOTS_CAP * sizeof(uint64_t));
        memset(b_kv_ptrs.cpu_ptr, 0, b_kv_ptrs.size);
        memset(b_idx_ptrs.cpu_ptr, 0, b_idx_ptrs.size);

        b_inv_freq     = A(32 * sizeof(float));
        b_tok_ids      = A(MB * sizeof(int32_t));
        b_pos_ids      = A(MB * sizeof(uint32_t));
        b_slot_ids     = A(MB * sizeof(uint32_t));

        b_h_res        = A((size_t)MB * H * 2);
        b_x_norm       = A((size_t)MB * H * 2);
        b_h_norm       = A((size_t)MB * H * 2);
        b_slot_last_h  = A((size_t)ecfg.max_slots * H * 2);
        b_slot_sync_h  = A((size_t)ecfg.max_slots * SYNC_CAP * H * 2);
        b_mtp_chain_h  = A((size_t)ecfg.max_slots * H * 2);
        b_draft_out    = A(MAX_SLOTS_CAP * 4 * sizeof(int32_t));
        b_base_pos     = A(MAX_SLOTS_CAP * sizeof(uint32_t));
        b_base_slot    = A(MAX_SLOTS_CAP * sizeof(uint32_t));

        b_x_proj       = A((size_t)MB * 2784 * 2);
        b_qr           = A((size_t)MB * 2048 * 2);
        b_attn_y       = A((size_t)MB * H * 2);
        b_sh_out       = A((size_t)MB * H * 2);

        b_iq           = A((size_t)MB * 32 * 128 * 2);
        b_idx_scores   = A((size_t)512 * ecfg.max_ctx * sizeof(float)); // 512-row sub-blocked!
        b_sel_idx      = A((size_t)MB * 2048 * sizeof(int32_t));
        b_sparse_mask  = A(8448ull * 272ull * sizeof(uint32_t));

        b_sdpa_po      = A((size_t)MAX_SDPA_SLICES * 64 * 512 * sizeof(float));
        b_sdpa_pm      = A((size_t)MAX_SDPA_SLICES * 64 * sizeof(float));
        b_sdpa_pl      = A((size_t)MAX_SDPA_SLICES * 64 * sizeof(float));
        b_sk_part      = A(32ull * 1024 * 1024);

        b_router_logits= A((size_t)MB * 256 * sizeof(float));
        b_moe_idx      = A((size_t)MB * 8 * sizeof(uint32_t));
        b_moe_wts      = A((size_t)MB * 8 * 2);
        b_u_exp        = A(256 * sizeof(uint32_t));
        b_u_cnt        = A(256 * sizeof(uint32_t));
        b_u_rows       = A(256 * MAX_DEC_B * sizeof(uint32_t));
        b_u_slots      = A(256 * MAX_DEC_B * sizeof(uint32_t));
        b_u_scores     = A(256 * MAX_DEC_B * 2);
        b_u_num        = A(16 * sizeof(uint32_t));
        b_ind_up       = A(16 * sizeof(uint32_t));
        b_ind_dn       = A(16 * sizeof(uint32_t));
        b_hi_exp       = A(1024 * sizeof(uint32_t));
        b_hi_m0        = A(1024 * sizeof(uint32_t));
        b_hi_mc        = A(1024 * sizeof(uint32_t));
        b_ind_hi_up    = A(16 * sizeof(uint32_t));
        b_ind_hi_dn    = A(16 * sizeof(uint32_t));
        b_moe_act_dec  = A((size_t)MAX_DEC_B * 8 * c.moe_inter * 2);
        b_moe_yslot    = A((size_t)MAX_DEC_B * H * 8 * sizeof(float));

        uint32_t max_tiles = MB * 8 + 256;
        b_pf_sorted_tok= A((size_t)MB * 8 * sizeof(uint32_t));
        b_pf_inv_pos   = A((size_t)MB * 8 * sizeof(uint32_t));
        b_pf_tile_exp  = A((size_t)max_tiles * sizeof(uint32_t));
        b_pf_tile_m0   = A((size_t)max_tiles * sizeof(uint32_t));
        b_pf_tile_mc   = A((size_t)max_tiles * sizeof(uint32_t));

        // Disjoint aliased scratch pools (Pool A <-> Pool B never read & write same pool simultaneously!)
        ergo::Slice pool_a = A(pool_a_bytes);
        ergo::Slice pool_b = A(pool_b_bytes);

        b_q_lat        = sub_slice(pool_a, 0, (size_t)MB * 64 * 576 * 2);
        b_o_full       = sub_slice(pool_a, 0, (size_t)MB * 16384 * 2);
        b_k_full       = sub_slice(pool_a, 8448ull * 16384ull * 2ull, 8448ull * 16384ull * 2ull);
        b_v_full       = sub_slice(pool_a, 2ull * 8448ull * 16384ull * 2ull, 8448ull * 16384ull * 2ull);
        b_mtp_eh       = sub_slice(pool_a, 0, (size_t)MB * 2 * H * 2);
        b_mlp_gu       = sub_slice(pool_a, 0, (size_t)MB * (2 * c.dense_inter) * 2);
        b_mlp_act      = sub_slice(pool_a, (size_t)MB * (2 * c.dense_inter) * 2, (size_t)MB * c.dense_inter * 2);
        b_pf_x_packed  = sub_slice(pool_a, 0, (size_t)MB * 8 * H * 2);
        b_pf_y_packed  = sub_slice(pool_a, 0, (size_t)MB * 8 * H * 2);

        b_q_full       = sub_slice(pool_b, 0, (size_t)MB * 16384 * 2);
        b_o_lat        = sub_slice(pool_b, 0, (size_t)MB * 64 * 512 * 2);
        b_mtp_h_in     = sub_slice(pool_b, 0, (size_t)MB * H * 2);
        b_pf_act_packed= sub_slice(pool_b, 0, (size_t)MB * 8 * c.moe_inter * 2);
        b_moe_sh_gu    = sub_slice(pool_b, (size_t)MB * 8 * c.moe_inter * 2, (size_t)MB * (2 * c.moe_inter) * 2);
        b_moe_sh_act   = sub_slice(pool_b, (size_t)MB * 8 * c.moe_inter * 2 + (size_t)MB * (2 * c.moe_inter) * 2, (size_t)MB * c.moe_inter * 2);

        b_logits       = A((size_t)MAX_DEC_B * c.vocab_size * sizeof(float));
        b_am_val       = A((size_t)MAX_DEC_B * 256 * sizeof(float));
        b_am_idx       = A((size_t)MAX_DEC_B * 256 * sizeof(int32_t));
        b_am_sum       = A((size_t)MAX_DEC_B * 256 * sizeof(float));
        b_am_out       = A((size_t)MAX_DEC_B * sizeof(int32_t));
        b_am_prob      = A((size_t)MAX_DEC_B * sizeof(float));
        b_am_max       = A((size_t)MAX_DEC_B * sizeof(float));
        b_draft_prob   = A(MAX_SLOTS_CAP * 4 * sizeof(float));
        b_gather_idx   = A(MAX_SLOTS_CAP * sizeof(uint32_t));
        b_cand_cut     = A((size_t)MAX_DEC_B * sizeof(float));
        b_cand_val     = A((size_t)MAX_DEC_B * MAX_CAND * sizeof(float));
        b_cand_idx     = A((size_t)MAX_DEC_B * MAX_CAND * sizeof(int32_t));
        b_cand_cnt     = A((size_t)MAX_DEC_B * sizeof(uint32_t));

        scratch_arena->commit_and_first_touch(p_first_touch);
        // Move 37 R7: Allocate ONE lazy Elastic Contiguous KV Pool (32 x 4K = 128K tokens, 0 GiB eager touch!)
        unit_kv_bytes = (size_t)KV_UNIT_CTX * (c.kv_lora_rank + c.qk_rope_dim) * 2ull;
        unit_idx_bytes = (size_t)KV_UNIT_CTX * c.idx_head_dim * 2ull;
        size_t pool_kv_layer = (size_t)KV_POOL_UNITS * unit_kv_bytes;
        size_t pool_idx_layer = (size_t)KV_POOL_UNITS * unit_idx_bytes;
        size_t kv_pool_total = pool_kv_layer * n_kv + pool_idx_layer * n_idx;
        kv_pool_arena = new ergo::MetalArena(ctx, 1ull << 30, kv_pool_total, false, false);
        kv_pool_kv.resize(n_kv);
        kv_pool_idx.resize(n_idx);
        for (uint32_t l = 0; l < n_kv; ++l) kv_pool_kv[l] = kv_pool_arena->alloc(pool_kv_layer);
        for (uint32_t l = 0; l < n_idx; ++l) kv_pool_idx[l] = kv_pool_arena->alloc(pool_idx_layer);
        kv_pool_arena->commit_and_first_touch(nullptr); // Pure lazy demand-paged residency (0 runtime commits!)
        memset(kv_unit_owner, 0xFF, sizeof(kv_unit_owner));
        kv_slots.resize(ecfg.max_slots);
        streams.resize(ecfg.max_slots);
        ensure_slot_kv(0u, ecfg.max_ctx);
        prefix_cache.configure(n_kv, n_idx, std::min<uint32_t>(ecfg.max_ctx, 19000u));

        // Precompute float64 RoPE inv_freq[32] -> F32
        float* invp = (float*)b_inv_freq.cpu_ptr;
        for (uint32_t i = 0; i < 32; ++i) {
            invp[i] = (float)std::pow((double)c.rope_theta, -(double)(2u * i) / 64.0);
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Ready in %.2fs (PSO_join=%.1fms) | ElasticKV=%.2f GiB lazy (%ux%uK, %u slots) | Scratch=%.0f MiB | MTP=%s (K=%u) | BankChain=%s\n",
                load_s, pso_join_ms, kv_pool_arena->total_allocated_bytes() / 1073741824.0, KV_POOL_UNITS, KV_UNIT_CTX / 1024u, ecfg.max_slots,
                scratch_arena->total_allocated_bytes() / 1048576.0,
                weights.has_mtp ? "ON" : "OFF", ecfg.mtp_k,
                ecfg.sync_bank ? "SYNC" : "GPU-EVENT");
        return true;
    }

    // --- Low-level dispatch helpers ---

    void disp_q4(uint64_t X, const Q4Mat& W, uint64_t Y, uint32_t M, uint32_t flags = 1u, uint64_t aux = 0, MMArgTable* tbl = nullptr) {
        MMArgTable* t = tbl ? tbl : at;
        struct MlxP { uint32_t M, N, K, flags; } p{M, W.N, W.K, flags};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(t, 0, X);
        mm_argtable_set_addr(t, 1, W.w);
        mm_argtable_set_addr(t, 2, W.s);
        mm_argtable_set_addr(t, 3, W.b);
        mm_argtable_set_addr(t, 4, aux ? aux : X);
        mm_argtable_set_addr(t, 5, Y);
        mm_argtable_set_addr(t, 6, pa);
        mm_enc_set_argtable(ctx, t);
        if (M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv4_b1);
            mm_enc_dispatch_tg(ctx, (W.N + 15u) >> 4, 1, 1, 128, 1, 1);
        } else if (ecfg.r8_dense_bm64 && M >= 17u && M <= MAX_DEC_B && (M <= 64u || W.N < 16384u) && (W.K & 127u) == 0u && (flags & 4u) == 0u) {
            // Move 37 R8: 8.5 KiB 3-TG/Core 4-SG BM=64 BN=32 BK=128 Split-K Q4 NAX (M=17..192!)
            // Upgrades o_proj, x_proj, q_b_proj, shared_gate_up, shared_down, and lm_head!
            uint32_t sk = 1u;
            if (tbl == nullptr && W.K >= 6144u && W.N < 16384u) {
                sk = (W.K >= 12288u) ? ((M <= 64u) ? 4u : 2u) : ((M <= 64u) ? 2u : 1u);
                if ((size_t)sk * M * W.N * sizeof(float) > b_sk_part.size) sk = 1u;
            }
            struct MlxSkP { uint32_t M, N, K, flags, SK; } sp{M, W.N, W.K, flags, sk};
            uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
            mm_argtable_set_addr(t, 0, X);
            mm_argtable_set_addr(t, 1, W.w);
            mm_argtable_set_addr(t, 2, W.s);
            mm_argtable_set_addr(t, 3, W.b);
            mm_argtable_set_addr(t, 4, aux ? aux : X);
            mm_argtable_set_addr(t, 5, (sk > 1u) ? b_sk_part.gpu_addr : Y);
            mm_argtable_set_addr(t, 6, spa);
            mm_enc_set_pipeline(ctx, p_gemm4_bm64_sk_r8);
            mm_enc_set_argtable(ctx, t);
            mm_enc_dispatch_tg(ctx, (W.N + 31u) >> 5, sk, (M + 63u) >> 6, 128, 1, 1);
            if (sk > 1u) {
                mm_enc_barrier(ctx);
                mm_argtable_set_addr(t, 0, b_sk_part.gpu_addr);
                mm_argtable_set_addr(t, 1, aux ? aux : X);
                mm_argtable_set_addr(t, 2, Y);
                mm_argtable_set_addr(t, 3, spa);
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_enc_set_argtable(ctx, t);
                mm_enc_dispatch_threads(ctx, W.N, M, 1, 256, 1, 1);
            }
        } else if (M >= ecfg.nax_m16_min && M <= 16u && W.N >= 16384u && W.K <= 6144u) {
            mm_enc_set_pipeline(ctx, p_gemm4_m16_bn32);
            mm_enc_dispatch_tg(ctx, (W.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else if (M >= ecfg.nax_m16_min && M <= MAX_DEC_B && W.K >= 6144u && W.N < 16384u && tbl == nullptr) {
            uint32_t sk = (W.K >= 12288u) ? ((M <= 32u) ? 8u : 4u) : ((M <= 32u) ? 4u : 2u);
            if ((size_t)sk * M * W.N * sizeof(float) <= b_sk_part.size) {
                struct MlxSkP { uint32_t M, N, K, flags, SK; } sp{M, W.N, W.K, flags, sk};
                uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
                mm_argtable_set_addr(t, 0, X);
                mm_argtable_set_addr(t, 1, W.w);
                mm_argtable_set_addr(t, 2, W.s);
                mm_argtable_set_addr(t, 3, W.b);
                mm_argtable_set_addr(t, 4, b_sk_part.gpu_addr);
                mm_argtable_set_addr(t, 5, spa);
                mm_enc_set_pipeline(ctx, p_gemm4_m16_bn32_sk);
                mm_enc_set_argtable(ctx, t);
                mm_enc_dispatch_tg(ctx, (W.N + 31u) >> 5, sk, (M + 15u) >> 4, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_argtable_set_addr(t, 0, b_sk_part.gpu_addr);
                mm_argtable_set_addr(t, 1, aux ? aux : X);
                mm_argtable_set_addr(t, 2, Y);
                mm_argtable_set_addr(t, 3, spa);
                mm_enc_set_pipeline(ctx, p_sk_reduce);
                mm_enc_set_argtable(ctx, t);
                mm_enc_dispatch_threads(ctx, W.N, M, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, (M <= 12u) ? p_gemv4_mb2_hi : p_gemv4_mb);
                if (M <= 12u) mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
                else          mm_enc_dispatch_tg(ctx, (W.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            }
        } else if (M <= 4u) {
            mm_enc_set_pipeline(ctx, p_gemv4_mb2);
            mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 12u) {
            mm_enc_set_pipeline(ctx, p_gemv4_mb2_hi);
            mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 16u) {
            mm_enc_set_pipeline(ctx, p_gemv4_mb);
            mm_enc_dispatch_tg(ctx, (W.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_gemm4_m32);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        } else if (ecfg.r4_dense && M > 64u && (W.K & 127u) == 0u) {
            mm_enc_set_pipeline(ctx, p_gemm4_seg128);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
        } else if (ecfg.nax_use_bm64 || M <= 256u) {
            mm_enc_set_pipeline(ctx, p_gemm4_m64);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_gemm4_m128);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void disp_rms(uint64_t X, uint64_t W, uint64_t Y, uint32_t B, uint32_t D, float eps) {
        struct RmsP { uint32_t B, D; float eps; } p{B, D, eps};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, X);
        mm_argtable_set_addr(at, 1, W);
        mm_argtable_set_addr(at, 2, Y);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_pipeline(ctx, p_rms);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
    }

    void disp_add_rms(uint64_t H_buf, uint64_t R_buf, uint64_t W, uint64_t Y, uint32_t B, uint32_t D, float eps) {
        struct RmsP { uint32_t B, D; float eps; } p{B, D, eps};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, H_buf);
        mm_argtable_set_addr(at, 1, R_buf);
        mm_argtable_set_addr(at, 2, W);
        mm_argtable_set_addr(at, 3, Y);
        mm_argtable_set_addr(at, 4, pa);
        mm_enc_set_pipeline(ctx, p_add_rms);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
    }

    void disp_vec_add(uint64_t dst, uint64_t src, uint32_t n) {
        struct ElemP { uint32_t n; } p{n};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, dst);
        mm_argtable_set_addr(at, 1, src);
        mm_argtable_set_addr(at, 2, pa);
        mm_enc_set_pipeline(ctx, p_vec_add);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_threads(ctx, n >> 2, 1, 1, 256, 1, 1);
    }

    // Encode a single GlmMoeDsa layer (MLA-DSA + Dense/MoE + optional fused next_input_norm)
    void encode_layer(const LayerWeights& lw, uint32_t B, uint32_t max_pos,
                      bool already_normed, uint64_t next_input_norm, uint32_t single_slot = 0u) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        uint32_t kv_stride = ecfg.max_ctx * 576u;
        uint32_t idx_stride = ecfg.max_ctx * 128u;
        uint64_t kv_addr = kv_ptrs_addr(lw.layer_idx);
        uint64_t idx_addr = (lw.indexer_slot >= 0) ? idx_ptrs_addr((uint32_t)lw.indexer_slot) : kv_addr;

        // 0. Input RMSNorm (skipped when previous layer fused it into b_x_norm!)
        if (!already_normed) {
            disp_rms(b_h_res.gpu_addr, lw.input_norm, b_x_norm.gpu_addr, B, H, c.rms_norm_eps);
            mm_enc_barrier(ctx);
        }

        // 1. Fused x_proj (q_a + kv_a + [wk + weights_proj])
        disp_q4(b_x_norm.gpu_addr, lw.x_proj, b_x_proj.gpu_addr, B, 1u);
        mm_enc_barrier(ctx);

        // 2. Fused mla_prep (q_a_norm -> qr, kv_a_norm + k_pe RoPE -> kv_cache, [idx k_norm + RoPE -> idx_k_cache])
        {
            struct MlaPrepP {
                uint32_t B, x_stride, kv_stride, idx_stride, has_indexer;
                float mla_eps;
            } p{B, lw.x_proj.N, kv_stride, idx_stride, lw.has_indexer ? 1u : 0u, c.mla_eps};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_x_proj.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.q_a_norm);
            mm_argtable_set_addr(at, 2, lw.kv_a_norm);
            mm_argtable_set_addr(at, 3, lw.has_indexer ? lw.idx_k_norm_w : lw.q_a_norm);
            mm_argtable_set_addr(at, 4, lw.has_indexer ? lw.idx_k_norm_b : lw.q_a_norm);
            mm_argtable_set_addr(at, 5, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 6, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 7, b_slot_ids.gpu_addr);
            mm_argtable_set_addr(at, 8, b_qr.gpu_addr);
            mm_argtable_set_addr(at, 9, kv_addr);
            mm_argtable_set_addr(at, 10, idx_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_pipeline(ctx, p_mla_prep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 3. q_b_proj (+ indexer wq_b if full layer, OR overlap mla_kv_proj_k on shared non-abs layers!)
        bool run_indexer = lw.has_indexer && (max_pos >= c.idx_topk);
        uint32_t na_lim = std::min(ecfg.r5_nonabs_max, 8448u);
        bool use_non_abs = ecfg.r4_non_abs && (single_slot != 0xFFFFFFFFu) && (B > 64u) && (B <= na_lim) && (max_pos < na_lim);
        uint32_t L_kv_na = max_pos + 1u;
        uint64_t napa = 0ull;
        if (use_non_abs) {
            uint32_t mask_words = (L_kv_na + 31u) >> 5;
            uint32_t use_mask = (max_pos >= c.idx_topk) ? 1u : 0u;
            struct NonAbsP { uint32_t B, L_kv, kv_stride, slot, topk, mask_words, use_mask; float scale; } nap{
                B, L_kv_na, 0u, 0u, c.idx_topk, mask_words, use_mask, 0.0625f
            };
            napa = mm_push_constants(ctx, &nap, sizeof(nap));
        }

        bool use_qhead = use_non_abs && ecfg.r4_dense;
        disp_q4(b_qr.gpu_addr, lw.q_b_proj, b_q_full.gpu_addr, B, use_qhead ? 5u : 1u, 0, at);
        if (run_indexer) {
            disp_q4(b_qr.gpu_addr, lw.idx_wq_b, b_iq.gpu_addr, B, 1u, 0, at2);
        } else if (use_non_abs) {
            // Overlap K_full proj (reads kv_slot_addr -> writes pool_a) with q_b_proj (reads b_qr -> writes pool_b)!
            mm_argtable_set_addr(at2, 0, kv_slot_addr(lw.layer_idx, single_slot));
            mm_argtable_set_addr(at2, 1, lw.embed_q.w);
            mm_argtable_set_addr(at2, 2, lw.embed_q.s);
            mm_argtable_set_addr(at2, 3, lw.embed_q.b);
            mm_argtable_set_addr(at2, 4, b_k_full.gpu_addr);
            mm_argtable_set_addr(at2, 5, napa);
            mm_enc_set_pipeline(ctx, p_mla_kv_proj_k);
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_tg(ctx, 3, (L_kv_na + 127u) >> 7, 64, 256, 1, 1);
        }
        mm_enc_barrier(ctx);

        if (use_non_abs) {
            if (!run_indexer) {
                // Shared layer: overlap Q RoPE (pool_b) with V_full proj (kv_addr -> pool_a)! (-1 barrier wave!)
                mm_argtable_set_addr(at, 0, b_q_full.gpu_addr);
                mm_argtable_set_addr(at, 1, b_inv_freq.gpu_addr);
                mm_argtable_set_addr(at, 2, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 3, napa);
                mm_enc_set_pipeline(ctx, use_qhead ? p_mla_q_rope_head : p_mla_q_rope_ip);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, (B + 7u) >> 3, 1, 256, 1, 1);

                mm_argtable_set_addr(at2, 0, kv_slot_addr(lw.layer_idx, single_slot));
                mm_argtable_set_addr(at2, 1, lw.unembed_out.w);
                mm_argtable_set_addr(at2, 2, lw.unembed_out.s);
                mm_argtable_set_addr(at2, 3, lw.unembed_out.b);
                mm_argtable_set_addr(at2, 4, b_v_full.gpu_addr);
                mm_argtable_set_addr(at2, 5, napa);
                mm_enc_set_pipeline(ctx, p_mla_kv_proj_v);
                mm_enc_set_argtable(ctx, at2);
                mm_enc_dispatch_tg(ctx, 4, (L_kv_na + 127u) >> 7, 64, 256, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                {
                    mm_argtable_set_addr(at, 0, b_q_full.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_inv_freq.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 3, napa);
                    mm_enc_set_pipeline(ctx, use_qhead ? p_mla_q_rope_head : p_mla_q_rope_ip);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, (B + 7u) >> 3, 1, 256, 1, 1);
                }
                {
                    mm_argtable_set_addr(at2, 0, b_iq.gpu_addr);
                    mm_argtable_set_addr(at2, 1, b_inv_freq.gpu_addr);
                    mm_argtable_set_addr(at2, 2, b_pos_ids.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_mla_idx_qrope);
                    mm_enc_set_argtable(ctx, at2);
                    mm_enc_dispatch_tg(ctx, 32, B, 1, 32, 1, 1);
                }
                mm_enc_barrier(ctx);

                {
                    mm_argtable_set_addr(at, 0, kv_slot_addr(lw.layer_idx, single_slot));
                    mm_argtable_set_addr(at, 1, lw.embed_q.w);
                    mm_argtable_set_addr(at, 2, lw.embed_q.s);
                    mm_argtable_set_addr(at, 3, lw.embed_q.b);
                    mm_argtable_set_addr(at, 4, b_k_full.gpu_addr);
                    mm_argtable_set_addr(at, 5, napa);
                    mm_enc_set_pipeline(ctx, p_mla_kv_proj_k);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 3, (L_kv_na + 127u) >> 7, 64, 256, 1, 1);
                }
                {
                    mm_argtable_set_addr(at2, 0, kv_slot_addr(lw.layer_idx, single_slot));
                    mm_argtable_set_addr(at2, 1, lw.unembed_out.w);
                    mm_argtable_set_addr(at2, 2, lw.unembed_out.s);
                    mm_argtable_set_addr(at2, 3, lw.unembed_out.b);
                    mm_argtable_set_addr(at2, 4, b_v_full.gpu_addr);
                    mm_argtable_set_addr(at2, 5, napa);
                    mm_enc_set_pipeline(ctx, p_mla_kv_proj_v);
                    mm_enc_set_argtable(ctx, at2);
                    mm_enc_dispatch_tg(ctx, 4, (L_kv_na + 127u) >> 7, 64, 256, 1, 1);
                }
                mm_enc_barrier(ctx);
            }

            if (run_indexer) {
                const uint32_t* pos_cpu = (const uint32_t*)b_pos_ids.cpu_ptr;
                for (uint32_t r0 = 0; r0 < B; r0 += 512u) {
                    uint32_t blk = std::min(512u, B - r0);
                    uint32_t blk_max_pos = max_pos;
                    if (B > MAX_DEC_B) {
                        blk_max_pos = 0u;
                        for (uint32_t ri = 0; ri < blk; ++ri) {
                            if (pos_cpu[r0 + ri] > blk_max_pos) blk_max_pos = pos_cpu[r0 + ri];
                        }
                        if (blk_max_pos < c.idx_topk) continue;
                    }
                    struct IdxScP { uint32_t B, row_off, x_stride, idx_stride, score_stride; float wscale; } p{
                        blk, r0, lw.x_proj.N, idx_stride, ecfg.max_ctx, 1.0f / 64.0f
                    };
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_iq.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_x_proj.gpu_addr);
                    mm_argtable_set_addr(at, 2, idx_addr);
                    mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_idx_scores.gpu_addr);
                    mm_argtable_set_addr(at, 6, pa);
                    if (ecfg.r6_idx_nax && single_slot != 0xFFFFFFFFu && blk >= 16u) {
                        mm_enc_set_pipeline(ctx, p_mla_idx_score_r6);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, (blk + 15u) >> 4, 1, 256, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_mla_idx_score);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, blk, 1, 128, 1, 1);
                    }
                    mm_enc_barrier(ctx);

                    struct TopkP { uint32_t B, row_off, score_stride, topk; } tp{blk, r0, ecfg.max_ctx, c.idx_topk};
                    uint64_t tpa = mm_push_constants(ctx, &tp, sizeof(tp));
                    mm_argtable_set_addr(at, 0, b_idx_scores.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr);
                    mm_argtable_set_addr(at, 3, tpa);
                    mm_enc_set_pipeline(ctx, ecfg.r4_idx ? p_mla_idx_topk_r8 : p_mla_idx_topk);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, blk, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
                mm_argtable_set_addr(at, 0, b_sel_idx.gpu_addr);
                mm_argtable_set_addr(at, 1, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, b_sparse_mask.gpu_addr);
                mm_argtable_set_addr(at, 3, napa);
                mm_enc_set_pipeline(ctx, p_mla_build_mask);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }

            mm_argtable_set_addr(at, 0, b_q_full.gpu_addr);
            mm_argtable_set_addr(at, 1, b_k_full.gpu_addr);
            mm_argtable_set_addr(at, 2, b_v_full.gpu_addr);
            mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 4, b_sparse_mask.gpu_addr);
            mm_argtable_set_addr(at, 5, b_o_full.gpu_addr);
            mm_argtable_set_addr(at, 6, napa);
            if (ecfg.r5_bk128) {
                mm_enc_set_pipeline(ctx, p_mla_sdpa_bk128);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, (B + 31u) >> 5, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_mla_sdpa_256);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, (B + 63u) >> 6, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);
        } else {
        // 4. Fused embed_q + q_pe RoPE -> b_q_lat (+ indexer q_rope if run_indexer)
        {
            struct HeadP { uint32_t B; } p{B};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_q_full.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.embed_q.w);
            mm_argtable_set_addr(at, 2, lw.embed_q.s);
            mm_argtable_set_addr(at, 3, lw.embed_q.b);
            mm_argtable_set_addr(at, 4, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 5, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 6, b_q_lat.gpu_addr);
            mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            if (B <= 4u) {
                mm_enc_set_pipeline(ctx, p_mla_absorb_dec);
                mm_enc_dispatch_tg(ctx, 2048, 1, 1, 128, 1, 1);
            } else if (B <= 16u) {
                mm_enc_set_pipeline(ctx, p_mla_absorb_dec_hi);
                mm_enc_dispatch_tg(ctx, 2048, 1, 1, 128, 1, 1);
            } else if (B <= 32u) {
                mm_enc_set_pipeline(ctx, p_mla_absorb_nax);
                mm_enc_dispatch_tg(ctx, 8, (B + 63u) >> 6, 64, 128, 1, 1);
            } else if (ecfg.r4_mla_proj) {
                mm_enc_set_pipeline(ctx, p_mla_absorb_seg128);
                mm_enc_dispatch_tg(ctx, 8, (B + 127u) >> 7, 64, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_mla_absorb_nax);
                mm_enc_dispatch_tg(ctx, 8, (B + 63u) >> 6, 64, 128, 1, 1);
            }
        }
        if (run_indexer) {
            mm_argtable_set_addr(at2, 0, b_iq.gpu_addr);
            mm_argtable_set_addr(at2, 1, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at2, 2, b_pos_ids.gpu_addr);
            mm_enc_set_pipeline(ctx, p_mla_idx_qrope);
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_tg(ctx, 32, B, 1, 32, 1, 1);
        }
        mm_enc_barrier(ctx);

        // 5. Indexer NAX scoring + top-2048 selection in 512-row sub-blocks (only when has_indexer && max_pos >= 2048)
        if (run_indexer) {
            const uint32_t* pos_cpu = (const uint32_t*)b_pos_ids.cpu_ptr;
            for (uint32_t r0 = 0; r0 < B; r0 += 512u) {
                uint32_t blk = std::min(512u, B - r0);
                uint32_t blk_max_pos = max_pos;
                if (B > MAX_DEC_B) {
                    blk_max_pos = 0u;
                    for (uint32_t ri = 0; ri < blk; ++ri) {
                        if (pos_cpu[r0 + ri] > blk_max_pos) blk_max_pos = pos_cpu[r0 + ri];
                    }
                    if (blk_max_pos < c.idx_topk) continue;
                }
                struct IdxScP { uint32_t B, row_off, x_stride, idx_stride, score_stride; float wscale; } p{
                    blk, r0, lw.x_proj.N, idx_stride, ecfg.max_ctx, 1.0f / 64.0f
                };
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_iq.gpu_addr);
                mm_argtable_set_addr(at, 1, b_x_proj.gpu_addr);
                mm_argtable_set_addr(at, 2, idx_addr);
                mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 5, b_idx_scores.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                if (ecfg.r6_idx_nax && single_slot != 0xFFFFFFFFu && blk >= 16u) {
                    mm_enc_set_pipeline(ctx, p_mla_idx_score_r6);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, (blk + 15u) >> 4, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_mla_idx_score);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, blk, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx);

                struct TopkP { uint32_t B, row_off, score_stride, topk; } tp{blk, r0, ecfg.max_ctx, c.idx_topk};
                uint64_t tpa = mm_push_constants(ctx, &tp, sizeof(tp));
                mm_argtable_set_addr(at, 0, b_idx_scores.gpu_addr);
                mm_argtable_set_addr(at, 1, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr);
                mm_argtable_set_addr(at, 3, tpa);
                mm_enc_set_pipeline(ctx, ecfg.r4_idx ? p_mla_idx_topk_r8 : p_mla_idx_topk);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, blk, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        // 6. MLA Latent SDPA (Direct for short ctx, Split-K for decode B<=32, 8-SG Lockstep NAX FlashMLA for B>32!)
        const uint32_t sdpa_nax_thresh = ecfg.r8_sdpa_nax33 ? 32u : MAX_DEC_B;
        if (B <= sdpa_nax_thresh) {
            uint32_t eff_kv = std::min(max_pos + 1u, c.idx_topk);
            if (eff_kv <= 256u || (B >= 4u && eff_kv <= 512u)) {
                struct SplitP { uint32_t B, kv_stride, topk, n_splits; float scale; } p{
                    B, kv_stride, c.idx_topk, 1u, 0.0625f
                };
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr);
                mm_argtable_set_addr(at, 1, kv_addr);
                mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr);
                mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 5, b_o_lat.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_pipeline(ctx, p_mla_sdpa_direct);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                uint32_t n_splits = (eff_kv <= 512u ? 4u : (eff_kv <= 1024u ? 8u : 16u));
                n_splits = std::min(n_splits, std::max(1u, MAX_SDPA_SLICES / B));
                struct SplitP { uint32_t B, kv_stride, topk, n_splits; float scale; } p{
                    B, kv_stride, c.idx_topk, n_splits, 0.0625f
                };
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr);
                mm_argtable_set_addr(at, 1, kv_addr);
                mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr);
                mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 5, b_sdpa_po.gpu_addr);
                mm_argtable_set_addr(at, 6, b_sdpa_pm.gpu_addr);
                mm_argtable_set_addr(at, 7, b_sdpa_pl.gpu_addr);
                mm_argtable_set_addr(at, 8, pa);
                mm_enc_set_pipeline(ctx, p_mla_sdpa_split);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, n_splits, B, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_argtable_set_addr(at, 0, b_sdpa_po.gpu_addr);
                mm_argtable_set_addr(at, 1, b_sdpa_pm.gpu_addr);
                mm_argtable_set_addr(at, 2, b_sdpa_pl.gpu_addr);
                mm_argtable_set_addr(at, 3, b_o_lat.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_pipeline(ctx, p_mla_sdpa_comb);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        } else {
            struct NaxPfP { uint32_t B, kv_stride, topk; float scale; } p{B, kv_stride, c.idx_topk, 0.0625f};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr);
            mm_argtable_set_addr(at, 1, kv_addr);
            mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr);
            mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
            mm_argtable_set_addr(at, 5, b_o_lat.gpu_addr);
            mm_argtable_set_addr(at, 6, pa);
            mm_enc_set_pipeline(ctx, ecfg.r4_sdpa_mode == 1 ? p_mla_sdpa_bf : (ecfg.r4_sdpa_mode == 2 ? p_mla_sdpa_fp16 : p_mla_sdpa_nax));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 2, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        // 7. unembed_out + o_proj
        {
            struct HeadP { uint32_t B; } p{B};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_o_lat.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.unembed_out.w);
            mm_argtable_set_addr(at, 2, lw.unembed_out.s);
            mm_argtable_set_addr(at, 3, lw.unembed_out.b);
            mm_argtable_set_addr(at, 4, b_o_full.gpu_addr);
            mm_argtable_set_addr(at, 5, pa);
            mm_enc_set_argtable(ctx, at);
            if (B <= 4u) {
                mm_enc_set_pipeline(ctx, p_mla_unembed_dec);
                mm_enc_dispatch_tg(ctx, 1024, 1, 1, 128, 1, 1);
            } else if (B <= 16u) {
                mm_enc_set_pipeline(ctx, p_mla_unembed_dec_hi);
                mm_enc_dispatch_tg(ctx, 1024, 1, 1, 128, 1, 1);
            } else if (B <= sdpa_nax_thresh) {
                mm_enc_set_pipeline(ctx, p_mla_unembed_nax);
                mm_enc_dispatch_tg(ctx, 4, (B + 63u) >> 6, 64, 128, 1, 1);
            } else if (ecfg.r4_mla_proj) {
                mm_enc_set_pipeline(ctx, p_mla_unembed_seg128);
                mm_enc_dispatch_tg(ctx, 4, (B + 127u) >> 7, 64, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_mla_unembed_nax);
                mm_enc_dispatch_tg(ctx, 4, (B + 63u) >> 6, 64, 128, 1, 1);
            }
            mm_enc_barrier(ctx);
        }
        }
        disp_q4(b_o_full.gpu_addr, lw.o_proj, b_attn_y.gpu_addr, B, 1u);
        mm_enc_barrier(ctx);

        // 8. Fused residual add + post_attention_layernorm -> b_x_norm
        disp_add_rms(b_h_res.gpu_addr, b_attn_y.gpu_addr, lw.post_norm, b_x_norm.gpu_addr, B, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);

        // 9. FFN: Dense (layers 0..2) or MoE (layers 3..77 + MTP)
        if (!lw.is_moe) {
            disp_q4(b_x_norm.gpu_addr, lw.dense_gate_up, b_mlp_gu.gpu_addr, B, 1u);
            mm_enc_barrier(ctx);
            {
                struct SwP { uint32_t B, I; } p{B, c.dense_inter};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_mlp_gu.gpu_addr);
                mm_argtable_set_addr(at, 1, b_mlp_act.gpu_addr);
                mm_argtable_set_addr(at, 2, pa);
                mm_enc_set_pipeline(ctx, p_swiglu_fused);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_threads(ctx, c.dense_inter >> 2, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            disp_q4(b_mlp_act.gpu_addr, lw.dense_down, b_attn_y.gpu_addr, B, 1u);
            mm_enc_barrier(ctx);
            if (next_input_norm) {
                disp_add_rms(b_h_res.gpu_addr, b_attn_y.gpu_addr, next_input_norm, b_x_norm.gpu_addr, B, H, c.rms_norm_eps);
            } else {
                disp_vec_add(b_h_res.gpu_addr, b_attn_y.gpu_addr, B * H);
            }
            mm_enc_barrier(ctx);
        } else {
            // Router BF16 GEMV/NAX + shared_experts gate_up concurrently!
            {
                struct RtP { uint32_t B, N, K; } p{B, c.n_routed_experts, H};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.moe_gate_w);
                mm_argtable_set_addr(at, 2, b_router_logits.gpu_addr);
                mm_argtable_set_addr(at, 3, pa);
                if (B <= 16u) {
                    mm_enc_set_pipeline(ctx, p_router_mb);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 32, (B + 7u) >> 3, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx, p_router_nax);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 4, (B + 31u) >> 5, 1, 128, 1, 1);
                }
            }
            disp_q4(b_x_norm.gpu_addr, lw.shared_gate_up, b_moe_sh_gu.gpu_addr, B, 1u, 0, at2);
            mm_enc_barrier(ctx);

            // Route top-8 selection + shared_experts SwiGLU concurrently!
            {
                struct SelP { uint32_t B, N_exp, topk; float scale; } p{B, c.n_routed_experts, c.top_k, c.routed_scale};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_router_logits.gpu_addr);
                mm_argtable_set_addr(at, 1, lw.moe_gate_bias);
                mm_argtable_set_addr(at, 2, b_moe_idx.gpu_addr);
                mm_argtable_set_addr(at, 3, b_moe_wts.gpu_addr);
                mm_argtable_set_addr(at, 4, pa);
                mm_enc_set_pipeline(ctx, p_route_sel_warp);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, B, 1, 1, 32, 1, 1);
            }
            {
                struct SwP { uint32_t B, I; } p{B, c.moe_inter};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at2, 0, b_moe_sh_gu.gpu_addr);
                mm_argtable_set_addr(at2, 1, b_moe_sh_act.gpu_addr);
                mm_argtable_set_addr(at2, 2, pa);
                mm_enc_set_pipeline(ctx, p_swiglu_fused);
                mm_enc_set_argtable(ctx, at2);
                mm_enc_dispatch_threads(ctx, c.moe_inter >> 2, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx);

            if (B == 1u) {
                // Direct B=1 MoE fast path: ZERO dedup kernel, ZERO indirect dispatch, runs shared_down concurrently with routed up using at2!
                struct MdP { uint32_t R, H, N, topk; } mp{1u, H, c.moe_inter, c.top_k};
                uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
                {
                    mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at, 7, b_moe_idx.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 9, mpa);
                    mm_enc_set_pipeline(ctx, p_moe_up_b1);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 8u * (c.moe_inter >> 3), 1, 1, 128, 1, 1);
                }
                disp_q4(b_moe_sh_act.gpu_addr, lw.shared_down, b_sh_out.gpu_addr, 1u, 1u, 0, at2);
                mm_enc_barrier(ctx);

                {
                    mm_argtable_set_addr(at, 0, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at, 4, b_moe_idx.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_moe_wts.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 7, mpa);
                    mm_enc_set_pipeline(ctx, p_moe_dn_b1);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 8u * (H >> 4), 1, 1, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
                {
                    struct CnP { uint32_t R, H, has_next; float eps; } cp{1u, H, next_input_norm ? 1u : 0u, c.rms_norm_eps};
                    uint64_t cpa = mm_push_constants(ctx, &cp, sizeof(cp));
                    mm_argtable_set_addr(at, 0, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_sh_out.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_h_res.gpu_addr);
                    mm_argtable_set_addr(at, 3, next_input_norm ? next_input_norm : lw.post_norm);
                    mm_argtable_set_addr(at, 4, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, cpa);
                    mm_enc_set_pipeline(ctx, p_moe_comb_norm);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else if (B <= 16u) {
                // Dedup + shared_down concurrently! (Ultra-lean B=2..16 path, zero regression on c1/c4!)
                {
                    struct DdP { uint32_t R, topk, up_tiles, dn_tiles; } p{B, c.top_k, c.moe_inter >> 3, H >> 4};
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_moe_idx.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_moe_wts.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_u_exp.gpu_addr);
                    mm_argtable_set_addr(at, 3, b_u_cnt.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_u_rows.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_u_scores.gpu_addr);
                    mm_argtable_set_addr(at, 7, b_u_num.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_ind_up.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_ind_dn.gpu_addr);
                    mm_argtable_set_addr(at, 10, pa);
                    mm_enc_set_pipeline(ctx, p_moe_dedup);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                }
                disp_q4(b_moe_sh_act.gpu_addr, lw.shared_down, b_sh_out.gpu_addr, B, 1u, 0, at2);
                mm_enc_barrier(ctx);

                // Indirect deduped MoE gate+up+SwiGLU
                struct MdP { uint32_t R, H, N, topk; } mp{B, H, c.moe_inter, c.top_k};
                uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
                {
                    mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at, 7, b_u_exp.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_u_cnt.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_u_rows.gpu_addr);
                    mm_argtable_set_addr(at, 10, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at, 11, b_u_num.gpu_addr);
                    mm_argtable_set_addr(at, 12, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 13, mpa);
                    mm_enc_set_pipeline(ctx, (B <= 4u) ? p_moe_up_dedup : p_moe_up_dedup_hi);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_up.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
                // Indirect deduped MoE down
                {
                    mm_argtable_set_addr(at, 0, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at, 4, b_u_exp.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_u_cnt.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at, 7, b_u_scores.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_u_num.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 10, mpa);
                    mm_enc_set_pipeline(ctx, (B <= 5u) ? p_moe_dn_dedup : p_moe_dn_dedup_hi);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_dn.gpu_addr, 128, 1, 1);
                    mm_enc_barrier(ctx);
                }
                // Fused combine + shared + residual + next layer input_norm!
                {
                    struct CnP { uint32_t R, H, has_next; float eps; } cp{B, H, next_input_norm ? 1u : 0u, c.rms_norm_eps};
                    uint64_t cpa = mm_push_constants(ctx, &cp, sizeof(cp));
                    mm_argtable_set_addr(at, 0, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_sh_out.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_h_res.gpu_addr);
                    mm_argtable_set_addr(at, 3, next_input_norm ? next_input_norm : lw.post_norm);
                    mm_argtable_set_addr(at, 4, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, cpa);
                    mm_enc_set_pipeline(ctx, p_moe_comb_norm);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else if (B <= MAX_DEC_B && ecfg.r6_moe_split_th >= 0) {
                // Move 37 R8: 3-Way Concurrent Wave MoE (B=17..192):
                //   c <= split_lo -> GEMV | split_lo < c <= split_hi -> BM=16 NAX | c > split_hi -> BM=64 8.5 KiB 3-TG NAX!
                const bool use_3way = ecfg.r8_moe_3way && (B > 64u) && (ecfg.r6_moe_split_th < 999);
                {
                    if (use_3way) {
                        struct Split3P { uint32_t R, topk, up_lo, dn_lo, up_hi, dn_hi, split_lo, split_hi; } sp{
                            B, c.top_k, c.moe_inter >> 3, H >> 4, c.moe_inter >> 5, H >> 6,
                            (uint32_t)ecfg.r6_moe_split_th, ecfg.r8_moe_split_hi
                        };
                        uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
                        mm_argtable_set_addr(at, 0, b_moe_idx.gpu_addr);
                        mm_argtable_set_addr(at, 1, b_moe_wts.gpu_addr);
                        mm_argtable_set_addr(at, 2, b_u_exp.gpu_addr);
                        mm_argtable_set_addr(at, 3, b_u_cnt.gpu_addr);
                        mm_argtable_set_addr(at, 4, b_u_rows.gpu_addr);
                        mm_argtable_set_addr(at, 5, b_u_slots.gpu_addr);
                        mm_argtable_set_addr(at, 6, b_u_scores.gpu_addr);
                        mm_argtable_set_addr(at, 7, b_u_num.gpu_addr);
                        mm_argtable_set_addr(at, 8, b_ind_up.gpu_addr);
                        mm_argtable_set_addr(at, 9, b_ind_dn.gpu_addr);
                        mm_argtable_set_addr(at, 10, b_hi_exp.gpu_addr);
                        mm_argtable_set_addr(at, 11, b_hi_m0.gpu_addr);
                        mm_argtable_set_addr(at, 12, b_hi_mc.gpu_addr);
                        mm_argtable_set_addr(at, 13, b_ind_hi_up.gpu_addr);
                        mm_argtable_set_addr(at, 14, b_ind_hi_dn.gpu_addr);
                        mm_argtable_set_addr(at, 15, spa);
                        mm_enc_set_pipeline(ctx, p_moe_dedup_split3_r8);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    } else {
                        struct SplitDdP { uint32_t R, topk, up_lo, dn_lo, up_hi, dn_hi, split_th; } sp{
                            B, c.top_k, c.moe_inter >> 3, H >> 4, c.moe_inter >> 5, H >> 6, (uint32_t)ecfg.r6_moe_split_th
                        };
                        uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
                        mm_argtable_set_addr(at, 0, b_moe_idx.gpu_addr);
                        mm_argtable_set_addr(at, 1, b_moe_wts.gpu_addr);
                        mm_argtable_set_addr(at, 2, b_u_exp.gpu_addr);
                        mm_argtable_set_addr(at, 3, b_u_cnt.gpu_addr);
                        mm_argtable_set_addr(at, 4, b_u_rows.gpu_addr);
                        mm_argtable_set_addr(at, 5, b_u_slots.gpu_addr);
                        mm_argtable_set_addr(at, 6, b_u_scores.gpu_addr);
                        mm_argtable_set_addr(at, 7, b_u_num.gpu_addr);
                        mm_argtable_set_addr(at, 8, b_ind_up.gpu_addr);
                        mm_argtable_set_addr(at, 9, b_ind_dn.gpu_addr);
                        mm_argtable_set_addr(at, 10, b_hi_exp.gpu_addr);
                        mm_argtable_set_addr(at, 11, b_hi_m0.gpu_addr);
                        mm_argtable_set_addr(at, 12, b_hi_mc.gpu_addr);
                        mm_argtable_set_addr(at, 13, b_ind_hi_up.gpu_addr);
                        mm_argtable_set_addr(at, 14, b_ind_hi_dn.gpu_addr);
                        mm_argtable_set_addr(at, 15, spa);
                        mm_enc_set_pipeline(ctx, p_moe_dedup_split_r6);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    }
                }
                disp_q4(b_moe_sh_act.gpu_addr, lw.shared_down, b_sh_out.gpu_addr, B, 1u, 0, at2);
                mm_enc_barrier(ctx);

                // Concurrent Up+SwiGLU wave: GEMV (at) || BM16 NAX (at2) || BM64 3-TG NAX (at3)!
                struct MdP { uint32_t R, H, N, topk; } mp{B, H, c.moe_inter, c.top_k};
                uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
                if (ecfg.r6_moe_split_th > 0) {
                    mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at, 7, b_u_exp.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_u_cnt.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_u_rows.gpu_addr);
                    mm_argtable_set_addr(at, 10, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at, 11, b_u_num.gpu_addr);
                    mm_argtable_set_addr(at, 12, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 13, mpa);
                    mm_enc_set_pipeline(ctx, p_moe_up_dedup_r6);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_up.gpu_addr, 128, 1, 1);
                }
                if (ecfg.r6_moe_split_th < 999) {
                    mm_argtable_set_addr(at2, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at2, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at2, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at2, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at2, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at2, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at2, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at2, 7, b_u_rows.gpu_addr);
                    mm_argtable_set_addr(at2, 8, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at2, 9, b_hi_exp.gpu_addr);
                    mm_argtable_set_addr(at2, 10, b_hi_m0.gpu_addr);
                    mm_argtable_set_addr(at2, 11, b_hi_mc.gpu_addr);
                    mm_argtable_set_addr(at2, 12, b_moe_act_dec.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_up_nax16_db_r6);
                    mm_enc_set_argtable(ctx, at2);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_hi_up.gpu_addr, 64, 1, 1);
                }
                if (use_3way) {
                    mm_argtable_set_addr(at3, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at3, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at3, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at3, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at3, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at3, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at3, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at3, 7, b_u_rows.gpu_addr);
                    mm_argtable_set_addr(at3, 8, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at3, 9, b_hi_exp.gpu_addr);
                    mm_argtable_set_addr(at3, 10, b_hi_m0.gpu_addr);
                    mm_argtable_set_addr(at3, 11, b_hi_mc.gpu_addr);
                    mm_argtable_set_addr(at3, 12, b_moe_act_dec.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_up_nax64_3tg_r8);
                    mm_enc_set_argtable(ctx, at3);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_hi_up.gpu_addr + 16ull, 128, 1, 1);
                }
                mm_enc_barrier(ctx);

                // Concurrent Down wave: GEMV (at) || BM16 NAX (at2) || BM64 3-TG NAX (at3)!
                if (ecfg.r6_moe_split_th > 0) {
                    mm_argtable_set_addr(at, 0, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at, 4, b_u_exp.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_u_cnt.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at, 7, b_u_scores.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_u_num.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 10, mpa);
                    mm_enc_set_pipeline(ctx, p_moe_dn_dedup_r6);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_dn.gpu_addr, 128, 1, 1);
                }
                if (ecfg.r6_moe_split_th < 999) {
                    mm_argtable_set_addr(at2, 0, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at2, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at2, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at2, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at2, 4, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at2, 5, b_u_scores.gpu_addr);
                    mm_argtable_set_addr(at2, 6, b_hi_exp.gpu_addr);
                    mm_argtable_set_addr(at2, 7, b_hi_m0.gpu_addr);
                    mm_argtable_set_addr(at2, 8, b_hi_mc.gpu_addr);
                    mm_argtable_set_addr(at2, 9, b_moe_yslot.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_dn_nax16_db_r6);
                    mm_enc_set_argtable(ctx, at2);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_hi_dn.gpu_addr, 64, 1, 1);
                }
                if (use_3way) {
                    mm_argtable_set_addr(at3, 0, b_moe_act_dec.gpu_addr);
                    mm_argtable_set_addr(at3, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at3, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at3, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at3, 4, b_u_slots.gpu_addr);
                    mm_argtable_set_addr(at3, 5, b_u_scores.gpu_addr);
                    mm_argtable_set_addr(at3, 6, b_hi_exp.gpu_addr);
                    mm_argtable_set_addr(at3, 7, b_hi_m0.gpu_addr);
                    mm_argtable_set_addr(at3, 8, b_hi_mc.gpu_addr);
                    mm_argtable_set_addr(at3, 9, b_moe_yslot.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_dn_nax64_3tg_r8);
                    mm_enc_set_argtable(ctx, at3);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_hi_dn.gpu_addr + 16ull, 128, 1, 1);
                }
                mm_enc_barrier(ctx);

                // Fused combine + shared + residual + next layer input_norm!
                {
                    struct CnP { uint32_t R, H, has_next; float eps; } cp{B, H, next_input_norm ? 1u : 0u, c.rms_norm_eps};
                    uint64_t cpa = mm_push_constants(ctx, &cp, sizeof(cp));
                    mm_argtable_set_addr(at, 0, b_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_sh_out.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_h_res.gpu_addr);
                    mm_argtable_set_addr(at, 3, next_input_norm ? next_input_norm : lw.post_norm);
                    mm_argtable_set_addr(at, 4, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 5, cpa);
                    mm_enc_set_pipeline(ctx, p_moe_comb_norm);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            } else {
                // Grouped NAX MoE Prefill (B > MAX_DEC_B)!
                bool use_r4_moe = ecfg.r4_moe;
                bool use_st = ecfg.moe_pf_stacked;
                uint32_t tile_m = (use_r4_moe || (use_st && B >= 1024u)) ? 128u : 64u;
                {
                    uint32_t up_nt = (use_r4_moe || use_st || ecfg.moe_pf_use_bn32) ? (c.moe_inter >> 5) : (c.moe_inter >> 6);
                    struct SpP { uint32_t R, topk, up_n, dn_n, tile_m; } p{B, c.top_k, up_nt, H >> 6, tile_m};
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_moe_idx.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_pf_sorted_tok.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_pf_inv_pos.gpu_addr);
                    mm_argtable_set_addr(at, 3, b_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_ind_up.gpu_addr);
                    mm_argtable_set_addr(at, 7, b_ind_dn.gpu_addr);
                    mm_argtable_set_addr(at, 8, pa);
                    mm_enc_set_pipeline(ctx, p_moe_pf_sort);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                }
                disp_q4(b_moe_sh_act.gpu_addr, lw.shared_down, b_sh_out.gpu_addr, B, 1u, 0, at2);
                mm_enc_barrier(ctx);

                if (use_r4_moe) {
                    // Direct-Gather BM=128 BK=128 NAX Gate+Up+SwiGLU (ZERO moe_pf_gather_x, ZERO TG epilogue!)
                    mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_gate.w);
                    mm_argtable_set_addr(at, 2, lw.sw_gate.s);
                    mm_argtable_set_addr(at, 3, lw.sw_gate.b);
                    mm_argtable_set_addr(at, 4, lw.sw_up.w);
                    mm_argtable_set_addr(at, 5, lw.sw_up.s);
                    mm_argtable_set_addr(at, 6, lw.sw_up.b);
                    mm_argtable_set_addr(at, 7, b_pf_sorted_tok.gpu_addr);
                    mm_argtable_set_addr(at, 8, b_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(at, 9, b_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(at, 10, b_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(at, 11, b_pf_act_packed.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_pf_up_seg128);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_up.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);

                    mm_argtable_set_addr(at, 0, b_pf_act_packed.gpu_addr);
                    mm_argtable_set_addr(at, 1, lw.sw_down.w);
                    mm_argtable_set_addr(at, 2, lw.sw_down.s);
                    mm_argtable_set_addr(at, 3, lw.sw_down.b);
                    mm_argtable_set_addr(at, 4, b_pf_tile_exp.gpu_addr);
                    mm_argtable_set_addr(at, 5, b_pf_tile_m0.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_pf_tile_mc.gpu_addr);
                    mm_argtable_set_addr(at, 7, b_pf_y_packed.gpu_addr);
                    mm_enc_set_pipeline(ctx, p_moe_pf_dn_seg128);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg_indirect(ctx, b_ind_dn.gpu_addr, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    // Legacy R3 path (for A/B controls)
                    {
                        struct Gp { uint32_t H; } p{H};
                        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                        mm_argtable_set_addr(at, 0, b_x_norm.gpu_addr);
                        mm_argtable_set_addr(at, 1, b_pf_sorted_tok.gpu_addr);
                        mm_argtable_set_addr(at, 2, b_pf_x_packed.gpu_addr);
                        mm_argtable_set_addr(at, 3, pa);
                        mm_enc_set_pipeline(ctx, p_moe_pf_gather);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, B * c.top_k, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    {
                        mm_argtable_set_addr(at, 0, b_pf_x_packed.gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.sw_gate.w);
                        mm_argtable_set_addr(at, 2, lw.sw_gate.s);
                        mm_argtable_set_addr(at, 3, lw.sw_gate.b);
                        mm_argtable_set_addr(at, 4, lw.sw_up.w);
                        mm_argtable_set_addr(at, 5, lw.sw_up.s);
                        mm_argtable_set_addr(at, 6, lw.sw_up.b);
                        mm_argtable_set_addr(at, 7, b_pf_tile_exp.gpu_addr);
                        mm_argtable_set_addr(at, 8, b_pf_tile_m0.gpu_addr);
                        mm_argtable_set_addr(at, 9, b_pf_tile_mc.gpu_addr);
                        mm_argtable_set_addr(at, 10, b_pf_act_packed.gpu_addr);
                        mm_enc_set_pipeline(ctx, use_st ? p_moe_pf_up_stacked : (ecfg.moe_pf_use_bn32 ? p_moe_pf_up_bn32 : p_moe_pf_up));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, b_ind_up.gpu_addr, use_st ? 256 : 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    {
                        mm_argtable_set_addr(at, 0, b_pf_act_packed.gpu_addr);
                        mm_argtable_set_addr(at, 1, lw.sw_down.w);
                        mm_argtable_set_addr(at, 2, lw.sw_down.s);
                        mm_argtable_set_addr(at, 3, lw.sw_down.b);
                        mm_argtable_set_addr(at, 4, b_pf_tile_exp.gpu_addr);
                        mm_argtable_set_addr(at, 5, b_pf_tile_m0.gpu_addr);
                        mm_argtable_set_addr(at, 6, b_pf_tile_mc.gpu_addr);
                        mm_argtable_set_addr(at, 7, b_pf_y_packed.gpu_addr);
                        mm_enc_set_pipeline(ctx, use_st ? p_moe_pf_dn_m128 : p_moe_pf_dn);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, b_ind_dn.gpu_addr, use_st ? 256 : 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }
                // Combine + shared + residual + next layer input_norm
                {
                    struct CnP { uint32_t R, H, has_next; float eps; } cp{B, H, next_input_norm ? 1u : 0u, c.rms_norm_eps};
                    uint64_t cpa = mm_push_constants(ctx, &cp, sizeof(cp));
                    mm_argtable_set_addr(at, 0, b_pf_y_packed.gpu_addr);
                    mm_argtable_set_addr(at, 1, b_pf_inv_pos.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_moe_wts.gpu_addr);
                    mm_argtable_set_addr(at, 3, b_sh_out.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_h_res.gpu_addr);
                    mm_argtable_set_addr(at, 5, next_input_norm ? next_input_norm : lw.post_norm);
                    mm_argtable_set_addr(at, 6, b_x_norm.gpu_addr);
                    mm_argtable_set_addr(at, 7, cpa);
                    mm_enc_set_pipeline(ctx, p_moe_pf_comb);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }
            }
        }
    }

    void disp_argmax(uint64_t logits_addr, uint32_t B, uint32_t V) {
        uint32_t blocks = 256u;
        struct AmP { uint32_t B, V, blocks; } p{B, V, blocks};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, logits_addr);
        mm_argtable_set_addr(at, 1, b_am_val.gpu_addr);
        mm_argtable_set_addr(at, 2, b_am_idx.gpu_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_pipeline(ctx, p_argmax1);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, blocks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx);

        mm_argtable_set_addr(at, 0, b_am_val.gpu_addr);
        mm_argtable_set_addr(at, 1, b_am_idx.gpu_addr);
        mm_argtable_set_addr(at, 2, b_am_out.gpu_addr);
        mm_argtable_set_addr(at, 3, pa);
        mm_enc_set_pipeline(ctx, p_argmax2);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx);
    }

    // Single-pass GPU argmax + exact softmax p_max (zero extra DRAM reads!)
    void disp_argmax_prob(uint64_t logits_addr, uint32_t B, uint32_t V) {
        uint32_t blocks = 256u;
        struct AmP { uint32_t B, V, blocks; } p{B, V, blocks};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, logits_addr);
        mm_argtable_set_addr(at, 1, b_am_val.gpu_addr);
        mm_argtable_set_addr(at, 2, b_am_idx.gpu_addr);
        mm_argtable_set_addr(at, 3, b_am_sum.gpu_addr);
        mm_argtable_set_addr(at, 4, pa);
        mm_enc_set_pipeline(ctx, p_argmax_prob1);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, blocks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx);

        mm_argtable_set_addr(at, 0, b_am_val.gpu_addr);
        mm_argtable_set_addr(at, 1, b_am_idx.gpu_addr);
        mm_argtable_set_addr(at, 2, b_am_sum.gpu_addr);
        mm_argtable_set_addr(at, 3, b_am_out.gpu_addr);
        mm_argtable_set_addr(at, 4, b_am_prob.gpu_addr);
        mm_argtable_set_addr(at, 5, b_am_max.gpu_addr);
        mm_argtable_set_addr(at, 6, pa);
        mm_enc_set_pipeline(ctx, p_argmax_prob2);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx);
    }

    // Fast GPU sparse candidate extraction for T>0 (after disp_argmax_prob populates b_am_max!)
    void disp_extract_cand(uint64_t logits_addr, uint32_t B, uint32_t V) {
        struct ExP { uint32_t B, V, max_cand; } p{B, V, MAX_CAND};
        uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
        mm_argtable_set_addr(at, 0, logits_addr);
        mm_argtable_set_addr(at, 1, b_am_max.gpu_addr);
        mm_argtable_set_addr(at, 2, b_cand_cut.gpu_addr);
        mm_argtable_set_addr(at, 3, b_cand_val.gpu_addr);
        mm_argtable_set_addr(at, 4, b_cand_idx.gpu_addr);
        mm_argtable_set_addr(at, 5, b_cand_cnt.gpu_addr);
        mm_argtable_set_addr(at, 6, pa);
        mm_enc_set_pipeline(ctx, p_extract_cand);
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx);
    }

    inline void build_dist_from_gpu_row(uint32_t row, const SampleParams& sp, SparseDist& out) {
        const auto& c = weights.cfg;
        uint32_t cnt = ((const uint32_t*)b_cand_cnt.cpu_ptr)[row];
        float mx = ((const float*)b_am_max.cpu_ptr)[row];
        const float* cv = (const float*)b_cand_val.cpu_ptr + (size_t)row * MAX_CAND;
        const int32_t* ci = (const int32_t*)b_cand_idx.cpu_ptr + (size_t)row * MAX_CAND;
        if (!build_filtered_dist_from_cands(cv, ci, cnt, MAX_CAND, mx, sp, out, sample_scratch)) {
            const float* lg = (const float*)b_logits.cpu_ptr + (size_t)row * c.vocab_size;
            build_filtered_dist(lg, c.vocab_size, sp, out, sample_scratch);
        }
    }

    // Core 78-layer forward across Bank 0 (0..37) -> Bank 1 (38..77 + final_norm + optional lm_head)
    // logits_mode: 0 = none, 1 = last row only (into b_logits[0]), 2 = all B rows (requires B <= MAX_DEC_B)
    // extract_cands: if true (for T>0), runs disp_argmax_prob + disp_extract_cand on GPU!
    bool forward_main(uint32_t B, const int32_t* tok_ids, const uint32_t* pos_ids, const uint32_t* slot_ids,
                      int logits_mode, bool compute_argmax = true, bool extract_cands = false, uint32_t gather_n = 0u) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        memcpy(b_tok_ids.cpu_ptr, tok_ids, B * sizeof(int32_t));
        memcpy(b_pos_ids.cpu_ptr, pos_ids, B * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, slot_ids, B * sizeof(uint32_t));
        uint32_t max_pos = 0;
        uint32_t single_slot = (B > 0u) ? slot_ids[0] : 0xFFFFFFFFu;
        for (uint32_t i = 0; i < B; ++i) {
            if (pos_ids[i] > max_pos) max_pos = pos_ids[i];
            if (slot_ids[i] != single_slot) single_slot = 0xFFFFFFFFu;
        }

        // --- Bank 0: embed + layers 0..bank_split_layer-1 ---
        mm_cmd_set_bank(ctx, 0);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);

        {
            struct EmbP { uint32_t B, H; } p{B, H};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_tok_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
            mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
            mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
            mm_argtable_set_addr(at, 4, b_h_res.gpu_addr);
            mm_argtable_set_addr(at, 5, pa);
            mm_enc_set_pipeline(ctx, p_embed);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        for (int l = 0; l < c.bank_split_layer; ++l) {
            bool already = (l > 0);
            // Do NOT fuse next_input_norm across bank boundary (Bank 0 cannot read Bank 1 weights!)
            uint64_t next_nw = (l + 1 < c.bank_split_layer) ? weights.layers[l + 1].input_norm : 0ull;
            encode_layer(weights.layers[l], B, max_pos, already, next_nw, single_slot);
        }

        // Handoff Bank 0 -> Bank 1 (skipped completely if single-bank mode!)
        MMCommitTiming t_b0{}, t_b1{};
        MMCommitTiming* pt0 = ecfg.profile ? &t_b0 : nullptr;
        MMCommitTiming* pt1 = ecfg.profile ? &t_b1 : nullptr;
        bool has_b1 = (c.bank_split_layer < (int)c.num_layers);
        if (has_b1) {
            if (ecfg.sync_bank || ecfg.profile) {
                mm_enc_end(ctx);
                if (mm_cmd_submit_and_wait(ctx, pt0) != 0) return false;
                mm_cmd_set_bank(ctx, 1);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
            } else {
                if (mm_cmd_chain_bank(ctx, 1) != 0) return false;
            }
        }

        // --- Bank 1 (or same Bank 0 in single-bank mode): layers bank_split_layer..77 + final_norm + lm_head ---
        for (int l = c.bank_split_layer; l < (int)c.num_layers; ++l) {
            bool already = (l > c.bank_split_layer);
            uint64_t next_nw = (l + 1 < (int)c.num_layers) ? weights.layers[l + 1].input_norm : 0ull;
            encode_layer(weights.layers[l], B, max_pos, already, next_nw, single_slot);
        }

        // Always compute post-final-norm b_h_norm for all B rows (needed for lm_head AND MTP hnorm!)
        disp_rms(b_h_res.gpu_addr, weights.final_norm, b_h_norm.gpu_addr, B, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);

        if (logits_mode == 1) {
            uint64_t last_h = b_h_norm.gpu_addr + (uint64_t)(B - 1u) * H * 2ull;
            disp_q4(last_h, weights.lm_head, b_logits.gpu_addr, 1u, /*flags=F32*/0u);
            mm_enc_barrier(ctx);
            if (extract_cands) {
                disp_argmax_prob(b_logits.gpu_addr, 1u, c.vocab_size);
                disp_extract_cand(b_logits.gpu_addr, 1u, c.vocab_size);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, 1u, c.vocab_size);
            }
        } else if (logits_mode == 2) {
            disp_q4(b_h_norm.gpu_addr, weights.lm_head, b_logits.gpu_addr, B, /*flags=F32*/0u);
            mm_enc_barrier(ctx);
            if (extract_cands) {
                disp_argmax_prob(b_logits.gpu_addr, B, c.vocab_size);
                disp_extract_cand(b_logits.gpu_addr, B, c.vocab_size);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, B, c.vocab_size);
            }
        } else if (logits_mode == 3 && gather_n > 0u) {
            struct GrP { uint32_t N, H; } gp{gather_n, H};
            uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
            mm_argtable_set_addr(at, 0, b_h_norm.gpu_addr);
            mm_argtable_set_addr(at, 1, b_gather_idx.gpu_addr);
            mm_argtable_set_addr(at, 2, b_x_norm.gpu_addr);
            mm_argtable_set_addr(at, 3, pa);
            mm_enc_set_pipeline(ctx, p_gather_rows);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, gather_n, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
            disp_q4(b_x_norm.gpu_addr, weights.lm_head, b_logits.gpu_addr, gather_n, /*flags=F32*/0u);
            mm_enc_barrier(ctx);
            if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, gather_n, c.vocab_size);
            }
        }

        mm_enc_end(ctx);
        bool ok = (mm_cmd_submit_and_wait(ctx, pt1) == 0);
        if (ecfg.profile && ok) {
            double g0 = (t_b0.gpu_end_ns - t_b0.gpu_start_ns) / 1e6;
            double w0 = t_b0.wall_ns / 1e6;
            double s0 = t_b0.submit_ns / 1e6;
            double g1 = (t_b1.gpu_end_ns - t_b1.gpu_start_ns) / 1e6;
            double w1 = t_b1.wall_ns / 1e6;
            double s1 = t_b1.submit_ns / 1e6;
            fprintf(stderr, "  [prof main B=%u max_pos=%u] B0: gpu=%.2fms sub=%.2fms wall=%.2fms | B1: gpu=%.2fms sub=%.2fms wall=%.2fms | TOT: gpu=%.2fms wall=%.2fms\n",
                    B, max_pos, g0, s0, w0, g1, s1, w1, g0 + g1, w0 + w1);
        }
        return ok;
    }

    // Encode 78-layer main body inside an already-open Bank-0 command encoder (supports single-bank AND 3-bank GPU event chaining!)
    void encode_main_body_single_bank(uint32_t B, uint32_t max_pos, int logits_mode, bool compute_argmax, bool extract_cands = false) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        {
            struct EmbP { uint32_t B, H; } p{B, H};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_tok_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
            mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
            mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
            mm_argtable_set_addr(at, 4, b_h_res.gpu_addr);
            mm_argtable_set_addr(at, 5, pa);
            mm_enc_set_pipeline(ctx, p_embed);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        for (int l = 0; l < c.bank_split_layer; ++l) {
            bool already = (l > 0);
            uint64_t next_nw = (l + 1 < c.bank_split_layer) ? weights.layers[l + 1].input_norm : 0ull;
            encode_layer(weights.layers[l], B, max_pos, already, next_nw);
        }
        if (c.bank_split_layer < (int)c.num_layers) {
            mm_cmd_chain_bank(ctx, 1);
        }
        for (int l = c.bank_split_layer; l < (int)c.num_layers; ++l) {
            bool already = (l > c.bank_split_layer);
            uint64_t next_nw = (l + 1 < (int)c.num_layers) ? weights.layers[l + 1].input_norm : 0ull;
            encode_layer(weights.layers[l], B, max_pos, already, next_nw);
        }
        disp_rms(b_h_res.gpu_addr, weights.final_norm, b_h_norm.gpu_addr, B, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);
        if (logits_mode == 1) {
            uint64_t last_h = b_h_norm.gpu_addr + (uint64_t)(B - 1u) * H * 2ull;
            disp_q4(last_h, weights.lm_head, b_logits.gpu_addr, 1u, /*flags=F32*/0u);
            mm_enc_barrier(ctx);
            if (extract_cands) {
                disp_argmax_prob(b_logits.gpu_addr, 1u, c.vocab_size);
                disp_extract_cand(b_logits.gpu_addr, 1u, c.vocab_size);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, 1u, c.vocab_size);
            }
        } else if (logits_mode == 2) {
            disp_q4(b_h_norm.gpu_addr, weights.lm_head, b_logits.gpu_addr, B, /*flags=F32*/0u);
            mm_enc_barrier(ctx);
            if (extract_cands) {
                disp_argmax_prob(b_logits.gpu_addr, B, c.vocab_size);
                disp_extract_cand(b_logits.gpu_addr, B, c.vocab_size);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, B, c.vocab_size);
            }
        }
    }

    // Encode MTP layer body inside an already-open command encoder (reads b_tok_ids/b_pos_ids/b_slot_ids!)
    // prob_mode: 0 = plain argmax (if compute_argmax), 1 = argmax_prob, 2 = argmax_prob + extract_cand
    void encode_mtp_body(uint32_t B, uint32_t max_pos, uint64_t h_src_addr,
                         int logits_mode, bool use_draft, bool compute_argmax, int prob_mode = 0) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        {
            struct MtpP { uint32_t R, H; float eps; } p{B, H, c.rms_norm_eps};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_tok_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
            mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
            mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
            mm_argtable_set_addr(at, 4, h_src_addr);
            mm_argtable_set_addr(at, 5, weights.mtp_enorm);
            mm_argtable_set_addr(at, 6, weights.mtp_hnorm);
            mm_argtable_set_addr(at, 7, b_mtp_eh.gpu_addr);
            mm_argtable_set_addr(at, 8, pa);
            mm_enc_set_pipeline(ctx, p_mtp_prep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        disp_q4(b_mtp_eh.gpu_addr, weights.mtp_eh_proj, b_h_res.gpu_addr, B, 1u);
        mm_enc_barrier(ctx);
        encode_layer(weights.mtp_layer, B, max_pos, /*already_normed=*/false, 0ull);
        disp_rms(b_h_res.gpu_addr, weights.mtp_norm, b_h_norm.gpu_addr, B, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);
        const Q4Mat& head = (use_draft && weights.draft_head_rows > 0) ? weights.draft_lm_head : weights.lm_head;
        if (logits_mode == 1) {
            uint64_t last_h = b_h_norm.gpu_addr + (uint64_t)(B - 1u) * H * 2ull;
            disp_q4(last_h, head, b_logits.gpu_addr, 1u, 0u);
            mm_enc_barrier(ctx);
            if (prob_mode == 2) {
                disp_argmax_prob(b_logits.gpu_addr, 1u, head.N);
                disp_extract_cand(b_logits.gpu_addr, 1u, head.N);
            } else if (prob_mode == 1) {
                disp_argmax_prob(b_logits.gpu_addr, 1u, head.N);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, 1u, head.N);
            }
        } else if (logits_mode == 2) {
            disp_q4(b_h_norm.gpu_addr, head, b_logits.gpu_addr, B, 0u);
            mm_enc_barrier(ctx);
            if (prob_mode == 2) {
                disp_argmax_prob(b_logits.gpu_addr, B, head.N);
                disp_extract_cand(b_logits.gpu_addr, B, head.N);
            } else if (prob_mode == 1) {
                disp_argmax_prob(b_logits.gpu_addr, B, head.N);
            } else if (compute_argmax) {
                disp_argmax(b_logits.gpu_addr, B, head.N);
            }
        }
    }

    // Move 37 R3: Zero-Waste KV-Only MTP Prompt Priming (~15x faster, 100% bit-exact!)
    // Populates kv_layers[78] and idx_layers[21] without running unused Q/SDPA/Unembed/O/256E-MoE!
    bool forward_mtp_kv_only(uint32_t B, const int32_t* tok_ids, const uint32_t* pos_ids, const uint32_t* slot_ids,
                             uint64_t h_src_addr) {
        if (!weights.has_mtp || B == 0) return false;
        const auto& c = weights.cfg;
        const auto& lw = weights.mtp_layer;
        uint32_t H = c.hidden_size;
        uint32_t kv_stride = ecfg.max_ctx * 576u;
        uint32_t idx_stride = ecfg.max_ctx * 128u;
        uint64_t kv_addr = kv_ptrs_addr(lw.layer_idx);
        uint64_t idx_addr = (lw.indexer_slot >= 0) ? idx_ptrs_addr((uint32_t)lw.indexer_slot) : kv_addr;

        memcpy(b_tok_ids.cpu_ptr, tok_ids, B * sizeof(int32_t));
        memcpy(b_pos_ids.cpu_ptr, pos_ids, B * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, slot_ids, B * sizeof(uint32_t));

        mm_cmd_set_bank(ctx, lw.bank);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        {
            struct MtpP { uint32_t R, H; float eps; } p{B, H, c.rms_norm_eps};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_tok_ids.gpu_addr);
            mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
            mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
            mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
            mm_argtable_set_addr(at, 4, h_src_addr);
            mm_argtable_set_addr(at, 5, weights.mtp_enorm);
            mm_argtable_set_addr(at, 6, weights.mtp_hnorm);
            mm_argtable_set_addr(at, 7, b_mtp_eh.gpu_addr);
            mm_argtable_set_addr(at, 8, pa);
            mm_enc_set_pipeline(ctx, p_mtp_prep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        disp_q4(b_mtp_eh.gpu_addr, weights.mtp_eh_proj, b_h_res.gpu_addr, B, 1u);
        mm_enc_barrier(ctx);
        disp_rms(b_h_res.gpu_addr, lw.input_norm, b_x_norm.gpu_addr, B, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);
        disp_q4(b_x_norm.gpu_addr, lw.x_proj, b_x_proj.gpu_addr, B, 1u);
        mm_enc_barrier(ctx);
        {
            struct MlaPrepP {
                uint32_t B, x_stride, kv_stride, idx_stride, has_indexer;
                float mla_eps;
            } p{B, lw.x_proj.N, kv_stride, idx_stride, lw.has_indexer ? 1u : 0u, c.mla_eps};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_x_proj.gpu_addr);
            mm_argtable_set_addr(at, 1, lw.q_a_norm);
            mm_argtable_set_addr(at, 2, lw.kv_a_norm);
            mm_argtable_set_addr(at, 3, lw.has_indexer ? lw.idx_k_norm_w : lw.q_a_norm);
            mm_argtable_set_addr(at, 4, lw.has_indexer ? lw.idx_k_norm_b : lw.q_a_norm);
            mm_argtable_set_addr(at, 5, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 6, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 7, b_slot_ids.gpu_addr);
            mm_argtable_set_addr(at, 8, b_qr.gpu_addr);
            mm_argtable_set_addr(at, 9, kv_addr);
            mm_argtable_set_addr(at, 10, idx_addr);
            mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_pipeline(ctx, p_mla_prep);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        return (mm_cmd_submit_and_wait(ctx, nullptr) == 0);
    }

    // Run MTP layer strictly on Bank 2 (~6.3 GiB) or Bank 0 (single-bank mode)
    bool forward_mtp(uint32_t B, const int32_t* tok_ids, const uint32_t* pos_ids, const uint32_t* slot_ids,
                     uint64_t h_src_addr, int logits_mode, bool use_draft, bool compute_argmax = true, int prob_mode = 0) {
        if (!weights.has_mtp || B == 0) return false;
        memcpy(b_tok_ids.cpu_ptr, tok_ids, B * sizeof(int32_t));
        memcpy(b_pos_ids.cpu_ptr, pos_ids, B * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, slot_ids, B * sizeof(uint32_t));
        uint32_t max_pos = 0;
        for (uint32_t i = 0; i < B; ++i) if (pos_ids[i] > max_pos) max_pos = pos_ids[i];

        mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        encode_mtp_body(B, max_pos, h_src_addr, logits_mode, use_draft, compute_argmax, prob_mode);
        mm_enc_end(ctx);
        MMCommitTiming t_b2{};
        bool ok = (mm_cmd_submit_and_wait(ctx, ecfg.profile ? &t_b2 : nullptr) == 0);
        if (ecfg.profile && ok) {
            double g2 = (t_b2.gpu_end_ns - t_b2.gpu_start_ns) / 1e6;
            double w2 = t_b2.wall_ns / 1e6;
            double s2 = t_b2.submit_ns / 1e6;
            fprintf(stderr, "  [prof mtp  B=%u lm=%d dr=%d] B2: gpu=%.2fms sub=%.2fms wall=%.2fms\n",
                    B, logits_mode, use_draft ? 1 : 0, g2, s2, w2);
        }
        return ok;
    }

    // --- Move 37 R3: Single-CB GPU DMA Prefix Cache Save / Restore (~2ms for 16K vs ~45ms CPU memcpy!) ---

    void restore_prefix_to_slot(uint32_t slot, const GpuPrefixSlot& pe, uint32_t copy_tok, uint32_t copy_mtp,
                                const std::vector<uint8_t>* copy_h_src) {
        ensure_slot_kv(slot, copy_tok + 512u);
        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        size_t kv_copy = (size_t)copy_tok * 576ull * 2ull;
        size_t idx_copy = (size_t)copy_tok * 128ull * 2ull;
        MMBuffer* pool = prefix_cache.pool_buf();
        if (!pool) return;

        mm_cmd_set_bank(ctx, 0);
        if (prefix_save_ticket != 0) {
            mm_cmd_queue_wait_event(ctx, prefix_save_ticket);
            prefix_save_ticket = 0;
        }
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t l = 0; l < n_kv; ++l) {
            size_t len = (l == c.num_layers) ? ((size_t)copy_mtp * 576ull * 2ull) : kv_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    pool, pe.kv_base_off + (size_t)l * prefix_cache.kv_layer_stride(),
                    kv_pool_kv[l].buf, kv_slot_offset(l, slot), len);
            }
        }
        for (uint32_t l = 0; l < n_idx; ++l) {
            size_t len = (l == c.num_full_indexers) ? ((size_t)copy_mtp * 128ull * 2ull) : idx_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    pool, pe.idx_base_off + (size_t)l * prefix_cache.idx_layer_stride(),
                    kv_pool_idx[l].buf, idx_slot_offset(l, slot), len);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        if (copy_h_src && copy_h_src->size() == (size_t)c.hidden_size * 2ull) {
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * c.hidden_size * 2ull,
                   copy_h_src->data(), copy_h_src->size());
        }
    }

    void save_prefix_from_slot(uint32_t slot, const int32_t* tokens, uint32_t n_tok, uint32_t n_mtp, bool async_event = true) {
        if (!ecfg.enable_prefix_cache || n_tok < 32 || n_tok > prefix_cache.max_tok()) return;
        if (kv_slots[slot].unit_start == UINT32_MAX) return;
        if (!prefix_cache.ensure_allocated(ctx)) return;
        if (prefix_save_ticket != 0) {
            mm_cmd_wait_event(ctx, prefix_save_ticket);
            prefix_save_ticket = 0;
        }
        GpuPrefixSlot* pe = prefix_cache.acquire_slot(tokens, n_tok);
        if (!pe) return;

        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        size_t kv_copy = (size_t)n_tok * 576ull * 2ull;
        size_t idx_copy = (size_t)n_tok * 128ull * 2ull;
        MMBuffer* pool = prefix_cache.pool_buf();

        mm_cmd_set_bank(ctx, 0);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t l = 0; l < n_kv; ++l) {
            size_t len = (l == c.num_layers) ? ((size_t)n_mtp * 576ull * 2ull) : kv_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    kv_pool_kv[l].buf, kv_slot_offset(l, slot),
                    pool, pe->kv_base_off + (size_t)l * prefix_cache.kv_layer_stride(), len);
            }
        }
        for (uint32_t l = 0; l < n_idx; ++l) {
            size_t len = (l == c.num_full_indexers) ? ((size_t)n_mtp * 128ull * 2ull) : idx_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    kv_pool_idx[l].buf, idx_slot_offset(l, slot),
                    pool, pe->idx_base_off + (size_t)l * prefix_cache.idx_layer_stride(), len);
            }
        }
        mm_enc_end(ctx);
        if (async_event) {
            prefix_save_ticket = mm_cmd_submit_event(ctx);
        } else {
            mm_cmd_submit_and_wait(ctx, nullptr);
        }

        pe->tokens.assign(tokens, tokens + n_tok);
        pe->n_tok = n_tok;
        pe->n_mtp = n_mtp;
        const auto& st = streams[slot];
        pe->exact_first_tok = (st.exact_prompt_len == n_tok && st.exact_mtp_primed) ? st.exact_first_tok : -1;
        if (st.exact_prompt_len == n_tok && st.exact_last_h.size() == (size_t)c.hidden_size * 2ull) {
            pe->last_h = st.exact_last_h;
        } else {
            pe->last_h.resize((size_t)c.hidden_size * 2ull);
            memcpy(pe->last_h.data(), (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * c.hidden_size * 2ull, pe->last_h.size());
        }
        if (st.saved_prefix_len + 1u == n_tok && st.saved_prefix_h.size() == (size_t)c.hidden_size * 2ull) {
            pe->penult_h = st.saved_prefix_h;
        } else {
            pe->penult_h.clear();
        }
        pe->valid = true;
    }

    // --- High-level Prefill + Decode API ---

    int32_t sample_from_logits(const float* logits, StreamState& st) {
        const auto& c = weights.cfg;
        if (st.sp.temperature <= 1e-6f) {
            int32_t best = 0; float bv = -1e30f;
            for (uint32_t i = 0; i < c.vocab_size; ++i) {
                if (logits[i] > bv) { bv = logits[i]; best = (int32_t)i; }
            }
            return best;
        }
        SparseDist d;
        build_filtered_dist(logits, c.vocab_size, st.sp, d, sample_scratch);
        return d.sample(st.rng);
    }

    // Prefill prompt into `slot`, returning first sampled token (and leaving slot_last_h ready for MTP!)
    int32_t prefill(uint32_t slot, const int32_t* prompt_ids, uint32_t prompt_len,
                    const SampleParams& sp = SampleParams{}, uint32_t* out_cached_toks = nullptr) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        auto& st = streams[slot];

        // Move 37 R8: Deferred Post-TTFT Zero-Cost Exact-Repeat Cache (<3ms warm TTFT, 0 GPU forward!)
        bool want_full_exact = ecfg.enable_prefix_cache && ecfg.r8_exact_cache && (sp.temperature <= 1e-6f) && (prompt_len >= 64u);
        uint32_t live_m = ecfg.enable_prefix_cache ? live_prefix_match_len(slot, prompt_ids, prompt_len, want_full_exact) : 0u;
        bool live_full = want_full_exact && (live_m == prompt_len);
        uint32_t cache_m = 0u;
        const GpuPrefixSlot* pe = (ecfg.enable_prefix_cache && prompt_len >= 2u)
            ? prefix_cache.match(prompt_ids, prompt_len, cache_m, want_full_exact) : nullptr;
        bool cache_full = want_full_exact && (pe != nullptr) && (cache_m == prompt_len) && (pe->n_tok == prompt_len) &&
                          (pe->exact_first_tok >= 0) && (pe->last_h.size() == (size_t)H * 2ull);

        if (live_full || cache_full) {
            int32_t cached_tok = -1;
            if (live_full) {
                ensure_slot_kv(slot, prompt_len + 512u, /*allow_shrink=*/false);
                cached_tok = st.exact_first_tok;
                memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull,
                       st.exact_last_h.data(), (size_t)H * 2ull);
            } else {
                ensure_slot_kv(slot, prompt_len + 512u, /*allow_shrink=*/true);
                restore_prefix_to_slot(slot, *pe, prompt_len, pe->n_mtp, &pe->last_h);
                cached_tok = pe->exact_first_tok;
                st.exact_prompt_len = prompt_len;
                st.exact_first_tok = cached_tok;
                st.exact_mtp_primed = true;
                st.exact_last_h = pe->last_h;
                if (!pe->penult_h.empty()) {
                    st.saved_prefix_len = prompt_len - 1u;
                    st.saved_prefix_h = pe->penult_h;
                }
            }
            st.active = true;
            st.pos = prompt_len;
            st.mtp_pos = prompt_len - 1u;
            st.has_last_h = true;
            st.acc_num = 1.8f; st.conf_den = 2.0f; st.cal = 0.90f; st.acc_ema = 0.78f;
            st.pending_prefix_save_len = 0; st.pending_mtp_cur = 0; st.pending_mtp_chunk = 0;
            st.sp = sp;
            st.rng = SplitMix64(sp.seed);
            st.tokens.assign(prompt_ids, prompt_ids + prompt_len);
            st.pld.reset(prompt_ids, prompt_len);
            st.last_tok = cached_tok;
            st.tokens.push_back(cached_tok);
            st.pld.push(cached_tok);
            st.mtp_pend_n = 1;
            st.mtp_pend_toks[0] = cached_tok;
            st.mtp_pend_pos[0] = prompt_len - 1u;
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * H * 2ull,
                   (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, (size_t)H * 2ull);
            stats.prefix_hits++;
            stats.prefix_saved_toks += prompt_len;
            if (out_cached_toks) *out_cached_toks = prompt_len;
            return cached_tok;
        }

        // Move 37 R7: Check Zero-Copy Live-Slot Direct Reuse BEFORE clearing st.tokens or resizing slot!
        bool live_exact = (live_m >= 64u && live_m == prompt_len - 1u &&
                           st.saved_prefix_len == live_m && st.saved_prefix_h.size() == (size_t)H * 2ull);
        bool cache_penult = (pe != nullptr && cache_m >= 64u && cache_m + 1u == pe->n_tok &&
                             pe->penult_h.size() == (size_t)H * 2ull);
        bool cache_exact = (pe != nullptr && (cache_m == pe->n_tok || cache_penult));

        uint32_t matched = 0u;
        bool use_live = false;
        if (live_exact && live_m >= cache_m) {
            use_live = true;
        } else if (live_m >= 64u && (live_m > cache_m || (live_m == cache_m && !cache_exact))) {
            use_live = true;
        }

        if (use_live) {
            uint32_t keep_pos = live_exact ? live_m : (live_m - 1u);
            uint32_t keep_mtp = live_exact ? (live_m > 0u ? live_m - 1u : 0u) : keep_pos;
            st.pos = keep_pos;
            st.mtp_pos = keep_mtp;
            ensure_slot_kv(slot, prompt_len + 512u, /*allow_shrink=*/false);
            st.active = true;
            matched = keep_pos;
            st.has_last_h = live_exact;
            if (live_exact) {
                memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull,
                       st.saved_prefix_h.data(), (size_t)H * 2ull);
            }
            stats.prefix_hits++;
            stats.prefix_saved_toks += matched;
        } else {
            ensure_slot_kv(slot, prompt_len + 512u, /*allow_shrink=*/true);
            st.active = true;
            st.pos = 0u;
            st.mtp_pos = 0u;
            st.has_last_h = false;
            if (pe != nullptr && cache_m >= 64u) {
                uint32_t use_m = cache_exact ? cache_m : (cache_m - 1u);
                uint32_t use_mtp = cache_exact ? std::min<uint32_t>(pe->n_mtp, (use_m > 0u ? use_m - 1u : 0u))
                                               : std::min<uint32_t>(pe->n_mtp, use_m);
                const std::vector<uint8_t>* hptr = nullptr;
                if (cache_penult) hptr = &pe->penult_h;
                else if (cache_m == pe->n_tok) hptr = &pe->last_h;
                restore_prefix_to_slot(slot, *pe, use_m, use_mtp, hptr);
                st.pos = use_m;
                st.mtp_pos = use_mtp;
                st.has_last_h = (hptr != nullptr && use_m > 0u);
                matched = use_m;
                stats.prefix_hits++;
                stats.prefix_saved_toks += matched;
            }
        }

        st.acc_num = 1.8f;
        st.conf_den = 2.0f;
        st.cal = 0.90f;
        st.acc_ema = 0.78f;
        st.pending_prefix_save_len = 0;
        st.pending_mtp_cur = 0;
        st.pending_mtp_chunk = 0;
        st.sp = sp;
        st.rng = SplitMix64(sp.seed);
        st.tokens.assign(prompt_ids, prompt_ids + prompt_len);
        st.pld.reset(prompt_ids, prompt_len);
        if (out_cached_toks) *out_cached_toks = matched;

        // Chunked prefill from st.pos .. prompt_len - 1
        std::vector<uint32_t> pos_v(ecfg.max_batch);
        std::vector<uint32_t> slot_v(ecfg.max_batch, slot);
        // Temporary host buffer to hold previous chunk's last h_norm for seamless MTP boundary sync
        std::vector<uint8_t> prev_h((size_t)H * 2ull);
        bool have_prev_h = st.has_last_h;
        if (have_prev_h) {
            memcpy(prev_h.data(), (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, prev_h.size());
        }

        uint32_t cur = st.pos;
        while (cur < prompt_len) {
            uint32_t rem_pf = prompt_len - cur;
            uint32_t chunk = (rem_pf <= ecfg.max_batch) ? rem_pf : ((rem_pf + ((rem_pf + ecfg.max_batch - 1u) / ecfg.max_batch) - 1u) / ((rem_pf + ecfg.max_batch - 1u) / ecfg.max_batch));
            bool is_last = (cur + chunk == prompt_len);
            for (uint32_t i = 0; i < chunk; ++i) pos_v[i] = cur + i;

            int lmode = is_last ? 1 : 0;
            bool need_am = is_last && (sp.temperature <= 1e-6f);
            if (!forward_main(chunk, prompt_ids + cur, pos_v.data(), slot_v.data(), lmode, need_am)) {
                return -1;
            }

            // Save slot_last_h BEFORE running MTP (since forward_mtp overwrites b_h_norm!)
            // Wait: if we have MTP, sync MTP KV for pairs (h[p], tok[p+1])!
            // Specifically:
            //   - if have_prev_h (cur > 0): pair (prev_h at cur-1, prompt_ids[cur]) at MTP pos cur-1
            //   - within chunk: pairs (b_h_norm[0..chunk-2], prompt_ids[cur+1..cur+chunk-1]) at MTP pos cur..cur+chunk-2
            // First copy last h_norm of this chunk into b_slot_last_h[slot]
            std::vector<uint8_t> this_last_h((size_t)H * 2ull);
            memcpy(this_last_h.data(), (uint8_t*)b_h_norm.cpu_ptr + (size_t)(chunk - 1u) * H * 2ull, this_last_h.size());

            if (weights.has_mtp && (ecfg.mtp_k > 0 || ecfg.c4_mtp_k > 0)) {
                // Zero-Copy KV-Only MTP prompt priming: reads b_h_norm directly on GPU (eliminates 50-100 MB CPU memcpy!)
                if (have_prev_h) {
                    memcpy(b_mtp_h_in.cpu_ptr, prev_h.data(), (size_t)H * 2ull);
                    uint32_t p0 = cur - 1u;
                    forward_mtp_kv_only(1u, &prompt_ids[cur], &p0, slot_v.data(), b_mtp_h_in.gpu_addr);
                    st.mtp_pos = cur;
                }
                if (chunk > 1u) {
                    if (ecfg.defer_prefix_save && is_last && chunk >= 256u) {
                        // Emit-before-prime: defer last-chunk MTP KV priming until immediately after tok0 is flushed to SSE!
                        // b_h_norm[0..chunk-2] stays intact until commit_pending_prefix_save() runs on this same worker thread.
                        st.pending_mtp_cur = cur;
                        st.pending_mtp_chunk = chunk;
                    } else {
                        // b_h_norm[0..chunk-2] is untouched by forward_mtp_kv_only (only writes b_mtp_eh, b_h_res, b_x_norm, b_x_proj, b_qr, kv)!
                        forward_mtp_kv_only(chunk - 1u, prompt_ids + cur + 1u, pos_v.data(), slot_v.data(), b_h_norm.gpu_addr);
                        st.mtp_pos = cur + chunk - 1u;
                    }
                }
            }

            if (is_last && prompt_len >= 2u) {
                st.saved_prefix_len = prompt_len - 1u;
                st.saved_prefix_h.resize((size_t)H * 2ull);
                if (chunk >= 2u) {
                    memcpy(st.saved_prefix_h.data(),
                           (uint8_t*)b_h_norm.cpu_ptr + (size_t)(chunk - 2u) * H * 2ull, (size_t)H * 2ull);
                } else if (have_prev_h) {
                    memcpy(st.saved_prefix_h.data(), prev_h.data(), (size_t)H * 2ull);
                }
            }
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, this_last_h.data(), this_last_h.size());
            prev_h.swap(this_last_h);
            have_prev_h = true;
            cur += chunk;
            st.pos = cur;
            st.has_last_h = true;

            // Save prefix snapshot of prompt[0..prompt_len-2] right before last token if long prompt!
            // Or save full prompt[0..prompt_len-1] after prefill (so identical repeated prompt hits prompt_len-1?
            // Wait: prefix_cache.match checks len - 1 >= n_tok, so saving n_tok = prompt_len - 1 guarantees an exact hit on the SAME prompt!)
        }

        int32_t tok = (sp.temperature <= 1e-6f)
                          ? ((int32_t*)b_am_out.cpu_ptr)[0]
                          : sample_from_logits((const float*)b_logits.cpu_ptr, st);
        st.exact_prompt_len = prompt_len;
        st.exact_first_tok = (sp.temperature <= 1e-6f) ? tok : -1;
        st.exact_mtp_primed = (st.pending_mtp_chunk <= 1u);
        st.exact_last_h.resize((size_t)H * 2ull);
        memcpy(st.exact_last_h.data(), (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, (size_t)H * 2ull);

        if (ecfg.enable_prefix_cache && prompt_len >= 64 && matched < prompt_len) {
            if (ecfg.defer_prefix_save) {
                st.pending_prefix_save_len = prompt_len;
            } else {
                save_prefix_from_slot(slot, prompt_ids, prompt_len, (prompt_len >= 1u) ? (prompt_len - 1u) : 0u, false);
            }
        }

        st.last_tok = tok;
        st.tokens.push_back(tok);
        st.pld.push(tok);
        st.mtp_pend_n = 1;
        st.mtp_pend_toks[0] = tok;
        st.mtp_pend_pos[0] = prompt_len - 1u;
        memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * H * 2ull,
               (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, (size_t)H * 2ull);
        return tok;
    }

    // Emit-before-save hook: called immediately AFTER first token is pushed to SSE stream!
    void commit_pending_prefix_save(uint32_t slot) {
        auto& st = streams[slot];
        if (st.pending_mtp_chunk > 1u && weights.has_mtp && (ecfg.mtp_k > 0 || ecfg.c4_mtp_k > 0)) {
            uint32_t cur = st.pending_mtp_cur;
            uint32_t chunk = st.pending_mtp_chunk;
            st.pending_mtp_cur = 0;
            st.pending_mtp_chunk = 0;
            std::vector<uint32_t> pos_v(chunk - 1u);
            std::vector<uint32_t> slot_v(chunk - 1u, slot);
            for (uint32_t i = 0; i < chunk - 1u; ++i) pos_v[i] = cur + i;
            forward_mtp_kv_only(chunk - 1u, st.tokens.data() + cur + 1u, pos_v.data(), slot_v.data(), b_h_norm.gpu_addr);
            st.mtp_pos = cur + chunk - 1u;
            st.exact_mtp_primed = true;
        }
        uint32_t plen = st.pending_prefix_save_len;
        if (plen >= 64u && ecfg.enable_prefix_cache && st.tokens.size() >= plen) {
            st.pending_prefix_save_len = 0;
            save_prefix_from_slot(slot, st.tokens.data(), plen, (plen >= 1u) ? (plen - 1u) : 0u, true);
        }
    }

    static inline int32_t argmax_f32(const float* v, uint32_t n) {
        int32_t bi = 0; float bv = v[0];
        for (uint32_t i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; bi = (int32_t)i; }
        return bi;
    }

    bool has_prefix_hit(const int32_t* prompt_ids, uint32_t prompt_len) {
        if (!ecfg.enable_prefix_cache || prompt_len < 65u) return false;
        uint32_t matched = 0u;
        if (prefix_cache.match(prompt_ids, prompt_len, matched) != nullptr && matched >= 64u) return true;
        for (uint32_t s = 0u; s < kv_slots.size(); ++s) {
            if (!streams[s].active && live_prefix_match_len(s, prompt_ids, prompt_len) >= 64u) return true;
        }
        return false;
    }

    // Move 37 R5: Batched Multi-Stream Cold Prefill (1 weight pass instead of N!) — 100% bit-exact!
    bool prefill_batch_cold(const uint32_t* slots, const int32_t* const* tok_ptrs, const uint32_t* lens,
                            const SampleParams* sps, uint32_t n, int32_t* out_first_toks) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        uint32_t tot_B = 0u;
        bool all_greedy = true;
        for (uint32_t k = 0; k < n; ++k) {
            tot_B += lens[k];
            if (sps[k].temperature > 1e-6f) all_greedy = false;
        }
        if (n == 0u || tot_B == 0u || tot_B > ecfg.max_batch) return false;

        std::vector<int32_t> all_toks(tot_B);
        std::vector<uint32_t> all_pos(tot_B);
        std::vector<uint32_t> all_slots(tot_B);
        uint32_t last_rows[MAX_SLOTS_CAP] = {};
        uint32_t off = 0u;
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t sl = slots[k];
            ensure_slot_kv(sl, lens[k] + 512u, /*allow_shrink=*/true);
            auto& st = streams[sl];
            st.active = true;
            st.pos = 0; st.mtp_pos = 0; st.has_last_h = false;
            st.exact_prompt_len = 0; st.exact_first_tok = -1; st.exact_mtp_primed = false; st.exact_last_h.clear();
            st.saved_prefix_len = 0; st.saved_prefix_h.clear();
            st.acc_num = 1.8f; st.conf_den = 2.0f; st.cal = 0.90f; st.acc_ema = 0.78f;
            st.pending_prefix_save_len = 0; st.pending_mtp_cur = 0; st.pending_mtp_chunk = 0;
            st.sp = sps[k];
            st.rng = SplitMix64(sps[k].seed);
            st.tokens.assign(tok_ptrs[k], tok_ptrs[k] + lens[k]);
            st.pld.reset(tok_ptrs[k], lens[k]);
            for (uint32_t j = 0; j < lens[k]; ++j) {
                all_toks[off + j] = tok_ptrs[k][j];
                all_pos[off + j] = j;
                all_slots[off + j] = sl;
            }
            last_rows[k] = off + lens[k] - 1u;
            off += lens[k];
        }
        memcpy(b_gather_idx.cpu_ptr, last_rows, n * sizeof(uint32_t));
        if (!forward_main(tot_B, all_toks.data(), all_pos.data(), all_slots.data(),
                          /*logits_mode=*/3, /*compute_argmax=*/all_greedy, /*extract_cands=*/false, /*gather_n=*/n)) {
            return false;
        }

        for (uint32_t k = 0; k < n; ++k) {
            uint32_t sl = slots[k];
            ensure_slot_kv(sl, lens[k] + 512u);
            auto& st = streams[sl];
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                   (uint8_t*)b_h_norm.cpu_ptr + (size_t)last_rows[k] * H * 2ull, (size_t)H * 2ull);
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * SYNC_CAP * H * 2ull,
                   (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull, (size_t)H * 2ull);
            int32_t tok = (sps[k].temperature <= 1e-6f)
                ? (all_greedy ? ((int32_t*)b_am_out.cpu_ptr)[k]
                              : argmax_f32((const float*)b_logits.cpu_ptr + (size_t)k * c.vocab_size, c.vocab_size))
                : sample_from_logits((const float*)b_logits.cpu_ptr + (size_t)k * c.vocab_size, st);
            out_first_toks[k] = tok;
            st.pos = lens[k];
            st.has_last_h = true;
            st.last_tok = tok;
            st.tokens.push_back(tok);
            st.pld.push(tok);
            st.mtp_pend_n = 1;
            st.mtp_pend_toks[0] = tok;
            st.mtp_pend_pos[0] = lens[k] - 1u;
            if (ecfg.enable_prefix_cache && lens[k] >= 64u) {
                st.pending_prefix_save_len = lens[k];
            }
        }

        if (weights.has_mtp && (ecfg.mtp_k > 0 || ecfg.c4_mtp_k > 0)) {
            uint32_t mtp_n = 0u;
            for (uint32_t k = 0; k < n; ++k) if (lens[k] > 1u) mtp_n += (lens[k] - 1u);
            if (mtp_n > 0u) {
                std::vector<int32_t> m_toks(mtp_n);
                std::vector<uint32_t> m_pos(mtp_n), m_slots(mtp_n);
                uint32_t mo = 0u, row0 = 0u;
                for (uint32_t k = 0; k < n; ++k) {
                    uint32_t sl = slots[k];
                    if (lens[k] > 1u) {
                        uint32_t cnt = lens[k] - 1u;
                        memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)mo * H * 2ull,
                               (uint8_t*)b_h_norm.cpu_ptr + (size_t)row0 * H * 2ull,
                               (size_t)cnt * H * 2ull);
                        for (uint32_t j = 0; j < cnt; ++j) {
                            m_toks[mo + j] = tok_ptrs[k][j + 1u];
                            m_pos[mo + j] = j;
                            m_slots[mo + j] = sl;
                        }
                        mo += cnt;
                        streams[sl].mtp_pos = cnt;
                    }
                    row0 += lens[k];
                }
                forward_mtp_kv_only(mtp_n, m_toks.data(), m_pos.data(), m_slots.data(), b_mtp_h_in.gpu_addr);
            }
        }
        return true;
    }

    // Pure AR 1-token decode step (for parity baseline & MTP=0)
    int32_t decode_step_ar(uint32_t slot) {
        auto& st = streams[slot];
        ensure_slot_kv(slot, st.pos + 160u);
        uint32_t pos = st.pos;
        int32_t tok_in = st.last_tok;
        bool greedy = (st.sp.temperature <= 1e-6f);
        if (!forward_main(1u, &tok_in, &pos, &slot, /*logits_mode=*/1, greedy)) return -1;
        // Save post-norm hidden for potential MTP
        const auto& c = weights.cfg;
        memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * c.hidden_size * 2ull,
               b_h_norm.cpu_ptr, (size_t)c.hidden_size * 2ull);
        st.pos++;
        int32_t tok = greedy ? ((int32_t*)b_am_out.cpu_ptr)[0]
                             : sample_from_logits((const float*)b_logits.cpu_ptr, st);
        st.last_tok = tok;
        st.tokens.push_back(tok);
        st.pld.push(tok);
        st.mtp_pend_n = 1;
        st.mtp_pend_toks[0] = tok;
        st.mtp_pend_pos[0] = pos;
        memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * c.hidden_size * 2ull,
               b_h_norm.cpu_ptr, (size_t)c.hidden_size * 2ull);
        stats.total_steps++;
        stats.total_tokens++;
        return tok;
    }

    // Lossless MTP speculative decode step (K=1..4): Fused Sync+Draft0 + Single-CB Greedy Draft+Verify!
    int decode_step_mtp(uint32_t slot, int32_t* out_toks, int max_out, int k_override = -1) {
        auto& st = streams[slot];
        ensure_slot_kv(slot, st.pos + 160u);
        int K = (k_override >= 0) ? k_override : (int)ecfg.mtp_k;
        // Keep T>0 c1 capped at K=3 (B<=4) to stay strictly on lean B<=4 kernels (avoids +13.3ms B=5 _hi cliff!)
        if (!weights.has_mtp || K <= 0 || max_out <= 1 || st.pos + (uint32_t)K + 2u >= ecfg.max_ctx) {
            int32_t t = decode_step_ar(slot);
            if (t < 0) return -1;
            out_toks[0] = t;
            return 1;
        }
        K = std::min(K, max_out - 1);
        K = std::min(K, (int)(MAX_DEC_B - 1u));

        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        bool greedy = (st.sp.temperature <= 1e-6f);
        uint32_t old_pos = st.pos;

        // Optional zero-cost PLD check (greedy only, 100% lossless, escalating K=15->31->63->127!)
        int32_t drafts[MAX_DEC_B];
        int n_draft = 0;
        bool used_pld = false;
        if (greedy && ecfg.use_pld) {
            int pld_max = std::min(127, max_out - 1);
            int pld_n = st.pld.try_draft(st.last_tok, pld_max, drafts);
            if (pld_n >= 4) {
                n_draft = pld_n;
                used_pld = true;
            }
        }

        // Ensure pending sync state is initialized
        if (st.mtp_pend_n == 0) {
            st.mtp_pend_n = 1;
            st.mtp_pend_toks[0] = st.last_tok;
            st.mtp_pend_pos[0] = old_pos - 1u;
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * H * 2ull,
                   (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, (size_t)H * 2ull);
        }

        uint64_t sync_h_addr = b_slot_sync_h.gpu_addr + (uint64_t)slot * SYNC_CAP * H * 2ull;
        bool use_draft_head = greedy && ecfg.use_draft_head && (weights.draft_head_rows > 0);
        SparseDist draft_dists[8];
        float draft_confs[16] = {};
        bool have_confs = false;
        bool extracted_verify_cands = false;

        // FAST PATH A (r8_c1_chain_mode == 1 or bayes_prune_mode == 1):
        // 2-CB Bank-2 Chained Draft + Exact Per-Token Bayes-Optimal K* Pruner (works on 1-bank AND 3-bank!)
        if (greedy && !used_pld && K >= 2 &&
            (ecfg.r8_c1_chain_mode == 1 || (ecfg.bayes_prune_mode == 1 && c.bank_split_layer == (int)c.num_layers))) {
            uint32_t pend_n = st.mtp_pend_n;
            uint32_t m_pos = old_pos - 1u;
            uint32_t pend_slots[16];
            for (uint32_t j = 0; j < pend_n; ++j) pend_slots[j] = slot;
            memcpy(b_tok_ids.cpu_ptr, st.mtp_pend_toks, pend_n * sizeof(int32_t));
            memcpy(b_pos_ids.cpu_ptr, st.mtp_pend_pos, pend_n * sizeof(uint32_t));
            memcpy(b_slot_ids.cpu_ptr, pend_slots, pend_n * sizeof(uint32_t));

            auto td0 = std::chrono::steady_clock::now();
            mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);

            for (int d = 0; d < K; ++d) {
                if (d == 0) {
                    encode_mtp_body(pend_n, m_pos, sync_h_addr, /*logits_mode=*/1, use_draft_head, true, /*prob_mode=*/1);
                } else {
                    encode_mtp_body(1u, m_pos + (uint32_t)d, b_mtp_chain_h.gpu_addr,
                                    /*logits_mode=*/1, use_draft_head, true, /*prob_mode=*/1);
                }
                struct ChainP {
                    uint32_t draft_idx, next_m_pos, slot, last_row, H, use_draft, draft_lo, draft_hi, vocab_size;
                } cp{(uint32_t)d, (d + 1 < K) ? (m_pos + (uint32_t)(d + 1)) : 0xFFFFFFFFu,
                     slot, (d == 0) ? (pend_n - 1u) : 0u, H, use_draft_head ? 1u : 0u,
                     weights.draft_head_lo, weights.draft_head_hi, c.vocab_size};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_argtable_set_addr(at, 0, b_am_out.gpu_addr);
                mm_argtable_set_addr(at, 1, b_am_prob.gpu_addr);
                mm_argtable_set_addr(at, 2, b_h_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, b_draft_out.gpu_addr);
                mm_argtable_set_addr(at, 4, b_draft_prob.gpu_addr);
                mm_argtable_set_addr(at, 5, b_tok_ids.gpu_addr);
                mm_argtable_set_addr(at, 6, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 7, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 8, b_mtp_chain_h.gpu_addr);
                mm_argtable_set_addr(at, 9, pa);
                mm_enc_set_pipeline(ctx, p_mtp_chain_prep_prob);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            mm_enc_end(ctx);
            if (mm_cmd_submit_and_wait(ctx, nullptr) != 0) return -1;
            double t_cb1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            if (t_cb1 > 0.2 && t_cb1 < 50.0) {
                t_draft_step_ema = 0.85f * t_draft_step_ema + 0.15f * (float)(t_cb1 / (double)K);
            }

            memcpy(drafts, b_draft_out.cpu_ptr, (size_t)K * sizeof(int32_t));
            memcpy(draft_confs, b_draft_prob.cpu_ptr, (size_t)K * sizeof(float));
            have_confs = true;

            // Bayes-Optimal Verify Depth Pruner: maximize E[emit(k)] / (t_cb1 + pred_c1_verify_ms(k + 1))
            float best_rate = 1.0f / ((float)t_cb1 + pred_c1_verify_ms(1));
            int best_k = 0;
            float surv = 1.0f, exp_emit = 1.0f;
            for (int j = 1; j <= K; ++j) {
                float pj = std::clamp(draft_confs[j - 1] * st.cal, 0.05f, 0.995f);
                surv *= pj;
                exp_emit += surv;
                float rate = exp_emit / ((float)t_cb1 + pred_c1_verify_ms(j + 1));
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = j;
                }
            }
            n_draft = best_k;

            uint32_t B = (uint32_t)(n_draft + 1);
            int32_t v_toks[16]; uint32_t v_pos[16], v_slots[16];
            v_toks[0] = st.last_tok; v_pos[0] = old_pos; v_slots[0] = slot;
            for (int d = 0; d < n_draft; ++d) {
                v_toks[d + 1] = drafts[d];
                v_pos[d + 1] = old_pos + (uint32_t)(d + 1);
                v_slots[d + 1] = slot;
            }
            auto tv0 = std::chrono::steady_clock::now();
            if (!forward_main(B, v_toks, v_pos, v_slots, /*logits_mode=*/(B == 1u ? 1 : 2), true, false)) return -1;
            double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            update_c1_verify_ema((int)B, ver_ms);
        } else if (greedy && !used_pld && !ecfg.sync_bank &&
                   (ecfg.r8_c1_chain_mode == 2 || c.bank_split_layer == (int)c.num_layers)) {
            // FAST PATH B (Move 37 R8 Multi-Bank MTL4 waitForEvent Zero-Bubble Chaining!):
            // Bank 2 (Sync+Draft0 -> Draft1..K_cur-1 -> verify_prep) -> GPU Event -> Bank 0 (L0..37) -> GPU Event -> Bank 1 (L38..77+lm_head)!
            // 1 SINGLE CPU-GPU submission per c1 step (eliminates 3 CPU-GPU round trips vs R7 4-CB path!)
            int K_cur = K;
            if (k_override < 0 && ecfg.bayes_prune_mode == 2 && K >= 3) {
                float p = std::clamp(st.acc_ema, 0.25f, 0.98f);
                int max_k_dyn = std::min((int)ecfg.c1_max_k, std::min(max_out - 1, (int)(MAX_DEC_B - 1u)));
                int best_kd = std::min(K, max_k_dyn);
                float best_rt = -1.0f;
                float surv = 1.0f, exp_e = 1.0f;
                for (int kd = 1; kd <= max_k_dyn; ++kd) {
                    surv *= p;
                    exp_e += surv;
                    if (kd < 2) continue;
                    float rt = exp_e / (31.0f + (float)kd * 9.5f);
                    if (rt > best_rt) { best_rt = rt; best_kd = kd; }
                }
                K_cur = best_kd;
            }

            uint32_t pend_n = st.mtp_pend_n;
            uint32_t m_pos = old_pos - 1u;
            uint32_t pend_slots[16];
            for (uint32_t j = 0; j < pend_n; ++j) pend_slots[j] = slot;
            memcpy(b_tok_ids.cpu_ptr, st.mtp_pend_toks, pend_n * sizeof(int32_t));
            memcpy(b_pos_ids.cpu_ptr, st.mtp_pend_pos, pend_n * sizeof(uint32_t));
            memcpy(b_slot_ids.cpu_ptr, pend_slots, pend_n * sizeof(uint32_t));

            mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);

            encode_mtp_body(pend_n, m_pos, sync_h_addr, /*logits_mode=*/1, use_draft_head, true);

            for (int d = 0; d < K_cur - 1; ++d) {
                struct ChainP {
                    uint32_t draft_idx, next_m_pos, slot, last_row, H, use_draft, draft_lo, draft_hi, vocab_size;
                } cp{(uint32_t)d, m_pos + (uint32_t)(d + 1), slot, (d == 0) ? (pend_n - 1u) : 0u,
                     H, use_draft_head ? 1u : 0u, weights.draft_head_lo, weights.draft_head_hi, c.vocab_size};
                uint64_t pa = mm_push_constants(ctx, &cp, sizeof(cp));
                mm_argtable_set_addr(at, 0, b_am_out.gpu_addr);
                mm_argtable_set_addr(at, 1, b_h_norm.gpu_addr);
                mm_argtable_set_addr(at, 2, b_draft_out.gpu_addr);
                mm_argtable_set_addr(at, 3, b_tok_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 5, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 6, b_mtp_chain_h.gpu_addr);
                mm_argtable_set_addr(at, 7, pa);
                mm_enc_set_pipeline(ctx, p_mtp_chain_prep);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);

                encode_mtp_body(1u, m_pos + (uint32_t)(d + 1), b_mtp_chain_h.gpu_addr,
                                /*logits_mode=*/1, use_draft_head, true);
            }

            {
                struct VerP {
                    uint32_t K, start_pos, slot, use_draft, draft_lo, draft_hi, vocab_size;
                    int32_t last_tok;
                } vp{(uint32_t)K_cur, old_pos, slot, use_draft_head ? 1u : 0u,
                     weights.draft_head_lo, weights.draft_head_hi, c.vocab_size, st.last_tok};
                uint64_t pa = mm_push_constants(ctx, &vp, sizeof(vp));
                mm_argtable_set_addr(at, 0, b_am_out.gpu_addr);
                mm_argtable_set_addr(at, 1, b_draft_out.gpu_addr);
                mm_argtable_set_addr(at, 2, b_tok_ids.gpu_addr);
                mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 5, pa);
                mm_enc_set_pipeline(ctx, p_mtp_verify_prep);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 32, 1, 1);
                mm_enc_barrier(ctx);
            }

            if (weights.mtp_layer.bank != 0) {
                mm_cmd_chain_bank(ctx, 0);
            }
            encode_main_body_single_bank((uint32_t)(K_cur + 1), old_pos + (uint32_t)K_cur, /*logits_mode=*/2, true);
            mm_enc_end(ctx);
            if (mm_cmd_submit_and_wait(ctx, nullptr) != 0) return -1;

            memcpy(drafts, b_draft_out.cpu_ptr, (size_t)K_cur * sizeof(int32_t));
            n_draft = K_cur;
        } else {
            // General path: T>0 exact Leviathan-Chen (with GPU sparse candidate extraction + Early-Stop Bayes Pruner!), PLD, or multi-bank
            if (!used_pld) {
                uint32_t pend_n = st.mtp_pend_n;
                uint32_t pend_slots[16];
                for (uint32_t j = 0; j < pend_n; ++j) pend_slots[j] = slot;
                uint32_t m_pos = old_pos - 1u;
                if (!greedy) ((float*)b_cand_cut.cpu_ptr)[0] = 16.0f * st.sp.temperature;

                float surv = 1.0f, exp_emit = 1.0f;
                float t_draft_acc = 0.0f;
                int best_k = 0;
                float best_rate = 1.0f / (t_draft_step_ema + pred_c1_verify_ms(1));

                for (int d = 0; d < K; ++d) {
                    auto td0 = std::chrono::steady_clock::now();
                    int pmode = greedy ? 1 : 2;
                    if (d == 0) {
                        if (!forward_mtp(pend_n, st.mtp_pend_toks, st.mtp_pend_pos, pend_slots,
                                         sync_h_addr, /*logits_mode=*/1, use_draft_head, greedy, pmode)) return -1;
                    } else {
                        uint32_t mp = m_pos + (uint32_t)d;
                        if (!forward_mtp(1u, &drafts[d - 1], &mp, &slot,
                                         b_mtp_chain_h.gpu_addr + (uint64_t)slot * H * 2ull,
                                         /*logits_mode=*/1, use_draft_head, greedy, pmode)) return -1;
                    }
                    double dt_d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    t_draft_acc += (float)dt_d;

                    int32_t d_tok;
                    float conf_d = ((const float*)b_am_prob.cpu_ptr)[0];
                    if (greedy) {
                        int32_t raw_id = ((int32_t*)b_am_out.cpu_ptr)[0];
                        d_tok = use_draft_head ? weights.draft_row_to_vocab(raw_id) : raw_id;
                    } else {
                        build_dist_from_gpu_row(0u, st.sp, draft_dists[d]);
                        d_tok = draft_dists[d].sample(st.rng);
                        float q_d = draft_dists[d].prob_of(d_tok);
                        // Blend distribution sharpness (p_max) and sampled probability q_d, calibrated by Martingale st.cal!
                        conf_d = std::max(0.5f * (conf_d + q_d), 0.10f);
                    }
                    drafts[d] = d_tok;
                    draft_confs[d] = conf_d;
                    have_confs = true;

                    if (ecfg.bayes_prune_mode > 0) {
                        // Move 37 R3: For T>0 Leviathan-Chen, acceptance is 1 - TV(p, q) (tracked unbiasedly by st.acc_ema!),
                        // NOT raw p_max! Blending avoids premature k=1 abort on high-entropy T=0.6 prose tokens!
                        float pj = greedy
                            ? std::clamp(conf_d * st.cal, 0.05f, 0.99f)
                            : std::clamp(0.45f * st.acc_ema + 0.55f * (conf_d * st.cal), 0.12f, 0.96f);
                        surv *= pj;
                        exp_emit += surv;
                        float rate = exp_emit / (t_draft_acc + pred_c1_verify_ms(d + 2));
                        if (rate > best_rate) {
                            best_rate = rate;
                            best_k = d + 1;
                        } else if (d >= 0) {
                            // Marginal verify cost already exceeds marginal expected token -> stop drafting IMMEDIATELY!
                            break;
                        }
                        // Even if current d improved rate, check if next draft could still beat best_rate
                        if (d + 1 < K) {
                            float p_opt = greedy ? std::min(0.95f, st.cal) : std::max(0.85f, st.acc_ema);
                            float next_opt_rate = (exp_emit + surv * p_opt) /
                                                  (t_draft_acc + t_draft_step_ema + pred_c1_verify_ms(d + 3));
                            if (next_opt_rate <= best_rate) break;
                        }
                    } else {
                        best_k = d + 1;
                    }

                    if (d + 1 < K) {
                        uint32_t last_r = (d == 0) ? (pend_n - 1u) : 0u;
                        memcpy((uint8_t*)b_mtp_chain_h.cpu_ptr + (size_t)slot * H * 2ull,
                               (uint8_t*)b_h_norm.cpu_ptr + (size_t)last_r * H * 2ull, (size_t)H * 2ull);
                    }
                }
                n_draft = best_k;
            }

            uint32_t B = (uint32_t)(n_draft + 1);
            int32_t v_toks[MAX_DEC_B];
            uint32_t v_pos[MAX_DEC_B];
            uint32_t v_slots[MAX_DEC_B];
            v_toks[0] = st.last_tok; v_pos[0] = old_pos; v_slots[0] = slot;
            for (int d = 0; d < n_draft; ++d) {
                v_toks[d + 1] = drafts[d];
                v_pos[d + 1] = old_pos + (uint32_t)(d + 1);
                v_slots[d + 1] = slot;
            }
            if (!greedy) {
                float* cutp = (float*)b_cand_cut.cpu_ptr;
                for (uint32_t j = 0; j < B; ++j) cutp[j] = 16.0f * st.sp.temperature;
                extracted_verify_cands = true;
            }
            auto tv0 = std::chrono::steady_clock::now();
            if (!forward_main(B, v_toks, v_pos, v_slots, /*logits_mode=*/(B == 1u ? 1 : 2), greedy, !greedy)) return -1;
            double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            update_c1_verify_ema((int)B, ver_ms);
        }

        // Verify drafts (exact greedy OR Leviathan/Chen lossless stochastic!)
        int n_acc = 0;
        int32_t bonus_tok = -1;
        if (greedy) {
            const int32_t* pred = (const int32_t*)b_am_out.cpu_ptr;
            for (int d = 0; d < n_draft; ++d) {
                if (pred[d] == drafts[d]) {
                    out_toks[n_acc++] = drafts[d];
                } else {
                    bonus_tok = pred[d];
                    break;
                }
            }
            if (bonus_tok < 0) bonus_tok = pred[n_draft];
            out_toks[n_acc++] = bonus_tok;
        } else {
            const float* all_logits = (const float*)b_logits.cpu_ptr;
            for (int d = 0; d < n_draft; ++d) {
                SparseDist p_dist;
                if (extracted_verify_cands) {
                    build_dist_from_gpu_row((uint32_t)d, st.sp, p_dist);
                } else {
                    build_filtered_dist(all_logits + (size_t)d * c.vocab_size, c.vocab_size, st.sp, p_dist, sample_scratch);
                }
                float p_d = p_dist.prob_of(drafts[d]);
                float q_d = draft_dists[d].prob_of(drafts[d]);
                float acc_prob = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : 0.0f;
                if (st.rng.next_f32() < acc_prob) {
                    out_toks[n_acc++] = drafts[d];
                } else {
                    bonus_tok = sample_residual(p_dist, draft_dists[d], st.rng);
                    break;
                }
            }
            if (bonus_tok < 0) {
                SparseDist p_last;
                if (extracted_verify_cands) {
                    build_dist_from_gpu_row((uint32_t)n_draft, st.sp, p_last);
                } else {
                    build_filtered_dist(all_logits + (size_t)n_draft * c.vocab_size, c.vocab_size, st.sp, p_last, sample_scratch);
                }
                bonus_tok = p_last.sample(st.rng);
            }
            out_toks[n_acc++] = bonus_tok;
        }

        // Unbiased Martingale / Wald's-identity calibration + geometric acc_ema update!
        if (n_draft > 0) {
            int accepted_d = n_acc - 1;
            int checked = std::min(n_draft, accepted_d + 1);
            // Unbiased geometric MLE: E[accepted] / E[checked] = p_true (zero stopping-time bias!)
            float obs_p = (float)accepted_d / (float)std::max(1, checked);
            st.acc_ema = 0.80f * st.acc_ema + 0.20f * obs_p;
            if (have_confs) {
                float sum_c = 0.0f;
                for (int j = 0; j < checked; ++j) sum_c += std::max(draft_confs[j], 0.05f);
                st.acc_num = 0.85f * st.acc_num + (float)accepted_d;
                st.conf_den = 0.85f * st.conf_den + sum_c;
                float max_cal = greedy ? 1.15f : 1.35f;
                st.cal = std::clamp(st.acc_num / std::max(st.conf_den, 0.5f), 0.45f, max_cal);
            }
        }

        // Save last accepted hidden state + defer MTP KV sync into the NEXT step's Draft 0!
        memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull,
               (uint8_t*)b_h_norm.cpu_ptr + (size_t)(n_acc - 1) * H * 2ull, (size_t)H * 2ull);

        if (!used_pld) {
            // Prior pending rows were just synced by Draft 0; queue exact target b_h_norm[0..n_acc-1] for next step!
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * H * 2ull,
                   b_h_norm.cpu_ptr, (size_t)n_acc * H * 2ull);
            st.mtp_pend_n = (uint32_t)n_acc;
            for (int j = 0; j < n_acc; ++j) {
                st.mtp_pend_toks[j] = out_toks[j];
                st.mtp_pend_pos[j] = old_pos + (uint32_t)j;
            }
        } else {
            // PLD skipped Draft 0; append to pending sync buffer (zero-RSS GPU flush if exceeding SYNC_CAP!)
            if (st.mtp_pend_n + (uint32_t)n_acc > SYNC_CAP && st.mtp_pend_n > 0u) {
                uint32_t ps[SYNC_CAP]; for (uint32_t j = 0; j < st.mtp_pend_n; ++j) ps[j] = slot;
                forward_mtp_kv_only(st.mtp_pend_n, st.mtp_pend_toks, st.mtp_pend_pos, ps, sync_h_addr);
                st.mtp_pend_n = 0;
            }
            if ((uint32_t)n_acc > SYNC_CAP) {
                // Flush out_toks[0..n_acc-2] directly from GPU b_h_norm (0 extra RAM!), keep only last token pending!
                uint32_t n_flush = (uint32_t)(n_acc - 1);
                uint32_t fpos[MAX_DEC_B], fslots[MAX_DEC_B];
                for (uint32_t j = 0u; j < n_flush; ++j) { fpos[j] = old_pos + j; fslots[j] = slot; }
                forward_mtp_kv_only(n_flush, out_toks, fpos, fslots, b_h_norm.gpu_addr);
                memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * SYNC_CAP * H * 2ull,
                       (uint8_t*)b_h_norm.cpu_ptr + (size_t)(n_acc - 1) * H * 2ull, (size_t)H * 2ull);
                st.mtp_pend_toks[0] = out_toks[n_acc - 1];
                st.mtp_pend_pos[0] = old_pos + (uint32_t)(n_acc - 1);
                st.mtp_pend_n = 1u;
            } else {
                memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + ((size_t)slot * SYNC_CAP + st.mtp_pend_n) * H * 2ull,
                       b_h_norm.cpu_ptr, (size_t)n_acc * H * 2ull);
                for (int j = 0; j < n_acc; ++j) {
                    st.mtp_pend_toks[st.mtp_pend_n + j] = out_toks[j];
                    st.mtp_pend_pos[st.mtp_pend_n + j] = old_pos + (uint32_t)j;
                }
                st.mtp_pend_n += (uint32_t)n_acc;
            }
            st.pld.record_result(n_draft, n_acc);
        }

        st.pos += (uint32_t)n_acc;
        st.last_tok = out_toks[n_acc - 1];
        for (int i = 0; i < n_acc; ++i) {
            st.tokens.push_back(out_toks[i]);
            st.pld.push(out_toks[i]);
        }
        stats.total_steps++;
        stats.total_tokens += (uint64_t)n_acc;
        stats.mtp_drafted += (uint64_t)n_draft;
        stats.mtp_accepted += (uint64_t)(n_acc - 1);
        return n_acc;
    }

    // Batched concurrent AR decode across n_active streams (c2..c4!)
    bool decode_batch_ar(const uint32_t* active_slots, uint32_t n_active, int32_t* out_toks) {
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        int32_t toks[MAX_DEC_B];
        uint32_t pos[MAX_DEC_B];
        bool all_greedy = true;
        for (uint32_t i = 0; i < n_active; ++i) {
            ensure_slot_kv(active_slots[i], streams[active_slots[i]].pos + 32u);
            auto& st = streams[active_slots[i]];
            toks[i] = st.last_tok;
            pos[i] = st.pos;
            if (st.sp.temperature > 1e-6f) all_greedy = false;
        }
        if (!forward_main(n_active, toks, pos, active_slots, /*logits_mode=*/2, all_greedy)) return false;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                   (uint8_t*)b_h_norm.cpu_ptr + (size_t)i * H * 2ull, (size_t)H * 2ull);
            st.pos++;
            int32_t t = (st.sp.temperature <= 1e-6f && all_greedy)
                            ? ((int32_t*)b_am_out.cpu_ptr)[i]
                            : sample_from_logits((const float*)b_logits.cpu_ptr + (size_t)i * c.vocab_size, st);
            out_toks[i] = t;
            st.last_tok = t;
            st.mtp_pend_n = 0;
            st.tokens.push_back(t);
            st.pld.push(t);
        }
        stats.total_steps++;
        stats.total_tokens += n_active;
        return true;
    }

    // Batched concurrent MTP K=1 across n_active streams (c2..c4 -> 2*n_active verify rows in ONE MoE-deduped pass!)
    bool decode_batch_mtp_k1(const uint32_t* active_slots, uint32_t n_active,
                             int32_t out_toks[4][2], int out_counts[4]) {
        if (!weights.has_mtp || n_active == 0 || n_active * 2u > MAX_DEC_B) {
            int32_t tmp[4];
            if (!decode_batch_ar(active_slots, n_active, tmp)) return false;
            for (uint32_t i = 0; i < n_active; ++i) { out_toks[i][0] = tmp[i]; out_counts[i] = 1; }
            return true;
        }
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        bool all_greedy = true;
        for (uint32_t i = 0; i < n_active; ++i) {
            if (streams[active_slots[i]].sp.temperature > 1e-6f) all_greedy = false;
        }

        // 1. Batched Bank 2 MTP draft (1 token per stream!)
        int32_t m_toks[4];
        uint32_t m_pos[4];
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            m_toks[i] = streams[sl].last_tok;
            m_pos[i] = streams[sl].pos - 1u;
            memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)i * H * 2ull,
                   (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull, (size_t)H * 2ull);
        }
        bool use_draft_head = all_greedy && ecfg.use_draft_head && (weights.draft_head_rows > 0);
        if (!forward_mtp(n_active, m_toks, m_pos, active_slots, b_mtp_h_in.gpu_addr,
                         /*logits_mode=*/2, use_draft_head, all_greedy)) return false;

        int32_t drafts[4];
        SparseDist draft_dists[4];
        for (uint32_t i = 0; i < n_active; ++i) {
            if (all_greedy) {
                int32_t rid = ((int32_t*)b_am_out.cpu_ptr)[i];
                drafts[i] = use_draft_head ? weights.draft_row_to_vocab(rid) : rid;
            } else {
                build_filtered_dist((const float*)b_logits.cpu_ptr + (size_t)i * c.vocab_size,
                                    c.vocab_size, streams[active_slots[i]].sp, draft_dists[i], sample_scratch);
                drafts[i] = draft_dists[i].sample(streams[active_slots[i]].rng);
            }
        }

        // 2. Verify 2*n_active rows in ONE deduplicated Bank 0 -> Bank 1 pass!
        int32_t v_toks[8];
        uint32_t v_pos[8];
        uint32_t v_slots[8];
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            v_toks[2*i + 0] = streams[sl].last_tok;
            v_pos[2*i + 0]  = streams[sl].pos;
            v_slots[2*i + 0]= sl;
            v_toks[2*i + 1] = drafts[i];
            v_pos[2*i + 1]  = streams[sl].pos + 1u;
            v_slots[2*i + 1]= sl;
        }
        if (!forward_main(n_active * 2u, v_toks, v_pos, v_slots, /*logits_mode=*/2, all_greedy)) return false;

        // 3. Accept/reject per stream + batched MTP KV sync for streams that accepted!
        int32_t sync_toks[4];
        uint32_t sync_pos[4];
        uint32_t sync_slots[4];
        uint32_t n_sync = 0;
        const int32_t* pred = (const int32_t*)b_am_out.cpu_ptr;
        const float* all_logits = (const float*)b_logits.cpu_ptr;

        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            bool accepted = false;
            int32_t t0, t1 = -1;
            if (all_greedy) {
                t0 = pred[2*i + 0];
                if (t0 == drafts[i]) {
                    accepted = true;
                    t1 = pred[2*i + 1];
                }
            } else {
                SparseDist p0;
                build_filtered_dist(all_logits + (size_t)(2*i + 0) * c.vocab_size, c.vocab_size, st.sp, p0, sample_scratch);
                float pd = p0.prob_of(drafts[i]), qd = draft_dists[i].prob_of(drafts[i]);
                float ap = (qd > 0.0f) ? std::min(1.0f, pd / qd) : 0.0f;
                if (st.rng.next_f32() < ap) {
                    accepted = true;
                    t0 = drafts[i];
                    SparseDist p1;
                    build_filtered_dist(all_logits + (size_t)(2*i + 1) * c.vocab_size, c.vocab_size, st.sp, p1, sample_scratch);
                    t1 = p1.sample(st.rng);
                } else {
                    t0 = sample_residual(p0, draft_dists[i], st.rng);
                }
            }

            if (accepted) {
                out_toks[i][0] = t0; out_toks[i][1] = t1; out_counts[i] = 2;
                memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                       (uint8_t*)b_h_norm.cpu_ptr + (size_t)(2*i + 1) * H * 2ull, (size_t)H * 2ull);
                // Sync MTP KV for position st.pos using b_h_norm[2*i + 0]
                memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)n_sync * H * 2ull,
                       (uint8_t*)b_h_norm.cpu_ptr + (size_t)(2*i + 0) * H * 2ull, (size_t)H * 2ull);
                sync_toks[n_sync] = t0;
                sync_pos[n_sync] = st.pos;
                sync_slots[n_sync] = sl;
                n_sync++;
                st.pos += 2;
                st.last_tok = t1;
                st.tokens.push_back(t0); st.tokens.push_back(t1);
                st.pld.push(t0); st.pld.push(t1);
                stats.mtp_accepted++;
            } else {
                out_toks[i][0] = t0; out_counts[i] = 1;
                memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                       (uint8_t*)b_h_norm.cpu_ptr + (size_t)(2*i + 0) * H * 2ull, (size_t)H * 2ull);
                st.pos += 1;
                st.last_tok = t0;
                st.tokens.push_back(t0);
                st.pld.push(t0);
            }
            st.mtp_pend_n = 0;
            stats.mtp_drafted++;
            stats.total_tokens += (uint64_t)out_counts[i];
        }
        if (n_sync > 0) {
            forward_mtp_kv_only(n_sync, sync_toks, sync_pos, sync_slots, b_mtp_h_in.gpu_addr);
        }
        stats.total_steps++;
        return true;
    }

    // Move 37 R6: Batched Multi-Stream Speculative MTP (c2..c16!) with Lazy Fused Sync+Draft0
    // + Physics-Exact Concave Per-Stream Bayes-Optimal R* Pruner (k_s in 0..c4_mtp_k, T=0 AND lossless T>0!)
    bool decode_batch_mtp_bayes(const uint32_t* active_slots, uint32_t n_active,
                                int32_t (*out_toks)[4], int* out_counts) {
        if (!weights.has_mtp || n_active == 0 || n_active > MAX_SLOTS_CAP || ecfg.c4_mtp_k == 0) {
            int32_t tmp[MAX_SLOTS_CAP];
            if (!decode_batch_ar(active_slots, n_active, tmp)) return false;
            for (uint32_t i = 0; i < n_active; ++i) { out_toks[i][0] = tmp[i]; out_counts[i] = 1; }
            return true;
        }
        for (uint32_t i = 0; i < n_active; ++i) {
            ensure_slot_kv(active_slots[i], streams[active_slots[i]].pos + 32u);
        }
        const auto& c = weights.cfg;
        uint32_t H = c.hidden_size;
        uint32_t max_k = std::min<uint32_t>(ecfg.c4_mtp_k, 3u);
        bool all_greedy = true;
        for (uint32_t i = 0; i < n_active; ++i) {
            if (streams[active_slots[i]].sp.temperature > 1e-6f) all_greedy = false;
        }

        // 1. Pack all active streams' lazy pending MTP KV sync rows + Draft 0 anchor into ONE batched MTP pass!
        int32_t sync_toks[MAX_DEC_B];
        uint32_t sync_pos[MAX_DEC_B];
        uint32_t sync_slots[MAX_DEC_B];
        uint32_t last_row_of[MAX_SLOTS_CAP] = {};
        uint32_t n_sync_tot = 0;
        uint32_t max_mpos = 0;

        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            if (st.mtp_pend_n == 0) {
                st.mtp_pend_n = 1;
                st.mtp_pend_toks[0] = st.last_tok;
                st.mtp_pend_pos[0] = st.pos - 1u;
                memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * SYNC_CAP * H * 2ull,
                       (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull, (size_t)H * 2ull);
            }
            if (n_sync_tot + st.mtp_pend_n > MAX_DEC_B) {
                uint32_t ps[SYNC_CAP]; for (uint32_t j = 0; j < st.mtp_pend_n - 1u; ++j) ps[j] = sl;
                if (st.mtp_pend_n > 1u) {
                    forward_mtp_kv_only(st.mtp_pend_n - 1u, st.mtp_pend_toks, st.mtp_pend_pos, ps,
                                        b_slot_sync_h.gpu_addr + (uint64_t)sl * SYNC_CAP * H * 2ull);
                    memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * SYNC_CAP * H * 2ull,
                           (uint8_t*)b_slot_sync_h.cpu_ptr + ((size_t)sl * SYNC_CAP + st.mtp_pend_n - 1u) * H * 2ull,
                           (size_t)H * 2ull);
                    st.mtp_pend_toks[0] = st.mtp_pend_toks[st.mtp_pend_n - 1u];
                    st.mtp_pend_pos[0] = st.mtp_pend_pos[st.mtp_pend_n - 1u];
                    st.mtp_pend_n = 1;
                }
            }
            memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)n_sync_tot * H * 2ull,
                   (uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * SYNC_CAP * H * 2ull,
                   (size_t)st.mtp_pend_n * H * 2ull);
            for (uint32_t j = 0; j < st.mtp_pend_n; ++j) {
                sync_toks[n_sync_tot] = st.mtp_pend_toks[j];
                sync_pos[n_sync_tot] = st.mtp_pend_pos[j];
                sync_slots[n_sync_tot] = sl;
                if (st.mtp_pend_pos[j] > max_mpos) max_mpos = st.mtp_pend_pos[j];
                n_sync_tot++;
            }
            last_row_of[i] = n_sync_tot - 1u;
        }

        auto td0 = std::chrono::steady_clock::now();
        memcpy(b_tok_ids.cpu_ptr, sync_toks, n_sync_tot * sizeof(int32_t));
        memcpy(b_pos_ids.cpu_ptr, sync_pos, n_sync_tot * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, sync_slots, n_sync_tot * sizeof(uint32_t));
        memcpy(b_gather_idx.cpu_ptr, last_row_of, n_active * sizeof(uint32_t));
        if (!all_greedy) {
            float* cutp = (float*)b_cand_cut.cpu_ptr;
            for (uint32_t i = 0; i < n_active; ++i) {
                float t = streams[active_slots[i]].sp.temperature;
                cutp[i] = (t > 1e-6f) ? (16.0f * t) : 1.0f;
            }
        }

        bool use_draft_head = all_greedy && ecfg.use_draft_head && (weights.draft_head_rows > 0);
        const Q4Mat& head = use_draft_head ? weights.draft_lm_head : weights.lm_head;

        int32_t drafts[MAX_SLOTS_CAP][3] = {};
        float confs[MAX_SLOTS_CAP][3] = {};
        uint32_t avail[MAX_SLOTS_CAP] = {};
        SparseDist draft_dists[MAX_SLOTS_CAP][3];

        bool all_room = true;
        uint32_t max_base_pos = 0u;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t bp = streams[active_slots[i]].pos;
            if (bp > max_base_pos) max_base_pos = bp;
            if (bp + max_k + 3u >= ecfg.max_ctx) all_room = false;
        }

        if (all_greedy && ecfg.r8_batch_chain && n_active <= 16u && max_k >= 2u && all_room) {
            // Move 37 R8: Single-CB Batched Multi-Stream Greedy Draft (Sync+Draft0 -> Draft1..max_k-1 in ONE Bank-2 CB!)
            uint32_t* bp_cpu = (uint32_t*)b_base_pos.cpu_ptr;
            uint32_t* bs_cpu = (uint32_t*)b_base_slot.cpu_ptr;
            for (uint32_t i = 0; i < n_active; ++i) {
                bp_cpu[i] = streams[active_slots[i]].pos;
                bs_cpu[i] = active_slots[i];
            }
            mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            // Draft 0 (fused lazy sync + gather last_row_of -> b_x_norm)
            encode_mtp_body(n_sync_tot, max_mpos, b_mtp_h_in.gpu_addr, /*logits_mode=*/0, use_draft_head, false, 0);
            {
                struct GrP { uint32_t N, H; } gp{n_active, H};
                uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, b_h_norm.gpu_addr);
                mm_argtable_set_addr(at, 1, b_gather_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, b_x_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_pipeline(ctx, p_gather_rows);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            disp_q4(b_x_norm.gpu_addr, head, b_logits.gpu_addr, n_active, 0u);
            mm_enc_barrier(ctx);
            disp_argmax_prob(b_logits.gpu_addr, n_active, head.N);
            mm_enc_barrier(ctx);

            auto enc_chain = [&](uint32_t d, uint32_t copy_next, uint64_t h_src) {
                struct BcP { uint32_t n_active, d, copy_next, H, use_draft, draft_lo, draft_hi, vocab_size; } bp{
                    n_active, d, copy_next, H, use_draft_head ? 1u : 0u,
                    weights.draft_head_lo, weights.draft_head_hi, c.vocab_size
                };
                uint64_t bpa = mm_push_constants(ctx, &bp, sizeof(bp));
                mm_argtable_set_addr(at, 0, b_am_out.gpu_addr);
                mm_argtable_set_addr(at, 1, b_am_prob.gpu_addr);
                mm_argtable_set_addr(at, 2, h_src);
                mm_argtable_set_addr(at, 3, b_draft_out.gpu_addr);
                mm_argtable_set_addr(at, 4, b_draft_prob.gpu_addr);
                mm_argtable_set_addr(at, 5, b_tok_ids.gpu_addr);
                mm_argtable_set_addr(at, 6, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 7, b_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 8, b_base_pos.gpu_addr);
                mm_argtable_set_addr(at, 9, b_base_slot.gpu_addr);
                mm_argtable_set_addr(at, 10, b_mtp_h_in.gpu_addr);
                mm_argtable_set_addr(at, 11, bpa);
                mm_enc_set_pipeline(ctx, p_mtp_batch_chain_r8);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            };
            enc_chain(0u, 1u, b_x_norm.gpu_addr);
            for (uint32_t d = 1u; d < max_k; ++d) {
                encode_mtp_body(n_active, max_base_pos + (d - 1u), b_mtp_h_in.gpu_addr,
                                /*logits_mode=*/2, use_draft_head, true, /*prob_mode=*/1);
                enc_chain(d, (d + 1u < max_k) ? 1u : 0u, b_h_norm.gpu_addr);
            }
            mm_enc_end(ctx);
            if (mm_cmd_submit_and_wait(ctx, nullptr) != 0) return false;

            const int32_t* d_out = (const int32_t*)b_draft_out.cpu_ptr;
            const float*   d_prb = (const float*)b_draft_prob.cpu_ptr;
            for (uint32_t i = 0; i < n_active; ++i) {
                for (uint32_t d = 0; d < max_k; ++d) {
                    drafts[i][d] = d_out[d * n_active + i];
                    confs[i][d]  = d_prb[d * n_active + i];
                }
                avail[i] = max_k;
            }
        } else {
            mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            encode_mtp_body(n_sync_tot, max_mpos, b_mtp_h_in.gpu_addr, /*logits_mode=*/0, use_draft_head, false, 0);
            // Gather ONLY the n_active last rows -> b_x_norm[0..n_active-1] for lm_head (skips sync rows!)
            {
                struct GrP { uint32_t N, H; } gp{n_active, H};
                uint64_t pa = mm_push_constants(ctx, &gp, sizeof(gp));
                mm_argtable_set_addr(at, 0, b_h_norm.gpu_addr);
                mm_argtable_set_addr(at, 1, b_gather_idx.gpu_addr);
                mm_argtable_set_addr(at, 2, b_x_norm.gpu_addr);
                mm_argtable_set_addr(at, 3, pa);
                mm_enc_set_pipeline(ctx, p_gather_rows);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, n_active, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            disp_q4(b_x_norm.gpu_addr, head, b_logits.gpu_addr, n_active, 0u);
            mm_enc_barrier(ctx);
            disp_argmax_prob(b_logits.gpu_addr, n_active, head.N);
            if (!all_greedy) disp_extract_cand(b_logits.gpu_addr, n_active, head.N);
            mm_enc_end(ctx);
            if (mm_cmd_submit_and_wait(ctx, nullptr) != 0) return false;

            for (uint32_t i = 0; i < n_active; ++i) {
                uint32_t sl = active_slots[i];
                auto& st = streams[sl];
                float pmax = ((const float*)b_am_prob.cpu_ptr)[i];
                if (st.sp.temperature <= 1e-6f) {
                    int32_t rid = ((int32_t*)b_am_out.cpu_ptr)[i];
                    drafts[i][0] = use_draft_head ? weights.draft_row_to_vocab(rid) : rid;
                    confs[i][0] = pmax;
                } else {
                    build_dist_from_gpu_row(i, st.sp, draft_dists[i][0]);
                    drafts[i][0] = draft_dists[i][0].sample(st.rng);
                    float qd = draft_dists[i][0].prob_of(drafts[i][0]);
                    confs[i][0] = std::max(0.5f * (pmax + qd), 0.10f);
                }
                avail[i] = (st.pos + 3u < ecfg.max_ctx) ? 1u : 0u;
            }

            // Save Draft 0 hidden state per stream into b_mtp_chain_h[i] for multi-step d=1..max_k-1!
            if (max_k >= 2u) {
                memcpy(b_mtp_chain_h.cpu_ptr, b_x_norm.cpu_ptr, (size_t)n_active * H * 2ull);
            }

            // 2. Multi-Step Batched Draft d = 1..max_k-1 (supports c2..c64, K=2 AND 3!)
            for (uint32_t d = 1u; d < max_k; ++d) {
                uint32_t hi_idx[MAX_SLOTS_CAP], hi_slots[MAX_SLOTS_CAP], hi_pos[MAX_SLOTS_CAP];
                int32_t hi_toks[MAX_SLOTS_CAP];
                uint32_t n_hi = 0;
                for (uint32_t i = 0; i < n_active; ++i) {
                    uint32_t sl = active_slots[i];
                    auto& st = streams[sl];
                    float cum_p = 1.0f;
                    for (uint32_t j = 0u; j < d; ++j) {
                        float pj = (st.sp.temperature <= 1e-6f)
                            ? std::clamp(confs[i][j] * st.cal, 0.05f, 0.995f)
                            : std::clamp(0.65f * st.acc_ema + 0.35f * (confs[i][j] * st.cal), 0.15f, 0.98f);
                        cum_p *= pj;
                    }
                    float min_cum = (d == 1u) ? 0.45f : 0.62f;
                    if (avail[i] == d && st.pos + d + 3u < ecfg.max_ctx &&
                        (ecfg.bayes_prune_mode == 0 || cum_p >= min_cum)) {
                        hi_idx[n_hi] = i;
                        hi_slots[n_hi] = sl;
                        hi_toks[n_hi] = drafts[i][d - 1u];
                        hi_pos[n_hi] = st.pos + (d - 1u);
                        memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)n_hi * H * 2ull,
                               (uint8_t*)b_mtp_chain_h.cpu_ptr + (size_t)i * H * 2ull, (size_t)H * 2ull);
                        if (!all_greedy) {
                            float t = st.sp.temperature;
                            ((float*)b_cand_cut.cpu_ptr)[n_hi] = (t > 1e-6f) ? (16.0f * t) : 1.0f;
                        }
                        n_hi++;
                    }
                }
                if (n_hi == 0u) break;
                int pmode = all_greedy ? 1 : 2;
                if (!forward_mtp(n_hi, hi_toks, hi_pos, hi_slots, b_mtp_h_in.gpu_addr,
                                 /*logits_mode=*/2, use_draft_head, all_greedy, pmode)) return false;
                for (uint32_t h = 0; h < n_hi; ++h) {
                    uint32_t i = hi_idx[h];
                    auto& st = streams[active_slots[i]];
                    float pmax = ((const float*)b_am_prob.cpu_ptr)[h];
                    if (st.sp.temperature <= 1e-6f) {
                        int32_t rid = ((int32_t*)b_am_out.cpu_ptr)[h];
                        drafts[i][d] = use_draft_head ? weights.draft_row_to_vocab(rid) : rid;
                        confs[i][d] = pmax;
                    } else {
                        build_dist_from_gpu_row(h, st.sp, draft_dists[i][d]);
                        drafts[i][d] = draft_dists[i][d].sample(st.rng);
                        float qd = draft_dists[i][d].prob_of(drafts[i][d]);
                        confs[i][d] = std::max(0.5f * (pmax + qd), 0.10f);
                    }
                    avail[i] = d + 1u;
                    if (d + 1u < max_k) {
                        memcpy((uint8_t*)b_mtp_chain_h.cpu_ptr + (size_t)i * H * 2ull,
                               (uint8_t*)b_h_norm.cpu_ptr + (size_t)h * H * 2ull, (size_t)H * 2ull);
                    }
                }
            }
        }
        double t_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        // 3. Move 37 R6: Global-Argmax Concave Heterogeneous Per-Stream Bayes Allocator (c2..c16, B<=64!)
        uint32_t k_sel[MAX_SLOTS_CAP] = {};
        uint32_t M_tot = n_active;
        if (ecfg.bayes_prune_mode > 0) {
            float surv[MAX_SLOTS_CAP];
            uint32_t k_cur[MAX_SLOTS_CAP] = {};
            for (uint32_t i = 0; i < n_active; ++i) surv[i] = 1.0f;
            uint32_t order_s[MAX_DEC_B];
            float sum_emit = (float)n_active;
            float best_rate = sum_emit / ((float)t_draft_ms + pred_c4_verify_ms(n_active, n_active));
            uint32_t best_steps = 0u;
            uint32_t steps = 0u;
            uint32_t dyn_cap = (n_active <= 4u) ? 16u : ((n_active <= 32u) ? 128u : 256u);
            uint32_t b_cap = std::min<uint32_t>(std::min<uint32_t>(MAX_DEC_B, ecfg.r7_dec_b_cap), dyn_cap);
            while (n_active + steps < b_cap) {
                int best_i = -1;
                float best_delta = 0.0f;
                for (uint32_t i = 0; i < n_active; ++i) {
                    if (k_cur[i] < avail[i]) {
                        const auto& st = streams[active_slots[i]];
                        float pj = (st.sp.temperature <= 1e-6f)
                            ? std::clamp(confs[i][k_cur[i]] * st.cal, 0.05f, 0.995f)
                            : std::clamp(0.65f * st.acc_ema + 0.35f * (confs[i][k_cur[i]] * st.cal), 0.15f, 0.98f);
                        float delta = surv[i] * pj;
                        if (delta > best_delta) {
                            best_delta = delta;
                            best_i = (int)i;
                        }
                    }
                }
                if (best_i < 0) break;
                surv[best_i] = best_delta;
                sum_emit += best_delta;
                k_cur[best_i]++;
                order_s[steps++] = (uint32_t)best_i;
                float rate = sum_emit / ((float)t_draft_ms + pred_c4_verify_ms(n_active + steps, n_active));
                if (rate > best_rate) {
                    best_rate = rate;
                    best_steps = steps;
                }
            }
            for (uint32_t s = 0u; s < best_steps; ++s) {
                k_sel[order_s[s]]++;
                M_tot++;
            }
        } else {
            for (uint32_t i = 0; i < n_active; ++i) {
                k_sel[i] = std::min<uint32_t>(avail[i], max_k);
                M_tot += k_sel[i];
            }
        }

        // 4. Pack M_tot verify rows into ONE deduplicated 78-layer target verify pass!
        int32_t v_toks[MAX_DEC_B];
        uint32_t v_pos[MAX_DEC_B];
        uint32_t v_slots[MAX_DEC_B];
        uint32_t v_off[MAX_SLOTS_CAP] = {};
        uint32_t cur_r = 0;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            v_off[i] = cur_r;
            v_toks[cur_r] = st.last_tok;
            v_pos[cur_r] = st.pos;
            v_slots[cur_r] = sl;
            if (!all_greedy) {
                float t = st.sp.temperature;
                ((float*)b_cand_cut.cpu_ptr)[cur_r] = (t > 1e-6f) ? (16.0f * t) : 1.0f;
            }
            cur_r++;
            for (uint32_t d = 0; d < k_sel[i]; ++d) {
                v_toks[cur_r] = drafts[i][d];
                v_pos[cur_r] = st.pos + d + 1u;
                v_slots[cur_r] = sl;
                if (!all_greedy) {
                    float t = st.sp.temperature;
                    ((float*)b_cand_cut.cpu_ptr)[cur_r] = (t > 1e-6f) ? (16.0f * t) : 1.0f;
                }
                cur_r++;
            }
        }

        auto tv0 = std::chrono::steady_clock::now();
        if (!forward_main(M_tot, v_toks, v_pos, v_slots, /*logits_mode=*/2, all_greedy, !all_greedy)) return false;
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        update_c4_verify_ema(M_tot, n_active, ver_ms);

        // 5. Per-stream exact greedy OR Leviathan-Chen acceptance + lazy sync queuing (ZERO trailing submit!)
        const int32_t* pred = (const int32_t*)b_am_out.cpu_ptr;
        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            uint32_t ro = v_off[i];
            uint32_t ki = k_sel[i];
            uint32_t old_pos = st.pos;
            int n_acc = 0;
            int32_t bonus = -1;

            if (st.sp.temperature <= 1e-6f) {
                for (uint32_t d = 0; d < ki; ++d) {
                    int32_t pt = pred[ro + d];
                    if (pt == drafts[i][d]) {
                        out_toks[i][n_acc++] = drafts[i][d];
                    } else {
                        bonus = pt;
                        break;
                    }
                }
                if (bonus < 0) bonus = pred[ro + ki];
                out_toks[i][n_acc++] = bonus;
            } else {
                for (uint32_t d = 0; d < ki; ++d) {
                    SparseDist p_dist;
                    build_dist_from_gpu_row(ro + d, st.sp, p_dist);
                    float pd = p_dist.prob_of(drafts[i][d]);
                    float qd = draft_dists[i][d].prob_of(drafts[i][d]);
                    float ap = (qd > 0.0f) ? std::min(1.0f, pd / qd) : 0.0f;
                    if (st.rng.next_f32() < ap) {
                        out_toks[i][n_acc++] = drafts[i][d];
                    } else {
                        bonus = sample_residual(p_dist, draft_dists[i][d], st.rng);
                        break;
                    }
                }
                if (bonus < 0) {
                    SparseDist p_last;
                    build_dist_from_gpu_row(ro + ki, st.sp, p_last);
                    bonus = p_last.sample(st.rng);
                }
                out_toks[i][n_acc++] = bonus;
            }

            // Unbiased Martingale calibration + acc_ema update
            if (ki > 0u) {
                int accepted_d = n_acc - 1;
                uint32_t checked = std::min<uint32_t>(ki, (uint32_t)(accepted_d + 1));
                float obs_p = (float)accepted_d / (float)std::max(1u, checked);
                st.acc_ema = 0.80f * st.acc_ema + 0.20f * obs_p;
                float sum_c = 0.0f;
                for (uint32_t j = 0; j < checked; ++j) sum_c += std::max(confs[i][j], 0.05f);
                st.acc_num = 0.85f * st.acc_num + (float)accepted_d;
                st.conf_den = 0.85f * st.conf_den + sum_c;
                float max_cal = (st.sp.temperature <= 1e-6f) ? 1.15f : 1.80f;
                st.cal = std::clamp(st.acc_num / std::max(st.conf_den, 0.5f), 0.45f, max_cal);
            }

            // Queue exact accepted target b_h_norm[ro..ro+n_acc-1] for NEXT step's lazy fused Sync+Draft0!
            out_counts[i] = n_acc;
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                   (uint8_t*)b_h_norm.cpu_ptr + (size_t)(ro + n_acc - 1) * H * 2ull, (size_t)H * 2ull);
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * SYNC_CAP * H * 2ull,
                   (uint8_t*)b_h_norm.cpu_ptr + (size_t)ro * H * 2ull, (size_t)n_acc * H * 2ull);
            st.mtp_pend_n = (uint32_t)n_acc;
            for (int j = 0; j < n_acc; ++j) {
                st.mtp_pend_toks[j] = out_toks[i][j];
                st.mtp_pend_pos[j] = old_pos + (uint32_t)j;
                st.tokens.push_back(out_toks[i][j]);
                st.pld.push(out_toks[i][j]);
            }
            st.pos += (uint32_t)n_acc;
            st.last_tok = out_toks[i][n_acc - 1];
            stats.mtp_drafted += ki;
            stats.mtp_accepted += (uint64_t)(n_acc - 1);
            stats.total_tokens += (uint64_t)n_acc;
        }
        stats.total_steps++;
        return true;
    }

    // Per-stage GPU timing breakdown on a single MoE+Full-Indexer layer (e.g. layer 6)
    void profile_layer(int l_idx, uint32_t B, uint32_t start_pos) {
        const auto& lw = weights.layers[l_idx];
        const auto& c = weights.cfg;
        uint32_t kv_stride = ecfg.max_ctx * 576u, idx_stride = ecfg.max_ctx * 128u;
        uint64_t kv_addr = kv_ptrs_addr(lw.layer_idx);
        uint64_t idx_addr = idx_ptrs_addr((uint32_t)lw.indexer_slot);
        std::vector<uint32_t> pos_v(B), slot_v(B, 0);
        for (uint32_t i = 0; i < B; ++i) pos_v[i] = start_pos + i;
        memcpy(b_pos_ids.cpu_ptr, pos_v.data(), B * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, slot_v.data(), B * sizeof(uint32_t));
        uint32_t max_pos = start_pos + B - 1u;

        auto time_fn = [&](auto&& fn) -> double {
            mm_cmd_set_bank(ctx, lw.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            fn();
            mm_enc_end(ctx);
            MMCommitTiming t{};
            mm_cmd_submit_and_wait(ctx, &t);
            return (t.gpu_end_ns - t.gpu_start_ns) / 1e6;
        };

        double t_xp = time_fn([&]() { disp_q4(b_x_norm.gpu_addr, lw.x_proj, b_x_proj.gpu_addr, B, 1u); });
        double t_prep = time_fn([&]() {
            struct MlaPrepP { uint32_t B, xs, kvs, idxs, hi; float eps; } p{B, lw.x_proj.N, kv_stride, idx_stride, 1u, c.mla_eps};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_x_proj.gpu_addr); mm_argtable_set_addr(at, 1, lw.q_a_norm);
            mm_argtable_set_addr(at, 2, lw.kv_a_norm); mm_argtable_set_addr(at, 3, lw.idx_k_norm_w);
            mm_argtable_set_addr(at, 4, lw.idx_k_norm_b); mm_argtable_set_addr(at, 5, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 6, b_pos_ids.gpu_addr); mm_argtable_set_addr(at, 7, b_slot_ids.gpu_addr);
            mm_argtable_set_addr(at, 8, b_qr.gpu_addr); mm_argtable_set_addr(at, 9, kv_addr);
            mm_argtable_set_addr(at, 10, idx_addr); mm_argtable_set_addr(at, 11, pa);
            mm_enc_set_pipeline(ctx, p_mla_prep); mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        });
        double t_qb = time_fn([&]() { disp_q4(b_qr.gpu_addr, lw.q_b_proj, b_q_full.gpu_addr, B, 1u); });
        double t_abs = time_fn([&]() {
            struct HeadP { uint32_t B; } p{B};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_q_full.gpu_addr); mm_argtable_set_addr(at, 1, lw.embed_q.w);
            mm_argtable_set_addr(at, 2, lw.embed_q.s); mm_argtable_set_addr(at, 3, lw.embed_q.b);
            mm_argtable_set_addr(at, 4, b_inv_freq.gpu_addr); mm_argtable_set_addr(at, 5, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 6, b_q_lat.gpu_addr); mm_argtable_set_addr(at, 7, pa);
            mm_enc_set_argtable(ctx, at);
            if (B <= 4u) { mm_enc_set_pipeline(ctx, p_mla_absorb_dec); mm_enc_dispatch_tg(ctx, 2048, 1, 1, 128, 1, 1); }
            else if (B <= 16u) { mm_enc_set_pipeline(ctx, p_mla_absorb_dec_hi); mm_enc_dispatch_tg(ctx, 2048, 1, 1, 128, 1, 1); }
            else if (B <= 32u) { mm_enc_set_pipeline(ctx, p_mla_absorb_nax); mm_enc_dispatch_tg(ctx, 8, (B + 63u) >> 6, 64, 128, 1, 1); }
            else if (ecfg.r4_mla_proj) { mm_enc_set_pipeline(ctx, p_mla_absorb_seg128); mm_enc_dispatch_tg(ctx, 8, (B + 127u) >> 7, 64, 256, 1, 1); }
            else { mm_enc_set_pipeline(ctx, p_mla_absorb_nax); mm_enc_dispatch_tg(ctx, 8, (B + 63u) >> 6, 64, 128, 1, 1); }
        });
        double t_idx = 0.0;
        if (max_pos >= c.idx_topk) {
            t_idx = time_fn([&]() {
                disp_q4(b_qr.gpu_addr, lw.idx_wq_b, b_iq.gpu_addr, B, 1u); mm_enc_barrier(ctx);
                mm_argtable_set_addr(at, 0, b_iq.gpu_addr); mm_argtable_set_addr(at, 1, b_inv_freq.gpu_addr); mm_argtable_set_addr(at, 2, b_pos_ids.gpu_addr);
                mm_enc_set_pipeline(ctx, p_mla_idx_qrope); mm_enc_set_argtable(ctx, at); mm_enc_dispatch_tg(ctx, 32, B, 1, 32, 1, 1); mm_enc_barrier(ctx);
                for (uint32_t r0 = 0; r0 < B; r0 += 512u) {
                    uint32_t blk = std::min(512u, B - r0);
                    struct IdxScP { uint32_t B, ro, xs, idxs, ss; float ws; } p{blk, r0, lw.x_proj.N, idx_stride, ecfg.max_ctx, 1.0f/64.0f};
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_iq.gpu_addr); mm_argtable_set_addr(at, 1, b_x_proj.gpu_addr);
                    mm_argtable_set_addr(at, 2, idx_addr); mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr); mm_argtable_set_addr(at, 5, b_idx_scores.gpu_addr);
                    mm_argtable_set_addr(at, 6, pa);
                    if (ecfg.r6_idx_nax && blk >= 16u) {
                        mm_enc_set_pipeline(ctx, p_mla_idx_score_r6); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (max_pos + 1u + 63u) >> 6, (blk + 15u) >> 4, 1, 256, 1, 1); mm_enc_barrier(ctx);
                    } else {
                        mm_enc_set_pipeline(ctx, p_mla_idx_score); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (max_pos + 1u + 63u) >> 6, blk, 1, 128, 1, 1); mm_enc_barrier(ctx);
                    }
                    struct TopkP { uint32_t B, ro, ss, tk; } tp{blk, r0, ecfg.max_ctx, c.idx_topk};
                    uint64_t tpa = mm_push_constants(ctx, &tp, sizeof(tp));
                    mm_argtable_set_addr(at, 0, b_idx_scores.gpu_addr); mm_argtable_set_addr(at, 1, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr); mm_argtable_set_addr(at, 3, tpa);
                    mm_enc_set_pipeline(ctx, ecfg.r4_idx ? p_mla_idx_topk_r8 : p_mla_idx_topk); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, blk, 1, 1, 256, 1, 1); mm_enc_barrier(ctx);
                }
            });
        }
        const uint32_t sdpa_nax_thresh = ecfg.r8_sdpa_nax33 ? 32u : MAX_DEC_B;
        double t_sdpa = time_fn([&]() {
            if (B <= sdpa_nax_thresh) {
                uint32_t eff_kv = std::min(max_pos + 1u, c.idx_topk);
                if (eff_kv <= 256u || (B >= 4u && eff_kv <= 512u)) {
                    struct SplitP { uint32_t B, kvs, tk, ns; float sc; } p{B, kv_stride, c.idx_topk, 1u, 0.0625f};
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr); mm_argtable_set_addr(at, 1, kv_addr);
                    mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr); mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr); mm_argtable_set_addr(at, 5, b_o_lat.gpu_addr);
                    mm_argtable_set_addr(at, 6, pa);
                    mm_enc_set_pipeline(ctx, p_mla_sdpa_direct); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, B, 1, 128, 1, 1);
                } else {
                    uint32_t n_splits = (eff_kv <= 512u ? 4u : (eff_kv <= 1024u ? 8u : 16u));
                    n_splits = std::min(n_splits, std::max(1u, MAX_SDPA_SLICES / B));
                    struct SplitP { uint32_t B, kvs, tk, ns; float sc; } p{B, kv_stride, c.idx_topk, n_splits, 0.0625f};
                    uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                    mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr); mm_argtable_set_addr(at, 1, kv_addr);
                    mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr); mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr); mm_argtable_set_addr(at, 5, b_sdpa_po.gpu_addr);
                    mm_argtable_set_addr(at, 6, b_sdpa_pm.gpu_addr); mm_argtable_set_addr(at, 7, b_sdpa_pl.gpu_addr);
                    mm_argtable_set_addr(at, 8, pa);
                    mm_enc_set_pipeline(ctx, p_mla_sdpa_split); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, n_splits, B, 128, 1, 1); mm_enc_barrier(ctx);
                    mm_argtable_set_addr(at, 0, b_sdpa_po.gpu_addr); mm_argtable_set_addr(at, 1, b_sdpa_pm.gpu_addr);
                    mm_argtable_set_addr(at, 2, b_sdpa_pl.gpu_addr); mm_argtable_set_addr(at, 3, b_o_lat.gpu_addr);
                    mm_argtable_set_addr(at, 4, pa);
                    mm_enc_set_pipeline(ctx, p_mla_sdpa_comb); mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 64, B, 1, 128, 1, 1);
                }
            } else {
                struct NaxPfP { uint32_t B, kvs, tk; float sc; } p{B, kv_stride, c.idx_topk, 0.0625f};
                uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
                mm_argtable_set_addr(at, 0, b_q_lat.gpu_addr); mm_argtable_set_addr(at, 1, kv_addr);
                mm_argtable_set_addr(at, 2, b_sel_idx.gpu_addr); mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, b_slot_ids.gpu_addr); mm_argtable_set_addr(at, 5, b_o_lat.gpu_addr);
                mm_argtable_set_addr(at, 6, pa);
                mm_enc_set_pipeline(ctx, ecfg.r4_sdpa_mode == 1 ? p_mla_sdpa_bf : (ecfg.r4_sdpa_mode == 2 ? p_mla_sdpa_fp16 : p_mla_sdpa_nax)); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 2, B, 1, 256, 1, 1);
            }
        });
        double t_unemb = time_fn([&]() {
            struct HeadP { uint32_t B; } p{B};
            uint64_t pa = mm_push_constants(ctx, &p, sizeof(p));
            mm_argtable_set_addr(at, 0, b_o_lat.gpu_addr); mm_argtable_set_addr(at, 1, lw.unembed_out.w);
            mm_argtable_set_addr(at, 2, lw.unembed_out.s); mm_argtable_set_addr(at, 3, lw.unembed_out.b);
            mm_argtable_set_addr(at, 4, b_o_full.gpu_addr); mm_argtable_set_addr(at, 5, pa);
            mm_enc_set_argtable(ctx, at);
            if (B <= 4u) { mm_enc_set_pipeline(ctx, p_mla_unembed_dec); mm_enc_dispatch_tg(ctx, 1024, 1, 1, 128, 1, 1); }
            else if (B <= 16u) { mm_enc_set_pipeline(ctx, p_mla_unembed_dec_hi); mm_enc_dispatch_tg(ctx, 1024, 1, 1, 128, 1, 1); }
            else if (B <= sdpa_nax_thresh) { mm_enc_set_pipeline(ctx, p_mla_unembed_nax); mm_enc_dispatch_tg(ctx, 4, (B + 63u) >> 6, 64, 128, 1, 1); }
            else if (ecfg.r4_mla_proj) { mm_enc_set_pipeline(ctx, p_mla_unembed_seg128); mm_enc_dispatch_tg(ctx, 4, (B + 127u) >> 7, 64, 256, 1, 1); }
            else { mm_enc_set_pipeline(ctx, p_mla_unembed_nax); mm_enc_dispatch_tg(ctx, 4, (B + 63u) >> 6, 64, 128, 1, 1); }
        });
        double t_op = time_fn([&]() { disp_q4(b_o_full.gpu_addr, lw.o_proj, b_attn_y.gpu_addr, B, 1u); });
        double t_full = time_fn([&]() { encode_layer(lw, B, max_pos, true, lw.input_norm); });
        double t_attn = t_xp + t_prep + t_qb + t_abs + t_idx + t_sdpa + t_unemb + t_op;
        double t_moe = t_full - t_attn;
        printf("  [L%d B=%4u pos=%5u] FULL=%.2fms | x=%.2f prep=%.2f qb=%.2f abs=%.2f idx=%.2f sdpa=%.2f unemb=%.2f op=%.2f | MoE=%.2fms\n",
               l_idx, B, start_pos, t_full, t_xp, t_prep, t_qb, t_abs, t_idx, t_sdpa, t_unemb, t_op, t_moe);
    }

    void profile_r5_nonabs(int l_idx, uint32_t B, uint32_t start_pos) {
        const auto& lw = weights.layers[l_idx];
        const auto& c = weights.cfg;
        uint32_t kv_stride = 0u;
        uint64_t kv_addr = kv_slot_addr(lw.layer_idx, 0u);
        std::vector<uint32_t> pos_v(B), slot_v(B, 0);
        for (uint32_t i = 0; i < B; ++i) pos_v[i] = start_pos + i;
        memcpy(b_pos_ids.cpu_ptr, pos_v.data(), B * sizeof(uint32_t));
        memcpy(b_slot_ids.cpu_ptr, slot_v.data(), B * sizeof(uint32_t));
        uint32_t max_pos = start_pos + B - 1u;
        uint32_t L_kv = max_pos + 1u;
        uint32_t mask_words = (L_kv + 31u) >> 5;
        uint32_t use_mask = (max_pos >= c.idx_topk) ? 1u : 0u;
        struct NonAbsP { uint32_t B, L_kv, kv_stride, slot, topk, mask_words, use_mask; float scale; };
        auto time_fn = [&](auto&& fn) -> double {
            mm_cmd_set_bank(ctx, lw.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            fn();
            mm_enc_end(ctx);
            MMCommitTiming t{};
            mm_cmd_submit_and_wait(ctx, &t);
            return (t.gpu_end_ns - t.gpu_start_ns) / 1e6;
        };
        double t_k = time_fn([&]() {
            NonAbsP nap{B, L_kv, kv_stride, 0u, c.idx_topk, mask_words, use_mask, 0.0625f};
            uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
            mm_argtable_set_addr(at, 0, kv_addr); mm_argtable_set_addr(at, 1, lw.embed_q.w);
            mm_argtable_set_addr(at, 2, lw.embed_q.s); mm_argtable_set_addr(at, 3, lw.embed_q.b);
            mm_argtable_set_addr(at, 4, b_k_full.gpu_addr); mm_argtable_set_addr(at, 5, napa);
            mm_enc_set_pipeline(ctx, p_mla_kv_proj_k); mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 3, (L_kv + 127u) >> 7, 64, 256, 1, 1);
        });
        double t_v = time_fn([&]() {
            NonAbsP nap{B, L_kv, kv_stride, 0u, c.idx_topk, mask_words, use_mask, 0.0625f};
            uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
            mm_argtable_set_addr(at, 0, kv_addr); mm_argtable_set_addr(at, 1, lw.unembed_out.w);
            mm_argtable_set_addr(at, 2, lw.unembed_out.s); mm_argtable_set_addr(at, 3, lw.unembed_out.b);
            mm_argtable_set_addr(at, 4, b_v_full.gpu_addr); mm_argtable_set_addr(at, 5, napa);
            mm_enc_set_pipeline(ctx, p_mla_kv_proj_v); mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 4, (L_kv + 127u) >> 7, 64, 256, 1, 1);
        });
        double t_qr = time_fn([&]() {
            NonAbsP nap{B, L_kv, kv_stride, 0u, c.idx_topk, mask_words, use_mask, 0.0625f};
            uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
            mm_argtable_set_addr(at, 0, b_q_full.gpu_addr); mm_argtable_set_addr(at, 1, b_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 2, b_pos_ids.gpu_addr); mm_argtable_set_addr(at, 3, napa);
            mm_enc_set_pipeline(ctx, p_mla_q_rope_head); mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 64, (B + 7u) >> 3, 1, 256, 1, 1);
        });
        double t_mask = time_fn([&]() {
            NonAbsP nap{B, L_kv, kv_stride, 0u, c.idx_topk, mask_words, use_mask, 0.0625f};
            uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
            mm_argtable_set_addr(at, 0, b_sel_idx.gpu_addr); mm_argtable_set_addr(at, 1, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 2, b_sparse_mask.gpu_addr); mm_argtable_set_addr(at, 3, napa);
            mm_enc_set_pipeline(ctx, p_mla_build_mask); mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        });
        double t_sdpa = time_fn([&]() {
            NonAbsP nap{B, L_kv, kv_stride, 0u, c.idx_topk, mask_words, use_mask, 0.0625f};
            uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
            mm_argtable_set_addr(at, 0, b_q_full.gpu_addr); mm_argtable_set_addr(at, 1, b_k_full.gpu_addr);
            mm_argtable_set_addr(at, 2, b_v_full.gpu_addr); mm_argtable_set_addr(at, 3, b_pos_ids.gpu_addr);
            mm_argtable_set_addr(at, 4, b_sparse_mask.gpu_addr); mm_argtable_set_addr(at, 5, b_o_full.gpu_addr);
            mm_argtable_set_addr(at, 6, napa);
            if (ecfg.r5_bk128) {
                mm_enc_set_pipeline(ctx, p_mla_sdpa_bk128); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, (B + 31u) >> 5, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_mla_sdpa_256); mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64, (B + 63u) >> 6, 1, 256, 1, 1);
            }
        });
        printf("  [NONABS(%s) L%d B=%u L_kv=%u] kv_k=%.2fms kv_v=%.2fms qrope=%.2fms mask=%.2fms sdpa=%.2fms (sum=%.2fms)\n",
               ecfg.r5_bk128 ? "bk128" : "bk64", l_idx, B, L_kv, t_k, t_v, t_qr, t_mask, t_sdpa, t_k + t_v + t_qr + t_mask + t_sdpa);
    }
};

} // namespace glm53
