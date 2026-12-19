#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "metal_bridge.h"
#include "weights.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

namespace glm53 {

struct EngineConfig {
    uint32_t max_ctx = 20480;
    uint32_t max_slots = 4;
    uint32_t max_batch = 8448;
    uint32_t mtp_k = 3;       // Single-CB K=3 for greedy T=0 (hardware DRAM sweet spot); Early-Stop Bayes K_max=4 for T>0!
    uint32_t c4_mtp_k = 3;    // Move 37 R3: max per-stream MTP draft depth for c4 Multi-Stream Bayes R* Pruner (K=3 beats K=2 by +18.9%!)
    int bayes_prune_mode = 2; // 0=off, 1=2-CB Bayes for all, 2=Adaptive Single-CB K in {2..4} for T=0 + Early-Stop Bayes for T>0 & c4 R* (default!)
    bool use_draft_head = false; // Full 154,880-vocab lm_head on MTP (eliminates OOV misses on IDs >=65536!)
    bool use_pld = false;     // Opt-in 6/8-gram cooldown-guarded PLD (off by default: avoids haystack misses!)
    uint32_t c1_max_k = 3;    // Adaptive c1 Single-CB max K (stays on lean B<=4 kernels!)
    bool r5_bk128 = true;     // Move 37 R5: Zero-spill 2x4 SG BQ=32 BK=128 9KB FlashMLA (3 TGs/core!)
    uint32_t r5_nonabs_max = 4352u; // Non-Absorbed FlashMLA max L_kv (4K optimal; 16K uses absorbed+head-major o_lat!)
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

    // Move 37 R5: Measured Concave Per-B Verify Timing Table (ms) + Online Per-Bucket EMA!
    // Captures 256-expert MoE deduplication concavity (B=8->12 adds only +2.4 ms/row on M5 Ultra!).
    float t_ver_ms[17] = {
        31.2f, // 0 (unused)
        31.2f, 36.2f, 48.5f, 56.5f, 69.5f, 78.5f, 87.0f, 95.5f,
        98.2f, 100.8f, 103.2f, 105.5f, 112.2f, 119.0f, 125.8f, 132.6f
    };
    float t_draft_step_ema = 1.25f;
    static constexpr uint32_t MAX_CAND = 2048u;

    float t_c1_ver[8] = {31.2f, 31.2f, 36.2f, 48.5f, 56.5f, 69.5f, 78.5f, 87.0f};
    inline float pred_c1_verify_ms(int B) const {
        int b = std::clamp(B, 1, 7);
        return t_c1_ver[b];
    }
    inline float pred_c4_verify_ms(uint32_t M_tot, uint32_t /*n_act*/) const {
        int b = std::clamp((int)M_tot, 1, 16);
        return t_ver_ms[b];
    }
    inline void update_c1_verify_ema(int B, double ver_ms) {
        if (ver_ms <= 5.0 || ver_ms >= 300.0) return;
        int b = std::clamp(B, 1, 7);
        t_c1_ver[b] = 0.85f * t_c1_ver[b] + 0.15f * (float)ver_ms;
    }
    inline void update_c4_verify_ema(uint32_t M_tot, uint32_t /*n_act*/, double ver_ms) {
        if (ver_ms <= 5.0 || ver_ms >= 300.0) return;
        int b = std::clamp((int)M_tot, 1, 16);
        t_ver_ms[b] = 0.85f * t_ver_ms[b] + 0.15f * (float)ver_ms;
    }

    // Shared GPU buffers (KV + Indexer + Scratch)
    ergo::MetalArena* kv_arena = nullptr;
    ergo::MetalArena* scratch_arena = nullptr;

    std::vector<ergo::Slice> kv_layers;   // [num_layers + (has_mtp?1:0)] each [max_slots, max_ctx, 576] BF16
    std::vector<ergo::Slice> idx_layers;  // [num_full_indexers + (has_mtp?1:0)] each [max_slots, max_ctx, 128] BF16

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
    ergo::Slice b_draft_out;    // [16] I32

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

    static constexpr uint32_t MAX_DEC_B = 16;
    static constexpr uint32_t MAX_SPLITS = 16;
    ergo::Slice b_sdpa_po;      // [MAX_DEC_B, MAX_SPLITS, 64, 512] F32
    ergo::Slice b_sdpa_pm;      // [MAX_DEC_B, MAX_SPLITS, 64] F32
    ergo::Slice b_sdpa_pl;      // [MAX_DEC_B, MAX_SPLITS, 64] F32
    ergo::Slice b_sk_part;      // [8, MAX_DEC_B, 6144] F32 (~3.2 MiB, padded to 8 MiB for Split-K NAX!)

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
        delete kv_arena; kv_arena = nullptr;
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
        if (at) { mm_argtable_destroy(at); at = nullptr; }
        if (at2) { mm_argtable_destroy(at2); at2 = nullptr; }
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
        auto cp = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, name);
            if (!p) { fprintf(stderr, "[engine] FATAL: pipeline '%s' failed\n", name); std::abort(); }
            return p;
        };
        p_first_touch   = cp("first_touch_stripe");
        p_embed         = cp("embed_gather_mlx4");
        p_rms           = cp("rms_norm_bf16");
        p_add_rms       = cp("add_rms_norm_bf16");
        p_vec_add       = cp("vec_add_bf16");
        p_swiglu_fused  = cp("swiglu_fused_bf16");
        p_mtp_prep      = cp("mtp_norm_concat_mlx4");
        p_mtp_chain_prep= cp("mtp_chain_prep");
        p_mtp_verify_prep=cp("mtp_verify_prep");
        p_gemv4_b1      = cp("gemv_mlx4_b1_g64");
        p_gemv4_mb      = cp("gemv_mlx4_mb");
        p_gemv4_mb2     = cp("gemv_mlx4_mb_2r");
        p_gemv4_mb2_hi  = cp("gemv_mlx4_mb_2r_hi");
        p_gemm4_m16_bn32= cp("gemm_mlx4_nax_m16_bn32");
        p_gemm4_m16_bn32_sk = cp("gemm_mlx4_nax_m16_bn32_sk");
        p_sk_reduce     = cp("sk_reduce_out");
        p_gemm4_m32     = cp("gemm_mlx4_nax_m32");
        p_gemm4_m64     = cp("gemm_mlx4_nax_m64");
        p_gemm4_m128    = cp("gemm_mlx4_nax_m128");
        p_mla_prep      = cp("mla_prep_kv_idx_write");
        p_mla_absorb    = cp("mla_absorb_q_rope_mlx4");
        p_mla_absorb_dec= cp("mla_absorb_q_rope_dec_mlx4");
        p_mla_absorb_dec_hi = cp("mla_absorb_q_rope_dec_hi_mlx4");
        p_mla_absorb_nax= cp("mla_absorb_q_rope_nax_mlx4");
        p_mla_unembed   = cp("mla_unembed_out_mlx4");
        p_mla_unembed_dec=cp("mla_unembed_out_dec_mlx4");
        p_mla_unembed_dec_hi=cp("mla_unembed_out_dec_hi_mlx4");
        p_mla_unembed_nax=cp("mla_unembed_out_nax_mlx4");
        p_mla_idx_qrope = cp("mla_index_q_rope");
        p_mla_idx_score = cp("mla_index_score_nax");
        p_mla_idx_topk  = cp("mla_index_topk");
        p_mla_sdpa_split= cp("mla_latent_sdpa_split");
        p_mla_sdpa_comb = cp("mla_latent_sdpa_combine");
        p_mla_sdpa_direct = cp("mla_latent_sdpa_direct");
        p_mla_sdpa_nax  = cp("mla_sdpa_mpp_pf");
        p_router_mb     = cp("moe_router_bf16_mb");
        p_router_nax    = cp("moe_router_bf16_nax");
        p_route_sel     = cp("moe_route_select_noaux");
        p_route_sel_warp= cp("moe_route_select_warp");
        p_moe_dedup     = cp("moe_dedup_experts");
        p_moe_up_b1     = cp("moe_up_swiglu_b1_mlx4");
        p_moe_dn_b1     = cp("moe_dn_b1_mlx4");
        p_moe_up_dedup  = cp("moe_up_swiglu_mlx4_dedup");
        p_moe_up_dedup_hi=cp("moe_up_swiglu_mlx4_dedup_hi");
        p_moe_dn_dedup  = cp("moe_dn_mlx4_dedup");
        p_moe_dn_dedup_hi=cp("moe_dn_mlx4_dedup_hi");
        p_moe_comb_norm = cp("moe_combine_add_norm_bf16");
        p_moe_pf_sort   = cp("moe_pf_sort");
        p_moe_pf_gather = cp("moe_pf_gather_x");
        p_moe_pf_up     = cp("moe_pf_up_nax_mlx4");
        p_moe_pf_up_bn32= cp("moe_pf_up_nax_bn32_mlx4");
        p_moe_pf_up_stacked = cp("moe_pf_up_stacked_nax_mlx4");
        p_moe_pf_dn     = cp("moe_pf_dn_nax_mlx4");
        p_moe_pf_dn_m128= cp("moe_pf_dn_nax_m128_mlx4");
        p_moe_pf_comb   = cp("moe_pf_combine_add_norm");
        p_argmax1       = cp("argmax_f32_stage1");
        p_argmax2       = cp("argmax_f32_stage2");
        p_argmax_prob1  = cp("argmax_prob_f32_stage1");
        p_argmax_prob2  = cp("argmax_prob_f32_stage2");
        p_mtp_chain_prep_prob = cp("mtp_chain_prep_prob");
        p_gather_rows   = cp("gather_rows_bf16");
        p_extract_cand  = cp("extract_cand_f32");
        p_gemm4_seg128       = cp("gemm_mlx4_nax_seg128");
        p_mla_absorb_seg128  = cp("mla_absorb_q_rope_seg128_mlx4");
        p_mla_unembed_seg128 = cp("mla_unembed_out_seg128_mlx4");
        p_mla_idx_score_4r   = cp("mla_index_score_nax_4r");
        p_mla_idx_topk_r8    = cp("mla_index_topk_r8");
        p_moe_pf_up_seg128   = cp("moe_pf_up_seg128_mlx4");
        p_moe_pf_dn_seg128   = cp("moe_pf_dn_seg128_mlx4");
        p_mla_sdpa_bf        = cp("mla_sdpa_mpp_pf_bf");
        p_mla_sdpa_fp16      = cp("mla_sdpa_mpp_pf_fp16");
        p_mla_q_rope_ip      = cp("mla_q_rope_inplace");
        p_mla_kv_proj_k      = cp("mla_kv_proj_k_seg128_mlx4");
        p_mla_kv_proj_v      = cp("mla_kv_proj_v_seg128_mlx4");
        p_mla_build_mask     = cp("mla_build_sparse_mask");
        p_mla_sdpa_256       = cp("mla_sdpa_dense_nax_256");
        p_mla_q_rope_head    = cp("mla_q_rope_head_inplace");
        p_mla_sdpa_bk128     = cp("mla_sdpa_dense_nax_256_bk128");

        if (!weights.load(ctx, p_first_touch, model_dir)) return false;

        // Allocate KV + Indexer caches in shared residency
        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        size_t kv_per_layer = (size_t)ecfg.max_slots * ecfg.max_ctx * (c.kv_lora_rank + c.qk_rope_dim) * 2ull;
        size_t idx_per_layer = (size_t)ecfg.max_slots * ecfg.max_ctx * c.idx_head_dim * 2ull;
        size_t kv_total = kv_per_layer * n_kv + idx_per_layer * n_idx;

        kv_arena = new ergo::MetalArena(ctx, 1ull << 30, kv_total, false, false);
        kv_layers.resize(n_kv);
        for (uint32_t l = 0; l < n_kv; ++l) kv_layers[l] = kv_arena->alloc(kv_per_layer);
        idx_layers.resize(n_idx);
        for (uint32_t l = 0; l < n_idx; ++l) idx_layers[l] = kv_arena->alloc(idx_per_layer);

        // Allocate scratch buffers with mutually-exclusive Pool A & Pool B aliasing (1.18 GiB at B=4096!)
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
                           + (size_t)512 * ecfg.max_ctx * 4 + (size_t)MAX_DEC_B * (c.vocab_size * 4 + MAX_SPLITS * 64 * 512 * 4) + (64ull << 20);
        scratch_arena = new ergo::MetalArena(ctx, 2ull << 30, est_scratch, false, false);
        auto A = [&](size_t bytes) { return scratch_arena->alloc(bytes); };

        b_inv_freq     = A(32 * sizeof(float));
        b_tok_ids      = A(MB * sizeof(int32_t));
        b_pos_ids      = A(MB * sizeof(uint32_t));
        b_slot_ids     = A(MB * sizeof(uint32_t));

        b_h_res        = A((size_t)MB * H * 2);
        b_x_norm       = A((size_t)MB * H * 2);
        b_h_norm       = A((size_t)MB * H * 2);
        b_slot_last_h  = A((size_t)ecfg.max_slots * H * 2);
        b_slot_sync_h  = A((size_t)ecfg.max_slots * MAX_DEC_B * H * 2);
        b_mtp_chain_h  = A((size_t)ecfg.max_slots * H * 2);
        b_draft_out    = A(16 * sizeof(int32_t));

        b_x_proj       = A((size_t)MB * 2784 * 2);
        b_qr           = A((size_t)MB * 2048 * 2);
        b_attn_y       = A((size_t)MB * H * 2);
        b_sh_out       = A((size_t)MB * H * 2);

        b_iq           = A((size_t)MB * 32 * 128 * 2);
        b_idx_scores   = A((size_t)512 * ecfg.max_ctx * sizeof(float)); // 512-row sub-blocked!
        b_sel_idx      = A((size_t)MB * 2048 * sizeof(int32_t));
        b_sparse_mask  = A(8448ull * 272ull * sizeof(uint32_t));

        b_sdpa_po      = A((size_t)MAX_DEC_B * MAX_SPLITS * 64 * 512 * sizeof(float));
        b_sdpa_pm      = A((size_t)MAX_DEC_B * MAX_SPLITS * 64 * sizeof(float));
        b_sdpa_pl      = A((size_t)MAX_DEC_B * MAX_SPLITS * 64 * sizeof(float));
        b_sk_part      = A(8ull * 1024 * 1024);

        b_router_logits= A((size_t)MB * 256 * sizeof(float));
        b_moe_idx      = A((size_t)MB * 8 * sizeof(uint32_t));
        b_moe_wts      = A((size_t)MB * 8 * 2);
        b_u_exp        = A(256 * sizeof(uint32_t));
        b_u_cnt        = A(256 * sizeof(uint32_t));
        b_u_rows       = A(256 * 16 * sizeof(uint32_t));
        b_u_slots      = A(256 * 16 * sizeof(uint32_t));
        b_u_scores     = A(256 * 16 * 2);
        b_u_num        = A(16 * sizeof(uint32_t));
        b_ind_up       = A(16 * sizeof(uint32_t));
        b_ind_dn       = A(16 * sizeof(uint32_t));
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
        b_draft_prob   = A(16 * sizeof(float));
        b_gather_idx   = A(16 * sizeof(uint32_t));
        b_cand_cut     = A((size_t)MAX_DEC_B * sizeof(float));
        b_cand_val     = A((size_t)MAX_DEC_B * MAX_CAND * sizeof(float));
        b_cand_idx     = A((size_t)MAX_DEC_B * MAX_CAND * sizeof(int32_t));
        b_cand_cnt     = A((size_t)MAX_DEC_B * sizeof(uint32_t));

        kv_arena->commit_and_first_touch(p_first_touch);
        scratch_arena->commit_and_first_touch(p_first_touch);
        prefix_cache.configure(n_kv, n_idx, std::min<uint32_t>(ecfg.max_ctx, 19000u));

        // Precompute float64 RoPE inv_freq[32] -> F32
        float* invp = (float*)b_inv_freq.cpu_ptr;
        for (uint32_t i = 0; i < 32; ++i) {
            invp[i] = (float)std::pow((double)c.rope_theta, -(double)(2u * i) / 64.0);
        }

        streams.resize(ecfg.max_slots);
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[engine] Ready in %.2fs | KV=%.2f GiB | Scratch=%.0f MiB | MTP=%s (K=%u) | BankChain=%s\n",
                load_s, kv_arena->total_allocated_bytes() / 1073741824.0,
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
        } else if (M >= ecfg.nax_m16_min && M <= 16u && W.N >= 16384u && W.K <= 6144u) {
            mm_enc_set_pipeline(ctx, p_gemm4_m16_bn32);
            mm_enc_dispatch_tg(ctx, (W.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else if (M >= ecfg.nax_m16_min && M <= 16u && W.K >= 6144u && W.N < 16384u && tbl == nullptr) {
            uint32_t sk = (W.K >= 12288u) ? 8u : 4u;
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
                mm_enc_dispatch_tg(ctx, (W.N + 31u) >> 5, sk, 1, 128, 1, 1);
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
        uint64_t kv_addr = kv_layers[lw.layer_idx].gpu_addr;
        uint64_t idx_addr = (lw.indexer_slot >= 0) ? idx_layers[lw.indexer_slot].gpu_addr : kv_addr;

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
                B, L_kv_na, kv_stride, single_slot, c.idx_topk, mask_words, use_mask, 0.0625f
            };
            napa = mm_push_constants(ctx, &nap, sizeof(nap));
        }

        bool use_qhead = use_non_abs && ecfg.r4_dense;
        disp_q4(b_qr.gpu_addr, lw.q_b_proj, b_q_full.gpu_addr, B, use_qhead ? 5u : 1u, 0, at);
        if (run_indexer) {
            disp_q4(b_qr.gpu_addr, lw.idx_wq_b, b_iq.gpu_addr, B, 1u, 0, at2);
        } else if (use_non_abs) {
            // Overlap K_full proj (reads kv_addr -> writes pool_a) with q_b_proj (reads b_qr -> writes pool_b)!
            mm_argtable_set_addr(at2, 0, kv_addr);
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

                mm_argtable_set_addr(at2, 0, kv_addr);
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
                    mm_argtable_set_addr(at, 0, kv_addr);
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
                    mm_argtable_set_addr(at2, 0, kv_addr);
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
                    mm_enc_set_pipeline(ctx, p_mla_idx_score);
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, blk, 1, 128, 1, 1);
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
                mm_enc_set_pipeline(ctx, p_mla_absorb);
                mm_enc_dispatch_tg(ctx, 512, (B + 7u) >> 3, 1, 128, 1, 1);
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
                mm_enc_set_pipeline(ctx, p_mla_idx_score);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, (blk_max_pos + 1u + 63u) >> 6, blk, 1, 128, 1, 1);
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

        // 6. MLA Latent SDPA (Direct for short ctx, Split-K for long decode B<=MAX_DEC_B, NAX FlashAttention for prefill!)
        if (B <= MAX_DEC_B) {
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
            } else if (B <= 32u) {
                mm_enc_set_pipeline(ctx, p_mla_unembed);
                mm_enc_dispatch_tg(ctx, 256, (B + 7u) >> 3, 1, 128, 1, 1);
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
                if (B <= MAX_DEC_B) {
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
            } else if (B <= MAX_DEC_B) {
                // Dedup + shared_down concurrently!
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

    // Encode 78-layer main body inside an already-open single-bank command encoder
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
        for (int l = 0; l < (int)c.num_layers; ++l) {
            bool already = (l > 0);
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
        uint64_t kv_addr = kv_layers[lw.layer_idx].gpu_addr;
        uint64_t idx_addr = (lw.indexer_slot >= 0) ? idx_layers[lw.indexer_slot].gpu_addr : kv_addr;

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

    void restore_prefix_to_slot(uint32_t slot, const GpuPrefixSlot& pe) {
        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        size_t kv_slot_bytes = (size_t)ecfg.max_ctx * 576ull * 2ull;
        size_t idx_slot_bytes = (size_t)ecfg.max_ctx * 128ull * 2ull;
        size_t kv_copy = (size_t)pe.n_tok * 576ull * 2ull;
        size_t idx_copy = (size_t)pe.n_tok * 128ull * 2ull;
        MMBuffer* pool = prefix_cache.pool_buf();
        if (!pool) return;

        mm_cmd_set_bank(ctx, 0);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t l = 0; l < n_kv; ++l) {
            size_t len = (l == c.num_layers) ? ((size_t)pe.n_mtp * 576ull * 2ull) : kv_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    pool, pe.kv_base_off + (size_t)l * prefix_cache.kv_layer_stride(),
                    kv_layers[l].buf, kv_layers[l].offset + (size_t)slot * kv_slot_bytes, len);
            }
        }
        for (uint32_t l = 0; l < n_idx; ++l) {
            size_t len = (l == c.num_full_indexers) ? ((size_t)pe.n_mtp * 128ull * 2ull) : idx_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    pool, pe.idx_base_off + (size_t)l * prefix_cache.idx_layer_stride(),
                    idx_layers[l].buf, idx_layers[l].offset + (size_t)slot * idx_slot_bytes, len);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        if (pe.last_h.size() == (size_t)c.hidden_size * 2ull) {
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * c.hidden_size * 2ull,
                   pe.last_h.data(), pe.last_h.size());
        }
    }

    void save_prefix_from_slot(uint32_t slot, const int32_t* tokens, uint32_t n_tok, uint32_t n_mtp) {
        if (!ecfg.enable_prefix_cache || n_tok < 32 || n_tok > prefix_cache.max_tok()) return;
        if (!prefix_cache.ensure_allocated(ctx)) return;
        GpuPrefixSlot* pe = prefix_cache.acquire_slot(tokens, n_tok);
        if (!pe) return;

        const auto& c = weights.cfg;
        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        size_t kv_slot_bytes = (size_t)ecfg.max_ctx * 576ull * 2ull;
        size_t idx_slot_bytes = (size_t)ecfg.max_ctx * 128ull * 2ull;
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
                    kv_layers[l].buf, kv_layers[l].offset + (size_t)slot * kv_slot_bytes,
                    pool, pe->kv_base_off + (size_t)l * prefix_cache.kv_layer_stride(), len);
            }
        }
        for (uint32_t l = 0; l < n_idx; ++l) {
            size_t len = (l == c.num_full_indexers) ? ((size_t)n_mtp * 128ull * 2ull) : idx_copy;
            if (len > 0) {
                mm_enc_copy_buf(ctx,
                    idx_layers[l].buf, idx_layers[l].offset + (size_t)slot * idx_slot_bytes,
                    pool, pe->idx_base_off + (size_t)l * prefix_cache.idx_layer_stride(), len);
            }
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        pe->tokens.assign(tokens, tokens + n_tok);
        pe->n_tok = n_tok;
        pe->n_mtp = n_mtp;
        pe->last_h.resize((size_t)c.hidden_size * 2ull);
        memcpy(pe->last_h.data(), (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * c.hidden_size * 2ull, pe->last_h.size());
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
        st.active = true;
        st.pos = 0;
        st.mtp_pos = 0;
        st.has_last_h = false;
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

        uint32_t matched = 0;
        if (ecfg.enable_prefix_cache && prompt_len >= 2) {
            if (const GpuPrefixSlot* pe = prefix_cache.match(prompt_ids, prompt_len, matched)) {
                restore_prefix_to_slot(slot, *pe);
                st.pos = pe->n_tok;
                st.mtp_pos = pe->n_mtp;
                st.has_last_h = (pe->n_tok > 0);
                stats.prefix_hits++;
                stats.prefix_saved_toks += matched;
            }
        }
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

        if (ecfg.enable_prefix_cache && prompt_len >= 64 && matched < prompt_len - 1u) {
            if (ecfg.defer_prefix_save) {
                st.pending_prefix_save_len = prompt_len;
            } else {
                save_prefix_from_slot(slot, prompt_ids, prompt_len - 1u, (prompt_len >= 2u) ? (prompt_len - 2u) : 0u);
            }
        }

        int32_t tok = (sp.temperature <= 1e-6f)
                          ? ((int32_t*)b_am_out.cpu_ptr)[0]
                          : sample_from_logits((const float*)b_logits.cpu_ptr, st);
        st.last_tok = tok;
        st.tokens.push_back(tok);
        st.pld.push(tok);
        st.mtp_pend_n = 1;
        st.mtp_pend_toks[0] = tok;
        st.mtp_pend_pos[0] = prompt_len - 1u;
        memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * MAX_DEC_B * H * 2ull,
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
        }
        uint32_t plen = st.pending_prefix_save_len;
        if (plen >= 64u && ecfg.enable_prefix_cache && st.tokens.size() >= plen) {
            st.pending_prefix_save_len = 0;
            save_prefix_from_slot(slot, st.tokens.data(), plen - 1u, (plen >= 2u) ? (plen - 2u) : 0u);
        }
    }

    static inline int32_t argmax_f32(const float* v, uint32_t n) {
        int32_t bi = 0; float bv = v[0];
        for (uint32_t i = 1; i < n; ++i) if (v[i] > bv) { bv = v[i]; bi = (int32_t)i; }
        return bi;
    }

    bool has_prefix_hit(const int32_t* prompt_ids, uint32_t prompt_len) {
        if (!ecfg.enable_prefix_cache || prompt_len < 2u) return false;
        uint32_t matched = 0u;
        return prefix_cache.match(prompt_ids, prompt_len, matched) != nullptr;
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
        uint32_t last_rows[16] = {};
        uint32_t off = 0u;
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t sl = slots[k];
            auto& st = streams[sl];
            st.active = true;
            st.pos = 0; st.mtp_pos = 0; st.has_last_h = false;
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
            auto& st = streams[sl];
            memcpy((uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull,
                   (uint8_t*)b_h_norm.cpu_ptr + (size_t)last_rows[k] * H * 2ull, (size_t)H * 2ull);
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * MAX_DEC_B * H * 2ull,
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
        memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * MAX_DEC_B * c.hidden_size * 2ull,
               b_h_norm.cpu_ptr, (size_t)c.hidden_size * 2ull);
        stats.total_steps++;
        stats.total_tokens++;
        return tok;
    }

    // Lossless MTP speculative decode step (K=1..4): Fused Sync+Draft0 + Single-CB Greedy Draft+Verify!
    int decode_step_mtp(uint32_t slot, int32_t* out_toks, int max_out, int k_override = -1) {
        auto& st = streams[slot];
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

        // Optional zero-cost PLD check (greedy only, 100% lossless!)
        int32_t drafts[16];
        int n_draft = 0;
        bool used_pld = false;
        if (greedy && ecfg.use_pld) {
            int pld_n = st.pld.try_draft(st.last_tok, std::min(K + 1, 6), drafts);
            if (pld_n >= K) {
                n_draft = pld_n;
                used_pld = true;
            }
        }

        // Ensure pending sync state is initialized
        if (st.mtp_pend_n == 0) {
            st.mtp_pend_n = 1;
            st.mtp_pend_toks[0] = st.last_tok;
            st.mtp_pend_pos[0] = old_pos - 1u;
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * MAX_DEC_B * H * 2ull,
                   (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)slot * H * 2ull, (size_t)H * 2ull);
        }

        uint64_t sync_h_addr = b_slot_sync_h.gpu_addr + (uint64_t)slot * MAX_DEC_B * H * 2ull;
        bool use_draft_head = greedy && ecfg.use_draft_head && (weights.draft_head_rows > 0);
        SparseDist draft_dists[8];
        float draft_confs[16] = {};
        bool have_confs = false;
        bool extracted_verify_cands = false;

        // FAST PATH A (bayes_prune_mode == 1): 2-CB Per-Token Bayes-Optimal K* Pruner for Greedy
        if (greedy && !used_pld && ecfg.bayes_prune_mode == 1 && K >= 2 && c.bank_split_layer == (int)c.num_layers) {
            uint32_t pend_n = st.mtp_pend_n;
            uint32_t m_pos = old_pos - 1u;
            uint32_t pend_slots[16];
            for (uint32_t j = 0; j < pend_n; ++j) pend_slots[j] = slot;
            memcpy(b_tok_ids.cpu_ptr, st.mtp_pend_toks, pend_n * sizeof(int32_t));
            memcpy(b_pos_ids.cpu_ptr, st.mtp_pend_pos, pend_n * sizeof(uint32_t));
            memcpy(b_slot_ids.cpu_ptr, pend_slots, pend_n * sizeof(uint32_t));

            auto td0 = std::chrono::steady_clock::now();
            mm_cmd_set_bank(ctx, 0);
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
        } else if (greedy && !used_pld && c.bank_split_layer == (int)c.num_layers) {
            // FAST PATH B (Move 37 R3 Default, bayes_prune_mode == 2):
            // Zero-Overhead Adaptive Single-CB Fused (Sync+Draft0 -> Draft1..K_cur-1 -> Main 78L Verify)!
            // Uses unbiased Wald's-identity st.acc_ema to pick K_cur in {2, 3} (stays strictly on lean B<=4 kernels!)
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

            mm_cmd_set_bank(ctx, 0);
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
            int32_t v_toks[16];
            uint32_t v_pos[16];
            uint32_t v_slots[16];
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
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)slot * MAX_DEC_B * H * 2ull,
                   b_h_norm.cpu_ptr, (size_t)n_acc * H * 2ull);
            st.mtp_pend_n = (uint32_t)n_acc;
            for (int j = 0; j < n_acc; ++j) {
                st.mtp_pend_toks[j] = out_toks[j];
                st.mtp_pend_pos[j] = old_pos + (uint32_t)j;
            }
        } else {
            // PLD skipped Draft 0; append to pending sync buffer (flush if exceeding MAX_DEC_B)
            if (st.mtp_pend_n + (uint32_t)n_acc > MAX_DEC_B) {
                uint32_t ps[16]; for (uint32_t j = 0; j < st.mtp_pend_n; ++j) ps[j] = slot;
                forward_mtp_kv_only(st.mtp_pend_n, st.mtp_pend_toks, st.mtp_pend_pos, ps, sync_h_addr);
                st.mtp_pend_n = 0;
            }
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + ((size_t)slot * MAX_DEC_B + st.mtp_pend_n) * H * 2ull,
                   b_h_norm.cpu_ptr, (size_t)n_acc * H * 2ull);
            for (int j = 0; j < n_acc; ++j) {
                st.mtp_pend_toks[st.mtp_pend_n + j] = out_toks[j];
                st.mtp_pend_pos[st.mtp_pend_n + j] = old_pos + (uint32_t)j;
            }
            st.mtp_pend_n += (uint32_t)n_acc;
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

    // Move 37 R2: Batched Multi-Stream Speculative MTP with Lazy Fused Sync+Draft0
    // + Multi-Stream Marginal-Cost Bayes-Optimal R* Pruner (k_s in 0..c4_mtp_k, T=0 AND lossless T>0!)
    // Returns up to 4 tokens per stream in out_toks[4][4], out_counts[4].
    bool decode_batch_mtp_bayes(const uint32_t* active_slots, uint32_t n_active,
                                int32_t out_toks[4][4], int out_counts[4]) {
        if (!weights.has_mtp || n_active == 0 || ecfg.c4_mtp_k == 0) {
            int32_t tmp[4];
            if (!decode_batch_ar(active_slots, n_active, tmp)) return false;
            for (uint32_t i = 0; i < n_active; ++i) { out_toks[i][0] = tmp[i]; out_counts[i] = 1; }
            return true;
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
        uint32_t last_row_of[4] = {};
        uint32_t n_sync_tot = 0;
        uint32_t max_mpos = 0;

        for (uint32_t i = 0; i < n_active; ++i) {
            uint32_t sl = active_slots[i];
            auto& st = streams[sl];
            if (st.mtp_pend_n == 0) {
                st.mtp_pend_n = 1;
                st.mtp_pend_toks[0] = st.last_tok;
                st.mtp_pend_pos[0] = st.pos - 1u;
                memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * MAX_DEC_B * H * 2ull,
                       (uint8_t*)b_slot_last_h.cpu_ptr + (size_t)sl * H * 2ull, (size_t)H * 2ull);
            }
            if (n_sync_tot + st.mtp_pend_n > MAX_DEC_B) {
                // Flush overflow stream's older sync rows cleanly so we never exceed MAX_DEC_B
                uint32_t ps[16]; for (uint32_t j = 0; j < st.mtp_pend_n - 1u; ++j) ps[j] = sl;
                if (st.mtp_pend_n > 1u) {
                    forward_mtp(st.mtp_pend_n - 1u, st.mtp_pend_toks, st.mtp_pend_pos, ps,
                                b_slot_sync_h.gpu_addr + (uint64_t)sl * MAX_DEC_B * H * 2ull, 0, false, false);
                    memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * MAX_DEC_B * H * 2ull,
                           (uint8_t*)b_slot_sync_h.cpu_ptr + ((size_t)sl * MAX_DEC_B + st.mtp_pend_n - 1u) * H * 2ull,
                           (size_t)H * 2ull);
                    st.mtp_pend_toks[0] = st.mtp_pend_toks[st.mtp_pend_n - 1u];
                    st.mtp_pend_pos[0] = st.mtp_pend_pos[st.mtp_pend_n - 1u];
                    st.mtp_pend_n = 1;
                }
            }
            memcpy((uint8_t*)b_mtp_h_in.cpu_ptr + (size_t)n_sync_tot * H * 2ull,
                   (uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * MAX_DEC_B * H * 2ull,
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

        int32_t drafts[4][3] = {};
        float confs[4][3] = {};
        uint32_t avail[4] = {};
        SparseDist draft_dists[4][3];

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

        // 2. Move 37 R3: Multi-Step Batched Draft d = 1..max_k-1 (supports c4_mtp_k=2 AND 3!)
        for (uint32_t d = 1u; d < max_k; ++d) {
            uint32_t hi_idx[4], hi_slots[4], hi_pos[4];
            int32_t hi_toks[4];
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
        double t_draft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

        // 3. Move 37 R5: Global-Argmax Concave Heterogeneous Per-Stream Bayes Allocator (100% lossless!)
        uint32_t k_sel[4] = {};
        uint32_t M_tot = n_active;
        if (ecfg.bayes_prune_mode > 0) {
            float surv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            uint32_t k_cur[4] = {};
            uint32_t order_s[16];
            float sum_emit = (float)n_active;
            float best_rate = sum_emit / ((float)t_draft_ms + pred_c4_verify_ms(n_active, n_active));
            uint32_t best_steps = 0u;
            uint32_t steps = 0u;
            while (n_active + steps < MAX_DEC_B) {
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
        uint32_t v_off[4] = {};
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
            memcpy((uint8_t*)b_slot_sync_h.cpu_ptr + (size_t)sl * MAX_DEC_B * H * 2ull,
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
        uint64_t kv_addr = kv_layers[lw.layer_idx].gpu_addr;
        uint64_t idx_addr = idx_layers[lw.indexer_slot].gpu_addr;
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
            else if (B <= 32u) { mm_enc_set_pipeline(ctx, p_mla_absorb); mm_enc_dispatch_tg(ctx, 512, (B + 7u) >> 3, 1, 128, 1, 1); }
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
                    if (false && blk >= 4u) {
                        mm_enc_set_pipeline(ctx, p_mla_idx_score_4r); mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (max_pos + 1u + 63u) >> 6, (blk + 3u) >> 2, 1, 128, 1, 1); mm_enc_barrier(ctx);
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
        double t_sdpa = time_fn([&]() {
            if (B <= MAX_DEC_B) {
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
            else if (B <= 32u) { mm_enc_set_pipeline(ctx, p_mla_unembed); mm_enc_dispatch_tg(ctx, 256, (B + 7u) >> 3, 1, 128, 1, 1); }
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
        uint32_t kv_stride = ecfg.max_ctx * 576u;
        uint64_t kv_addr = kv_layers[lw.layer_idx].gpu_addr;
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
