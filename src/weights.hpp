#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include "arena.hpp"
#include "safetensors.hpp"

namespace glm53 {

struct Q4Mat {
    uint64_t w = 0; // U32 [N, K/8]
    uint64_t s = 0; // BF16 [N, K/64]
    uint64_t b = 0; // BF16 [N, K/64]
    uint32_t N = 0;
    uint32_t K = 0;
};

struct Q4Batched {
    uint64_t w = 0; // U32 [E, N, K/8]
    uint64_t s = 0; // BF16 [E, N, K/64]
    uint64_t b = 0; // BF16 [E, N, K/64]
    uint32_t E = 0;
    uint32_t N = 0;
    uint32_t K = 0;
};

struct LayerWeights {
    int layer_idx = 0;
    int bank = 0;          // 0 = layers 0..37, 1 = layers 38..77, 2 = mtp
    bool is_moe = false;
    bool has_indexer = false;
    int indexer_slot = -1; // 0..20 for main full layers, 21 for MTP, -1 for shared

    uint64_t input_norm = 0; // BF16 [H]
    uint64_t post_norm = 0;  // BF16 [H]

    // Fused attention input projection:
    //   [0..2047]: q_a_proj
    //   [2048..2623]: kv_a_proj_with_mqa (c_kv[512] + k_pe[64])
    //   if has_indexer:
    //     [2624..2751]: indexer.wk (128)
    //     [2752..2783]: indexer.weights_proj (32)
    Q4Mat x_proj;
    uint64_t q_a_norm = 0;  // BF16 [2048]
    uint64_t kv_a_norm = 0; // BF16 [512]
    Q4Mat q_b_proj;         // [16384, 2048]
    Q4Batched embed_q;      // [64, 512, 192]
    Q4Batched unembed_out;  // [64, 256, 512]
    Q4Mat o_proj;           // [6144, 16384]

    // DSA Indexer (only when has_indexer == true)
    Q4Mat idx_wq_b;         // [4096, 2048]
    uint64_t idx_k_norm_w = 0; // BF16 [128]
    uint64_t idx_k_norm_b = 0; // BF16 [128]

    // Dense MLP (layers 0..2)
    Q4Mat dense_gate_up;    // fused [24576, 6144]
    Q4Mat dense_down;       // [6144, 12288]

    // MoE (layers 3..77 + MTP)
    uint64_t moe_gate_w = 0;   // BF16 [256, 6144]
    uint64_t moe_gate_bias = 0;// F32  [256]
    Q4Mat shared_gate_up;      // fused [4096, 6144]
    Q4Mat shared_down;         // [6144, 2048]
    Q4Batched sw_gate;         // [256, 2048, 6144]
    Q4Batched sw_up;           // [256, 2048, 6144]
    Q4Batched sw_down;         // [256, 6144, 2048]
};

struct ModelConfig {
    uint32_t hidden_size = 6144;
    uint32_t vocab_size = 154880;
    uint32_t num_layers = 78;
    uint32_t first_k_dense = 3;
    uint32_t dense_inter = 12288;
    uint32_t moe_inter = 2048;
    uint32_t n_routed_experts = 256;
    uint32_t top_k = 8;
    float routed_scale = 2.5f;

    uint32_t num_heads = 64;
    uint32_t q_lora_rank = 2048;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_dim = 192;
    uint32_t qk_rope_dim = 64;
    uint32_t v_head_dim = 256;

    uint32_t idx_heads = 32;
    uint32_t idx_head_dim = 128;
    uint32_t idx_topk = 2048;

    float rms_norm_eps = 1e-5f;
    float mla_eps = 1e-6f;
    float rope_theta = 8000000.0f;

    int bank_split_layer = 38; // Bank 0: 0..37 (~188 GiB), Bank 1: 38..77 (~202 GiB)
    std::vector<bool> indexer_full; // [num_layers]
    uint32_t num_full_indexers = 0;
};

struct LoadJob {
    int fd_idx = 0;
    uint64_t file_off = 0;
    size_t nbytes = 0;
    void* dst = nullptr;
    bool bf16_to_f32 = false;
};

class Weights {
public:
    ModelConfig cfg;
    std::vector<LayerWeights> layers;
    bool has_mtp = false;
    LayerWeights mtp_layer;
    uint64_t mtp_enorm = 0;  // BF16 [6144]
    uint64_t mtp_hnorm = 0;  // BF16 [6144]
    uint64_t mtp_norm = 0;   // BF16 [6144] (shared_head_norm)
    Q4Mat mtp_eh_proj;       // [6144, 12288]

    Q4Mat embed_tokens;      // [154880, 6144] in shared residency
    uint64_t final_norm = 0; // BF16 [6144] in shared residency
    Q4Mat lm_head;           // [154880, 6144] in shared residency

    // SLC-resident lossless draft_lm_head subset for fast MTP drafting:
    // rows [0..draft_head_lo-1] + [V - draft_head_hi .. V - 1]
    uint32_t draft_head_lo = 65536;
    uint32_t draft_head_hi = 320;
    uint32_t draft_head_rows = 0;
    Q4Mat draft_lm_head;     // [draft_head_rows, 6144] in shared residency
    ergo::Slice draft_lm_head_w_s, draft_lm_head_s_s, draft_lm_head_b_s;

    ergo::MetalArena* weight_arena = nullptr; // 3-bank split residency
    ergo::MetalArena* shared_arena = nullptr; // shared residency (embed + lm_head + draft_head)

    ~Weights() {
        delete weight_arena;
        delete shared_arena;
    }

    static bool parse_config(const std::string& dir, ModelConfig& c) {
        std::ifstream ifs(dir + "/config.json");
        if (!ifs) return false;
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto get_int = [&](const char* key, uint32_t def) -> uint32_t {
            std::string pat = std::string("\"") + key + "\"";
            auto pos = text.find(pat);
            if (pos == std::string::npos) return def;
            pos = text.find(':', pos + pat.size());
            if (pos == std::string::npos) return def;
            return (uint32_t)strtoul(text.c_str() + pos + 1, nullptr, 10);
        };
        auto get_flt = [&](const char* key, float def) -> float {
            std::string pat = std::string("\"") + key + "\"";
            auto pos = text.find(pat);
            if (pos == std::string::npos) return def;
            pos = text.find(':', pos + pat.size());
            if (pos == std::string::npos) return def;
            return strtof(text.c_str() + pos + 1, nullptr);
        };

        c.hidden_size = get_int("hidden_size", 6144);
        c.vocab_size = get_int("vocab_size", 154880);
        c.num_layers = get_int("num_hidden_layers", 78);
        c.first_k_dense = get_int("first_k_dense_replace", 3);
        c.dense_inter = get_int("intermediate_size", 12288);
        c.moe_inter = get_int("moe_intermediate_size", 2048);
        c.n_routed_experts = get_int("n_routed_experts", 256);
        c.top_k = get_int("num_experts_per_tok", 8);
        c.routed_scale = get_flt("routed_scaling_factor", 2.5f);
        c.num_heads = get_int("num_attention_heads", 64);
        c.q_lora_rank = get_int("q_lora_rank", 2048);
        c.kv_lora_rank = get_int("kv_lora_rank", 512);
        c.qk_nope_dim = get_int("qk_nope_head_dim", 192);
        c.qk_rope_dim = get_int("qk_rope_head_dim", 64);
        c.v_head_dim = get_int("v_head_dim", 256);
        c.idx_heads = get_int("index_n_heads", 32);
        c.idx_head_dim = get_int("index_head_dim", 128);
        c.idx_topk = get_int("index_topk", 2048);
        c.rms_norm_eps = get_flt("rms_norm_eps", 1e-5f);
        c.rope_theta = get_flt("rope_theta", 8000000.0f);

        c.indexer_full.assign(c.num_layers, true);
        auto ipos = text.find("\"indexer_types\"");
        if (ipos != std::string::npos) {
            auto lb = text.find('[', ipos);
            auto rb = text.find(']', lb);
            if (lb != std::string::npos && rb != std::string::npos) {
                std::string arr = text.substr(lb + 1, rb - lb - 1);
                size_t idx = 0, p = 0;
                while (idx < c.num_layers) {
                    auto q1 = arr.find('"', p);
                    if (q1 == std::string::npos) break;
                    auto q2 = arr.find('"', q1 + 1);
                    if (q2 == std::string::npos) break;
                    std::string val = arr.substr(q1 + 1, q2 - q1 - 1);
                    c.indexer_full[idx++] = (val == "full");
                    p = q2 + 1;
                }
            }
        }
        c.num_full_indexers = 0;
        for (bool b : c.indexer_full) if (b) c.num_full_indexers++;
        c.bank_split_layer = (int)(c.num_layers / 2) - 1; // 38 for 78 layers (~188 GiB Bank 0, ~202 GiB Bank 1)
        return true;
    }

    bool load(MMContext* ctx, MMPipeline* first_touch_pso,
              const std::string& model_dir, const std::string& mtp_dir_opt = "") {
        if (!parse_config(model_dir, cfg)) {
            fprintf(stderr, "[weights] Failed to parse config.json in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights] Config: H=%u L=%u (dense=%u, moe=%u x %uE top%u) V=%u idx_full=%u/%u split=%d\n",
                cfg.hidden_size, cfg.num_layers, cfg.first_k_dense,
                cfg.num_layers - cfg.first_k_dense, cfg.n_routed_experts, cfg.top_k,
                cfg.vocab_size, cfg.num_full_indexers, cfg.num_layers, cfg.bank_split_layer);

        // Discover all safetensors files in model_dir (+ optional external MTP dir)
        ergo::SafetensorsIndex repo;
        if (!repo.load_directory(model_dir)) {
            fprintf(stderr, "[weights] Failed to open safetensors in %s\n", model_dir.c_str());
            return false;
        }
        auto lookup = [](const ergo::SafetensorsIndex& idx, const std::string& name) -> const ergo::TensorInfo* {
            auto it = idx.tensors.find(name);
            return (it != idx.tensors.end()) ? &it->second : nullptr;
        };
        ergo::SafetensorsIndex mtp_repo;
        bool use_ext_mtp = false;
        bool disable_mtp = (getenv("GLM53_NO_MTP") && atoi(getenv("GLM53_NO_MTP")) == 1);
        if (!disable_mtp) {
            if (lookup(repo, "mtp.eh_proj.weight") != nullptr) {
                has_mtp = true;
            } else {
                std::string mdir = mtp_dir_opt;
                if (mdir.empty()) {
                    const char* env_m = getenv("GLM53_MTP_DIR");
                    if (env_m && env_m[0]) mdir = env_m;
                }
                if (mdir.empty()) {
                    std::filesystem::path p(model_dir);
                    std::filesystem::path sib = p.parent_path() / "GLM-5.3-MTP-MLX";
                    if (std::filesystem::exists(sib)) mdir = sib.string();
                }
                if (!mdir.empty() && mtp_repo.load_directory(mdir) && lookup(mtp_repo, "mtp.eh_proj.weight") != nullptr) {
                    has_mtp = true;
                    use_ext_mtp = true;
                    fprintf(stderr, "[weights] Loaded external MTP head from %s\n", mdir.c_str());
                }
            }
        }

        // Open unique file paths for Direct-DMA pread with F_NOCACHE (prevents 395 GiB macOS UBC double-caching!)
        std::vector<std::string> file_paths;
        std::unordered_map<std::string, int> path_to_idx;
        auto get_fd_idx = [&](const std::string& p) -> int {
            auto it = path_to_idx.find(p);
            if (it != path_to_idx.end()) return it->second;
            int id = (int)file_paths.size();
            path_to_idx[p] = id;
            file_paths.push_back(p);
            return id;
        };

        // Two arenas with exact total_hint (eliminates ~6-14 GiB of unused slab tail!)
        bool single_bank = !(getenv("GLM53_SINGLE_BANK") && atoi(getenv("GLM53_SINGLE_BANK")) == 0);
        if (single_bank) cfg.bank_split_layer = (int)cfg.num_layers;
        bool need_draft_head = has_mtp && (getenv("GLM53_DRAFT_FULL") && atoi(getenv("GLM53_DRAFT_FULL")) == 0);
        size_t est_shared = 0, est_weight = 0;
        for (const auto& kv : repo.tensors) {
            if (kv.first.rfind("model.embed_tokens.", 0) == 0 ||
                kv.first.rfind("lm_head.", 0) == 0 ||
                kv.first == "model.norm.weight") {
                est_shared += kv.second.nbytes;
            } else {
                est_weight += kv.second.nbytes;
            }
        }
        if (use_ext_mtp) {
            for (const auto& kv : mtp_repo.tensors) est_weight += kv.second.nbytes;
        }
        if (need_draft_head) est_shared += (size_t)260 * 1024 * 1024;
        // Pad slightly for 4K alignments + BF16->F32 router biases
        est_shared += 32ull * 1024 * 1024;
        est_weight += 128ull * 1024 * 1024;
        weight_arena = new ergo::MetalArena(ctx, 16ull << 30, single_bank ? est_weight : 0, false, !single_bank);
        shared_arena = new ergo::MetalArena(ctx, 2ull << 30, est_shared, false, false);

        std::vector<LoadJob> jobs;
        jobs.reserve(4096);

        auto find_t = [&](const std::string& name, bool from_mtp) -> const ergo::TensorInfo* {
            if (from_mtp && use_ext_mtp) return lookup(mtp_repo, name);
            return lookup(repo, name);
        };

        auto sched_raw = [&](ergo::MetalArena* ar, const std::string& name, bool from_mtp, bool to_f32 = false) -> ergo::Slice {
            const auto* ti = find_t(name, from_mtp);
            if (!ti) {
                fprintf(stderr, "[weights] FATAL: missing tensor '%s'\n", name.c_str());
                std::abort();
            }
            bool conv = to_f32 && (ti->dtype == "BF16");
            size_t dst_bytes = conv ? (ti->nbytes * 2ull) : ti->nbytes;
            ergo::Slice sl = ar->alloc(dst_bytes);
            jobs.push_back(LoadJob{get_fd_idx(ti->file_path), ti->file_offset, ti->nbytes, sl.cpu_ptr, conv});
            return sl;
        };

        auto sched_q4 = [&](ergo::MetalArena* ar, const std::string& prefix, uint32_t N, uint32_t K, bool from_mtp) -> Q4Mat {
            Q4Mat m;
            m.N = N; m.K = K;
            m.w = sched_raw(ar, prefix + ".weight", from_mtp).gpu_addr;
            m.s = sched_raw(ar, prefix + ".scales", from_mtp).gpu_addr;
            m.b = sched_raw(ar, prefix + ".biases", from_mtp).gpu_addr;
            return m;
        };

        auto sched_q4_batched = [&](ergo::MetalArena* ar, const std::string& prefix, uint32_t E, uint32_t N, uint32_t K, bool from_mtp) -> Q4Batched {
            Q4Batched m;
            m.E = E; m.N = N; m.K = K;
            m.w = sched_raw(ar, prefix + ".weight", from_mtp).gpu_addr;
            m.s = sched_raw(ar, prefix + ".scales", from_mtp).gpu_addr;
            m.b = sched_raw(ar, prefix + ".biases", from_mtp).gpu_addr;
            return m;
        };

        // Fuse multiple Q4 matrices vertically (concatenated along N) directly during Direct-DMA pread!
        auto sched_q4_concat = [&](ergo::MetalArena* ar, const std::vector<std::string>& prefixes, uint32_t K, bool from_mtp) -> Q4Mat {
            size_t tot_w = 0, tot_s = 0, tot_b = 0;
            uint32_t tot_N = 0;
            std::vector<const ergo::TensorInfo*> tw, ts, tb;
            for (const auto& pref : prefixes) {
                const auto* iw = find_t(pref + ".weight", from_mtp);
                const auto* is = find_t(pref + ".scales", from_mtp);
                const auto* ib = find_t(pref + ".biases", from_mtp);
                if (!iw || !is || !ib) {
                    fprintf(stderr, "[weights] FATAL: missing concat Q4 '%s'\n", pref.c_str());
                    std::abort();
                }
                tw.push_back(iw); ts.push_back(is); tb.push_back(ib);
                tot_w += iw->nbytes; tot_s += is->nbytes; tot_b += ib->nbytes;
                tot_N += (uint32_t)iw->shape[0];
            }
            ergo::Slice sw = ar->alloc(tot_w);
            ergo::Slice ss = ar->alloc(tot_s);
            ergo::Slice sb = ar->alloc(tot_b);
            size_t ow = 0, os = 0, ob = 0;
            for (size_t i = 0; i < prefixes.size(); ++i) {
                jobs.push_back(LoadJob{get_fd_idx(tw[i]->file_path), tw[i]->file_offset, tw[i]->nbytes, (uint8_t*)sw.cpu_ptr + ow, false});
                jobs.push_back(LoadJob{get_fd_idx(ts[i]->file_path), ts[i]->file_offset, ts[i]->nbytes, (uint8_t*)ss.cpu_ptr + os, false});
                jobs.push_back(LoadJob{get_fd_idx(tb[i]->file_path), tb[i]->file_offset, tb[i]->nbytes, (uint8_t*)sb.cpu_ptr + ob, false});
                ow += tw[i]->nbytes; os += ts[i]->nbytes; ob += tb[i]->nbytes;
            }
            return Q4Mat{sw.gpu_addr, ss.gpu_addr, sb.gpu_addr, tot_N, K};
        };

        // 1. Shared residency: embed_tokens, final_norm, lm_head, draft_lm_head (~1.3 GiB total)
        embed_tokens = sched_q4(shared_arena, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size, false);
        final_norm = sched_raw(shared_arena, "model.norm.weight", false).gpu_addr;
        const auto* lm_w_ti = find_t("lm_head.weight", false);
        const auto* lm_s_ti = find_t("lm_head.scales", false);
        const auto* lm_b_ti = find_t("lm_head.biases", false);
        ergo::Slice lm_w_sl = shared_arena->alloc(lm_w_ti->nbytes);
        ergo::Slice lm_s_sl = shared_arena->alloc(lm_s_ti->nbytes);
        ergo::Slice lm_b_sl = shared_arena->alloc(lm_b_ti->nbytes);
        jobs.push_back(LoadJob{get_fd_idx(lm_w_ti->file_path), lm_w_ti->file_offset, lm_w_ti->nbytes, lm_w_sl.cpu_ptr, false});
        jobs.push_back(LoadJob{get_fd_idx(lm_s_ti->file_path), lm_s_ti->file_offset, lm_s_ti->nbytes, lm_s_sl.cpu_ptr, false});
        jobs.push_back(LoadJob{get_fd_idx(lm_b_ti->file_path), lm_b_ti->file_offset, lm_b_ti->nbytes, lm_b_sl.cpu_ptr, false});
        lm_head = Q4Mat{lm_w_sl.gpu_addr, lm_s_sl.gpu_addr, lm_b_sl.gpu_addr, cfg.vocab_size, cfg.hidden_size};

        if (need_draft_head) {
            if (const char* env_dl = getenv("GLM53_DRAFT_V")) {
                uint32_t v = (uint32_t)atoi(env_dl);
                if (v >= 16384 && v <= cfg.vocab_size) draft_head_lo = v;
            }
            if (draft_head_lo + draft_head_hi > cfg.vocab_size) {
                draft_head_lo = cfg.vocab_size;
                draft_head_hi = 0;
            }
            draft_head_rows = draft_head_lo + draft_head_hi;
            size_t row_w = (cfg.hidden_size / 8u) * 4u;
            size_t row_sb = (cfg.hidden_size / 64u) * 2u;
            draft_lm_head_w_s = shared_arena->alloc((size_t)draft_head_rows * row_w);
            draft_lm_head_s_s = shared_arena->alloc((size_t)draft_head_rows * row_sb);
            draft_lm_head_b_s = shared_arena->alloc((size_t)draft_head_rows * row_sb);
            draft_lm_head = Q4Mat{draft_lm_head_w_s.gpu_addr, draft_lm_head_s_s.gpu_addr, draft_lm_head_b_s.gpu_addr,
                                  draft_head_rows, cfg.hidden_size};
        } else {
            draft_head_rows = 0;
        }

        // Helper to schedule one GlmMoeDsa layer
        auto sched_layer = [&](LayerWeights& lw, const std::string& pfx, int idx, int bank,
                               bool is_moe, bool has_idx, int idx_slot, bool from_mtp) {
            lw.layer_idx = idx;
            lw.bank = bank;
            lw.is_moe = is_moe;
            lw.has_indexer = has_idx;
            lw.indexer_slot = idx_slot;

            lw.input_norm = sched_raw(weight_arena, pfx + "input_layernorm.weight", from_mtp).gpu_addr;
            lw.post_norm  = sched_raw(weight_arena, pfx + "post_attention_layernorm.weight", from_mtp).gpu_addr;

            std::string ap = pfx + "self_attn.";
            if (has_idx) {
                lw.x_proj = sched_q4_concat(weight_arena, {
                    ap + "q_a_proj", ap + "kv_a_proj_with_mqa",
                    ap + "indexer.wk", ap + "indexer.weights_proj"
                }, cfg.hidden_size, from_mtp);
                lw.idx_wq_b = sched_q4(weight_arena, ap + "indexer.wq_b", cfg.idx_heads * cfg.idx_head_dim, cfg.q_lora_rank, from_mtp);
                lw.idx_k_norm_w = sched_raw(weight_arena, ap + "indexer.k_norm.weight", from_mtp).gpu_addr;
                lw.idx_k_norm_b = sched_raw(weight_arena, ap + "indexer.k_norm.bias", from_mtp).gpu_addr;
            } else {
                lw.x_proj = sched_q4_concat(weight_arena, {
                    ap + "q_a_proj", ap + "kv_a_proj_with_mqa"
                }, cfg.hidden_size, from_mtp);
            }
            lw.q_a_norm    = sched_raw(weight_arena, ap + "q_a_layernorm.weight", from_mtp).gpu_addr;
            lw.kv_a_norm   = sched_raw(weight_arena, ap + "kv_a_layernorm.weight", from_mtp).gpu_addr;
            lw.q_b_proj    = sched_q4(weight_arena, ap + "q_b_proj", cfg.num_heads * (cfg.qk_nope_dim + cfg.qk_rope_dim), cfg.q_lora_rank, from_mtp);
            lw.embed_q     = sched_q4_batched(weight_arena, ap + "embed_q", cfg.num_heads, cfg.kv_lora_rank, cfg.qk_nope_dim, from_mtp);
            lw.unembed_out = sched_q4_batched(weight_arena, ap + "unembed_out", cfg.num_heads, cfg.v_head_dim, cfg.kv_lora_rank, from_mtp);
            lw.o_proj      = sched_q4(weight_arena, ap + "o_proj", cfg.hidden_size, cfg.num_heads * cfg.v_head_dim, from_mtp);

            std::string mp = pfx + "mlp.";
            if (!is_moe) {
                lw.dense_gate_up = sched_q4_concat(weight_arena, {mp + "gate_proj", mp + "up_proj"}, cfg.hidden_size, from_mtp);
                lw.dense_down    = sched_q4(weight_arena, mp + "down_proj", cfg.hidden_size, cfg.dense_inter, from_mtp);
            } else {
                lw.moe_gate_w    = sched_raw(weight_arena, mp + "gate.weight", from_mtp).gpu_addr;
                lw.moe_gate_bias = sched_raw(weight_arena, mp + "gate.e_score_correction_bias", from_mtp, /*to_f32=*/true).gpu_addr;
                lw.shared_gate_up = sched_q4_concat(weight_arena, {mp + "shared_experts.gate_proj", mp + "shared_experts.up_proj"}, cfg.hidden_size, from_mtp);
                lw.shared_down    = sched_q4(weight_arena, mp + "shared_experts.down_proj", cfg.hidden_size, cfg.moe_inter, from_mtp);
                lw.sw_gate = sched_q4_batched(weight_arena, mp + "switch_mlp.gate_proj", cfg.n_routed_experts, cfg.moe_inter, cfg.hidden_size, from_mtp);
                lw.sw_up   = sched_q4_batched(weight_arena, mp + "switch_mlp.up_proj", cfg.n_routed_experts, cfg.moe_inter, cfg.hidden_size, from_mtp);
                lw.sw_down = sched_q4_batched(weight_arena, mp + "switch_mlp.down_proj", cfg.n_routed_experts, cfg.hidden_size, cfg.moe_inter, from_mtp);
            }
        };

        // 2. Main 78 layers across Bank 0 (layers 0..37, ~188 GiB) and Bank 1 (layers 38..77, ~202 GiB)
        layers.resize(cfg.num_layers);
        int idx_slot = 0;
        weight_arena->set_bank(0, 192ull << 30);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            int bank = ((int)l < cfg.bank_split_layer) ? 0 : 1;
            if ((int)l == cfg.bank_split_layer) {
                weight_arena->set_bank(1, 208ull << 30);
            }
            bool is_moe = (l >= cfg.first_k_dense);
            bool has_idx = cfg.indexer_full[l];
            int slot = has_idx ? idx_slot++ : -1;
            sched_layer(layers[l], "model.layers." + std::to_string(l) + ".", (int)l, bank, is_moe, has_idx, slot, false);
        }

        // 3. Embedded/external MTP layer in Bank 2 (or Bank 0 in single_bank mode!)
        if (has_mtp) {
            int mtp_bank = single_bank ? 0 : 2;
            if (!single_bank) weight_arena->set_bank(2, 6ull << 30);
            mtp_enorm   = sched_raw(weight_arena, "mtp.enorm.weight", true).gpu_addr;
            mtp_hnorm   = sched_raw(weight_arena, "mtp.hnorm.weight", true).gpu_addr;
            mtp_norm    = sched_raw(weight_arena, "mtp.shared_head_norm.weight", true).gpu_addr;
            mtp_eh_proj = sched_q4(weight_arena, "mtp.eh_proj", cfg.hidden_size, cfg.hidden_size * 2u, true);
            sched_layer(mtp_layer, "mtp.", (int)cfg.num_layers, mtp_bank, true, true, idx_slot++, true);
        }

        // 4. Commit residency sets & GPU UltraFusion first-touch page stripe BEFORE CPU pread!
        shared_arena->commit_and_first_touch(first_touch_pso);
        weight_arena->commit_and_first_touch(first_touch_pso);

        // 5. Execute 16-thread Direct-DMA F_NOCACHE parallel pread!
        std::vector<int> fds(file_paths.size(), -1);
        for (size_t i = 0; i < file_paths.size(); ++i) {
            fds[i] = ::open(file_paths[i].c_str(), O_RDONLY);
            if (fds[i] < 0) {
                fprintf(stderr, "[weights] FATAL: open(%s) failed\n", file_paths[i].c_str());
                return false;
            }
            ergo::SafetensorsIndex::configure_direct_io(fds[i]);
        }

        std::atomic<size_t> next_job{0};
        std::atomic<bool> failed{false};
        int n_threads = 16;
        if (const char* nt = getenv("GLM53_LOAD_THREADS")) {
            int v = atoi(nt);
            if (v >= 1 && v <= 32) n_threads = v;
        }

        auto worker = [&]() {
            ergo::SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
            while (true) {
                size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
                if (j >= jobs.size()) break;
                const auto& jb = jobs[j];
                int fd = fds[jb.fd_idx];
                if (jb.bf16_to_f32) {
                    std::vector<uint16_t> tmp(jb.nbytes / 2u);
                    if (!ergo::SafetensorsIndex::pread_exact(fd, tmp.data(), jb.nbytes, jb.file_off, bounce)) {
                        failed.store(true); break;
                    }
                    float* dst_f = (float*)jb.dst;
                    for (size_t k = 0; k < tmp.size(); ++k) {
                        uint32_t bits = (uint32_t)tmp[k] << 16;
                        float fv; memcpy(&fv, &bits, 4);
                        dst_f[k] = fv;
                    }
                } else {
                    if (!ergo::SafetensorsIndex::pread_exact(fd, jb.dst, jb.nbytes, jb.file_off, bounce)) {
                        failed.store(true); break;
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve((size_t)n_threads);
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        for (int fd : fds) if (fd >= 0) ::close(fd);

        if (failed.load()) {
            fprintf(stderr, "[weights] FATAL: pread error during Direct-DMA load\n");
            return false;
        }

        // Populate SLC-resident lossless draft_lm_head from lm_head
        if (has_mtp && draft_head_rows > 0) {
            size_t row_w = (cfg.hidden_size / 8u) * 4u;
            size_t row_sb = (cfg.hidden_size / 64u) * 2u;
            memcpy(draft_lm_head_w_s.cpu_ptr, lm_w_sl.cpu_ptr, (size_t)draft_head_lo * row_w);
            memcpy(draft_lm_head_s_s.cpu_ptr, lm_s_sl.cpu_ptr, (size_t)draft_head_lo * row_sb);
            memcpy(draft_lm_head_b_s.cpu_ptr, lm_b_sl.cpu_ptr, (size_t)draft_head_lo * row_sb);
            if (draft_head_hi > 0) {
                size_t hi_start = cfg.vocab_size - draft_head_hi;
                memcpy((uint8_t*)draft_lm_head_w_s.cpu_ptr + (size_t)draft_head_lo * row_w,
                       (uint8_t*)lm_w_sl.cpu_ptr + hi_start * row_w, (size_t)draft_head_hi * row_w);
                memcpy((uint8_t*)draft_lm_head_s_s.cpu_ptr + (size_t)draft_head_lo * row_sb,
                       (uint8_t*)lm_s_sl.cpu_ptr + hi_start * row_sb, (size_t)draft_head_hi * row_sb);
                memcpy((uint8_t*)draft_lm_head_b_s.cpu_ptr + (size_t)draft_head_lo * row_sb,
                       (uint8_t*)lm_b_sl.cpu_ptr + hi_start * row_sb, (size_t)draft_head_hi * row_sb);
            }
        }

        double w_gib = (double)weight_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0);
        double s_gib = (double)shared_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr, "[weights] Loaded %.2f GiB weights (3-bank) + %.2f GiB shared (%zu slabs, MTP=%s, draft_V=%u)\n",
                w_gib, s_gib, weight_arena->num_slabs() + shared_arena->num_slabs(),
                has_mtp ? "ON" : "OFF", draft_head_rows);
        return true;
    }

    // Map draft_lm_head row index -> full vocab token ID
    inline int32_t draft_row_to_vocab(int32_t row) const {
        if ((uint32_t)row < draft_head_lo) return row;
        return (int32_t)(cfg.vocab_size - draft_head_hi) + (row - (int32_t)draft_head_lo);
    }
};

} // namespace glm53
