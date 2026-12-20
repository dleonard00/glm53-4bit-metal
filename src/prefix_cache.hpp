#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "metal_bridge.h"

namespace glm53 {

// Move 37 R3: Lazy GPU-Resident Prefix Cache Pool (2 LRU slots, ~1.84 GiB/slot -> ~3.68 GiB max, 0 GiB at startup!)
// Uses single-CB GPU DMA blits (mm_enc_copy_buf at ~750 GB/s -> ~2ms for 16K vs ~45ms CPU memcpy + page-faults!)
struct GpuPrefixSlot {
    bool valid = false;
    uint64_t lru_tick = 0;
    std::vector<int32_t> tokens;
    uint32_t n_tok = 0;
    uint32_t n_mtp = 0;
    size_t kv_base_off = 0;   // byte offset into pool_buf for n_kv layers
    size_t idx_base_off = 0;  // byte offset into pool_buf for n_idx layers
    std::vector<uint8_t> last_h;       // [H * 2] BF16 (h_norm of token n_tok-1 -> for exact-repeat zero-forward!)
    std::vector<uint8_t> penult_h;     // [H * 2] BF16 (h_norm of token n_tok-2 -> for T>0 exact or n_tok-1 sub-prefix!)
    int32_t exact_first_tok = -1;      // Deterministic greedy argmax token after tokens[0..n_tok-1]
};

class PrefixCache {
public:
    static constexpr uint32_t NUM_SLOTS = 2;

    ~PrefixCache() { release(nullptr); }

    void configure(uint32_t n_kv, uint32_t n_idx, uint32_t max_tok_per_slot = 19000u) {
        n_kv_ = n_kv;
        n_idx_ = n_idx;
        max_tok_ = max_tok_per_slot;
        kv_layer_stride_ = (size_t)max_tok_ * 576ull * 2ull;
        idx_layer_stride_ = (size_t)max_tok_ * 128ull * 2ull;
        slot_bytes_ = ((size_t)n_kv_ * kv_layer_stride_ + (size_t)n_idx_ * idx_layer_stride_ + 4095ull) & ~4095ull;
        slots_.assign(NUM_SLOTS, GpuPrefixSlot{});
        for (uint32_t i = 0; i < NUM_SLOTS; ++i) {
            slots_[i].kv_base_off = (size_t)i * slot_bytes_;
            slots_[i].idx_base_off = (size_t)i * slot_bytes_ + (size_t)n_kv_ * kv_layer_stride_;
        }
    }

    bool ensure_allocated(MMContext* ctx) {
        if (pool_buf_) return true;
        if (!ctx || slot_bytes_ == 0) return false;
        size_t total = (size_t)NUM_SLOTS * slot_bytes_;
        pool_buf_ = mm_buf_alloc(ctx, total);
        if (!pool_buf_) return false;
        mm_residency_commit(ctx);
        fprintf(stderr, "[prefix_cache] Lazy GPU pool allocated: %.2f GiB (%u slots x max %u toks)\n",
                total / 1073741824.0, NUM_SLOTS, max_tok_);
        return true;
    }

    void release(MMContext* ctx) {
        if (pool_buf_ && ctx) {
            mm_buf_free(ctx, pool_buf_);
        }
        pool_buf_ = nullptr;
        slots_.clear();
    }

    const GpuPrefixSlot* match(const int32_t* tokens, size_t len, uint32_t& out_match_len, bool allow_full_exact = false) {
        out_match_len = 0;
        if (!pool_buf_ || len < 2) return nullptr;
        int best = -1;
        uint32_t best_len = 0;
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            const auto& sl = slots_[i];
            if (!sl.valid || sl.n_tok == 0) continue;
            bool can_exact = allow_full_exact && sl.exact_first_tok >= 0 && (size_t)sl.n_tok == len && !sl.last_h.empty();
            uint32_t max_cmp = (uint32_t)std::min((size_t)sl.n_tok, can_exact ? len : (len - 1));
            if (max_cmp <= best_len) continue;
            uint32_t m = 0;
            while (m < max_cmp && sl.tokens[m] == tokens[m]) ++m;
            if ((m == sl.n_tok || m >= 64u) && m > best_len) {
                best_len = m;
                best = (int)i;
            }
        }
        if (best < 0) return nullptr;
        slots_[best].lru_tick = ++tick_;
        out_match_len = best_len;
        return &slots_[best];
    }

    // Pick slot for saving (reuse exact duplicate, else empty slot, else LRU slot)
    GpuPrefixSlot* acquire_slot(const int32_t* tokens, uint32_t n_tok) {
        if (n_tok == 0 || n_tok > max_tok_ || slots_.empty()) return nullptr;
        for (auto& sl : slots_) {
            if (sl.valid && sl.n_tok == n_tok &&
                std::memcmp(sl.tokens.data(), tokens, (size_t)n_tok * sizeof(int32_t)) == 0) {
                sl.lru_tick = ++tick_;
                return &sl;
            }
        }
        int pick = 0;
        uint64_t best_tick = UINT64_MAX;
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].valid) { pick = (int)i; break; }
            if (slots_[i].lru_tick < best_tick) { best_tick = slots_[i].lru_tick; pick = (int)i; }
        }
        slots_[pick].lru_tick = ++tick_;
        return &slots_[pick];
    }

    MMBuffer* pool_buf() const { return pool_buf_; }
    size_t kv_layer_stride() const { return kv_layer_stride_; }
    size_t idx_layer_stride() const { return idx_layer_stride_; }
    uint32_t max_tok() const { return max_tok_; }

private:
    MMBuffer* pool_buf_ = nullptr;
    uint32_t n_kv_ = 0;
    uint32_t n_idx_ = 0;
    uint32_t max_tok_ = 19000u;
    size_t kv_layer_stride_ = 0;
    size_t idx_layer_stride_ = 0;
    size_t slot_bytes_ = 0;
    uint64_t tick_ = 0;
    std::vector<GpuPrefixSlot> slots_;
};

} // namespace glm53
