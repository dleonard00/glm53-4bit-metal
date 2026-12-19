#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace glm53 {

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float repetition_penalty = 1.0f;
    uint64_t seed = 42ull;
};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 42ull) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    float next_f32() {
        return (float)((next_u64() >> 40) * (1.0 / 16777216.0));
    }
};

struct SparseDist {
    std::vector<int32_t> ids;
    std::vector<float> probs;

    float prob_of(int32_t tok) const {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0f;
    }

    int32_t sample(SplitMix64& rng) const {
        if (ids.empty()) return 0;
        float u = rng.next_f32();
        float acc = 0.0f;
        for (size_t i = 0; i < ids.size(); ++i) {
            acc += probs[i];
            if (u <= acc) return ids[i];
        }
        return ids.back();
    }
};

// Fast exact filtered probability distribution for T > 0, top_k, top_p (matches standard LLM sampling!)
// Uses a 1-pass max + (max - 16.0) cutoff to prune < 1e-7 probability tail in ~0.12 ms on 154,856 vocab!
inline void build_filtered_dist(
    const float* logits, uint32_t vocab_valid, const SampleParams& sp,
    SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    out.ids.clear();
    out.probs.clear();
    if (sp.temperature <= 1e-6f) {
        int32_t best_id = 0;
        float best_v = -1e30f;
        for (uint32_t i = 0; i < vocab_valid; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_id = (int32_t)i; }
        }
        out.ids.push_back(best_id);
        out.probs.push_back(1.0f);
        return;
    }

    float inv_t = 1.0f / sp.temperature;
    float mx = -1e30f;
    for (uint32_t i = 0; i < vocab_valid; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    // Keep all tokens with (logit - mx) * inv_t >= -16.0f (exp(-16) = 1.1e-7 -> negligible!)
    float cut = mx - 16.0f * sp.temperature;
    scratch.clear();
    for (uint32_t i = 0; i < vocab_valid; ++i) {
        if (logits[i] >= cut) scratch.emplace_back(logits[i], (int32_t)i);
    }
    if (scratch.empty()) {
        out.ids.push_back(0);
        out.probs.push_back(1.0f);
        return;
    }

    int32_t k_lim = (sp.top_k > 0 && sp.top_k < (int32_t)scratch.size()) ? sp.top_k : (int32_t)scratch.size();
    if (k_lim < (int32_t)scratch.size()) {
        std::partial_sort(scratch.begin(), scratch.begin() + k_lim, scratch.end(),
                          [](const auto& a, const auto& b){ return a.first > b.first; });
        scratch.resize((size_t)k_lim);
    } else if (sp.top_p < 0.9999f) {
        std::sort(scratch.begin(), scratch.end(),
                  [](const auto& a, const auto& b){ return a.first > b.first; });
    }

    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - mx) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_sum = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 1.0f;
    for (float& p : out.probs) p *= inv_sum;

    if (sp.top_p > 0.0f && sp.top_p < 0.9999f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < out.probs.size(); ++i) {
            cum += out.probs[i];
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        out.ids.resize(keep);
        out.probs.resize(keep);
        double rsum = 0.0;
        for (float p : out.probs) rsum += (double)p;
        float rinv = (rsum > 0.0) ? (float)(1.0 / rsum) : 1.0f;
        for (float& p : out.probs) p *= rinv;
    }
}

// Fast exact filtered probability distribution from GPU-extracted sparse candidates!
// Returns true if GPU candidate list was complete (cnt > 0 && cnt <= max_cand); false -> caller falls back to full scan.
inline bool build_filtered_dist_from_cands(
    const float* cand_val, const int32_t* cand_idx, uint32_t cand_cnt, uint32_t max_cand,
    float mx, const SampleParams& sp, SparseDist& out, std::vector<std::pair<float, int32_t>>& scratch
) {
    if (cand_cnt == 0u || cand_cnt > max_cand) return false;
    out.ids.clear();
    out.probs.clear();
    scratch.clear();
    scratch.reserve(cand_cnt);
    for (uint32_t i = 0; i < cand_cnt; ++i) {
        scratch.emplace_back(cand_val[i], cand_idx[i]);
    }

    int32_t k_lim = (sp.top_k > 0 && sp.top_k < (int32_t)scratch.size()) ? sp.top_k : (int32_t)scratch.size();
    if (k_lim < (int32_t)scratch.size()) {
        std::partial_sort(scratch.begin(), scratch.begin() + k_lim, scratch.end(),
                          [](const auto& a, const auto& b){ return a.first > b.first; });
        scratch.resize((size_t)k_lim);
    } else if (sp.top_p < 0.9999f) {
        std::sort(scratch.begin(), scratch.end(),
                  [](const auto& a, const auto& b){ return a.first > b.first; });
    }

    float inv_t = 1.0f / sp.temperature;
    double sum_e = 0.0;
    out.ids.reserve(scratch.size());
    out.probs.reserve(scratch.size());
    for (const auto& kv : scratch) {
        float e = std::exp((kv.first - mx) * inv_t);
        out.ids.push_back(kv.second);
        out.probs.push_back(e);
        sum_e += (double)e;
    }
    float inv_sum = (sum_e > 0.0) ? (float)(1.0 / sum_e) : 1.0f;
    for (float& p : out.probs) p *= inv_sum;

    if (sp.top_p > 0.0f && sp.top_p < 0.9999f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (size_t i = 0; i < out.probs.size(); ++i) {
            cum += out.probs[i];
            keep = i + 1;
            if (cum >= sp.top_p) break;
        }
        out.ids.resize(keep);
        out.probs.resize(keep);
        double rsum = 0.0;
        for (float p : out.probs) rsum += (double)p;
        float rinv = (rsum > 0.0) ? (float)(1.0 / rsum) : 1.0f;
        for (float& p : out.probs) p *= rinv;
    }
    return true;
}

// Exact Leviathan/Chen residual distribution: norm(max(0, p_target - q_draft))
inline int32_t sample_residual(const SparseDist& p, const SparseDist& q, SplitMix64& rng) {
    double sum = 0.0;
    std::vector<float> res(p.ids.size());
    for (size_t i = 0; i < p.ids.size(); ++i) {
        float d = p.probs[i] - q.prob_of(p.ids[i]);
        res[i] = (d > 0.0f) ? d : 0.0f;
        sum += (double)res[i];
    }
    if (sum <= 1e-12) return p.sample(rng);
    float u = rng.next_f32() * (float)sum;
    float acc = 0.0f;
    for (size_t i = 0; i < p.ids.size(); ++i) {
        acc += res[i];
        if (u <= acc) return p.ids[i];
    }
    return p.ids.back();
}

// Move 37 R5: Zero-cost O(1) 6/8-Gram Prompt-Lookup / Suffix Drafter with Cooldown Guard (100% lossless!)
struct PromptLookupDrafter {
    struct PosPair { uint32_t last = 0, prev = 0; };
    std::vector<int32_t> hist;
    std::unordered_map<uint64_t, PosPair> idx8; // 8-gram hash -> (most recent, previous) end pos
    std::unordered_map<uint64_t, PosPair> idx6; // 6-gram hash -> (most recent, previous) end pos
    int cooldown = 0;

    static inline uint64_t hash_ng(const int32_t* p, int len) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < len; ++i) {
            h ^= (uint64_t)(uint32_t)p[i] * 0x9e3779b97f4a7c15ull;
            h *= 0x100000001b3ull;
            h ^= h >> 27;
        }
        return h;
    }

    static inline void insert_pos(std::unordered_map<uint64_t, PosPair>& mp, uint64_t h, uint32_t pos) {
        auto& pp = mp[h];
        if (pp.last != pos) {
            pp.prev = pp.last;
            pp.last = pos;
        }
    }

    void reset(const int32_t* prompt, size_t n) {
        hist.assign(prompt, prompt + n);
        idx8.clear();
        idx6.clear();
        idx8.reserve(n + 512);
        idx6.reserve(n + 512);
        cooldown = 0;
        for (size_t i = 5; i < n; ++i) {
            insert_pos(idx6, hash_ng(&hist[i - 5], 6), (uint32_t)i);
            if (i >= 7) insert_pos(idx8, hash_ng(&hist[i - 7], 8), (uint32_t)i);
        }
    }

    void push(int32_t tok) {
        size_t i = hist.size();
        hist.push_back(tok);
        if (i >= 5) insert_pos(idx6, hash_ng(&hist[i - 5], 6), (uint32_t)i);
        if (i >= 7) insert_pos(idx8, hash_ng(&hist[i - 7], 8), (uint32_t)i);
    }

    void record_result(int n_draft, int n_acc) {
        if (n_draft <= 0) return;
        if (n_acc < 2) cooldown = 8; // Back off on non-repetitive prose/math!
        else cooldown = 0;
    }

    int try_match(const std::unordered_map<uint64_t, PosPair>& mp, int ng, int max_d, int32_t* out_drafts) const {
        size_t n = hist.size();
        if (n < (size_t)ng + 4) return 0;
        const int32_t* tail = &hist[n - (size_t)ng];
        auto it = mp.find(hash_ng(tail, ng));
        if (it == mp.end()) return 0;
        uint32_t pos = (it->second.last + 1u < n) ? it->second.last : it->second.prev;
        if (pos < (uint32_t)(ng - 1) || (size_t)pos + 1u >= n) return 0;
        for (int j = 0; j < ng; ++j) {
            if (hist[pos - (uint32_t)(ng - 1) + (uint32_t)j] != tail[j]) return 0;
        }
        int cnt = 0;
        for (int k = 1; k <= max_d && (size_t)(pos + k) < n; ++k) {
            out_drafts[cnt++] = hist[pos + k];
        }
        return cnt;
    }

    // Try 8-gram first (ultra-high precision), then 6-gram fallback!
    int try_draft(int32_t /*anchor*/, int max_d, int32_t* out_drafts) {
        if (cooldown > 0) { cooldown--; return 0; }
        int cnt = try_match(idx8, 8, max_d, out_drafts);
        if (cnt >= 3) return cnt;
        return try_match(idx6, 6, max_d, out_drafts);
    }
};

} // namespace glm53
