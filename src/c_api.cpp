#include "engine.hpp"
#include <cstring>

extern "C" {

void* glm53_create(const char* model_dir, const char* metallib_path, uint32_t max_ctx, uint32_t max_slots) {
    auto* eng = new glm53::Glm53Engine();
    glm53::EngineConfig cfg;
    if (max_ctx > 0) cfg.max_ctx = max_ctx;
    if (max_slots > 0) cfg.max_slots = max_slots;
    if (!eng->init(model_dir, metallib_path, cfg)) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void glm53_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    eng->shutdown();
    delete eng;
}

int32_t glm53_prefill(void* handle, uint32_t slot, const int32_t* prompt_ids, uint32_t prompt_len,
                      float temperature, float top_p, int32_t top_k, uint64_t seed, uint32_t* out_cached_toks) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    glm53::SampleParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.seed = seed;
    return eng->prefill(slot, prompt_ids, prompt_len, sp, out_cached_toks);
}

void glm53_save_prefix(void* handle, uint32_t slot) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    eng->commit_pending_prefix_save(slot);
}

int glm53_decode_step(void* handle, uint32_t slot, int32_t* out_toks, int max_out, int k_override) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    return eng->decode_step_mtp(slot, out_toks, max_out, k_override);
}

int glm53_decode_batch_ar(void* handle, const uint32_t* slots, uint32_t n_active, int32_t* out_toks) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    return eng->decode_batch_ar(slots, n_active, out_toks) ? 0 : -1;
}

int glm53_decode_batch_mtp(void* handle, const uint32_t* slots, uint32_t n_active,
                           int32_t* out_toks_flat, int* out_counts) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    if (eng->ecfg.c4_mtp_k == 0 || !eng->weights.has_mtp) {
        int32_t tmp[4];
        if (!eng->decode_batch_ar(slots, n_active, tmp)) return -1;
        for (uint32_t i = 0; i < n_active; ++i) {
            out_toks_flat[4 * i] = tmp[i];
            out_counts[i] = 1;
        }
        return 0;
    }
    int32_t out4[4][4];
    int cnts[4];
    if (!eng->decode_batch_mtp_bayes(slots, n_active, out4, cnts)) return -1;
    for (uint32_t i = 0; i < n_active; ++i) {
        out_counts[i] = cnts[i];
        for (int j = 0; j < 4; ++j) {
            out_toks_flat[4 * i + j] = (j < cnts[i]) ? out4[i][j] : -1;
        }
    }
    return 0;
}

void glm53_get_stats(void* handle, uint64_t* out6) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    out6[0] = eng->stats.total_steps;
    out6[1] = eng->stats.total_tokens;
    out6[2] = eng->stats.mtp_drafted;
    out6[3] = eng->stats.mtp_accepted;
    out6[4] = eng->stats.prefix_hits;
    out6[5] = eng->stats.prefix_saved_toks;
}

uint32_t glm53_vocab_size(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->weights.cfg.vocab_size;
}

uint32_t glm53_max_ctx(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->ecfg.max_ctx;
}

int glm53_has_mtp(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->weights.has_mtp ? 1 : 0;
}

} // extern "C"
