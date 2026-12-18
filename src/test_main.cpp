#include "engine.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

using namespace glm53;

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* env_model = getenv("MODEL_DIR");
    if (!env_model || !env_model[0]) env_model = getenv("GLM53_MODEL");
    std::string default_model = env_model ? std::string(env_model) : (std::string(getenv("HOME") ? getenv("HOME") : ".") + "/models/zhipu/GLM-5.3-4bit-MTP");
    std::string model_dir = (argc > 1) ? argv[1] : default_model;
    std::string metallib  = (argc > 2) ? argv[2] : "build/glm53_4bit.metallib";
    std::string mode      = (argc > 3) ? argv[3] : "all";

    Glm53Engine eng;
    EngineConfig cfg;
    cfg.enable_prefix_cache = false; // keep tests pure & deterministic
    if (!eng.init(model_dir, metallib, cfg)) {
        fprintf(stderr, "[test] Engine init FAILED\n");
        return 1;
    }

    // 1. Golden Raw Probe Parity Check vs Control 0 (mlx-lm 0.32.2)
    // Prompt: "What is 17 * 23? Answer:"
    // Expected MLX Top-5: [(220, 20.5), (320, 16.25), (576, 16.125), (362, 15.875), (101294, 15.5)]
    // Expected MLX 16 tokens: [220, 101294, 16, 13, 3555, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25, 220, 101294]
    const int32_t raw_prompt[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
    const int32_t expected_ar[16] = {220, 101294, 16, 13, 3555, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25, 220, 101294};

    {
        printf("\n=== 1. Golden Raw Probe Parity Check ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        int32_t tok0 = eng.prefill(0, raw_prompt, 10, sp);

        // Print Top-5 logits from prefill!
        const float* lg = (const float*)eng.b_logits.cpu_ptr;
        uint32_t V = eng.weights.cfg.vocab_size;
        std::vector<std::pair<float, int32_t>> top5;
        top5.reserve(16);
        for (uint32_t i = 0; i < V; ++i) {
            if (top5.size() < 5) {
                top5.emplace_back(lg[i], (int32_t)i);
                std::sort(top5.begin(), top5.end(), [](auto& a, auto& b){ return a.first > b.first; });
            } else if (lg[i] > top5.back().first) {
                top5.back() = {lg[i], (int32_t)i};
                std::sort(top5.begin(), top5.end(), [](auto& a, auto& b){ return a.first > b.first; });
            }
        }
        printf("  Top-5 logits: ");
        for (auto& kv : top5) printf("(%d, %.4f) ", kv.second, kv.first);
        printf("\n  Expected MLX: (220, 20.5000) (320, 16.2500) (576, 16.1250) (362, 15.8750) (101294, 15.5000)\n");

        std::vector<int32_t> ar_toks = {tok0};
        for (int i = 1; i < 16; ++i) ar_toks.push_back(eng.decode_step_ar(0));
        int match = 0;
        printf("  AR 16 toks:   [");
        for (int i = 0; i < 16; ++i) {
            if (ar_toks[i] == expected_ar[i]) match++;
            printf("%d%s", ar_toks[i], i < 15 ? ", " : "");
        }
        printf("]  (%d/16 exact vs MLX Control 0)\n", match);

        if (eng.weights.has_mtp) {
            int32_t m0 = eng.prefill(0, raw_prompt, 10, sp);
            std::vector<int32_t> mtp_toks = {m0};
            while ((int)mtp_toks.size() < 16) {
                int32_t buf[8];
                int n = eng.decode_step_mtp(0, buf, 16 - (int)mtp_toks.size(), 2);
                for (int i = 0; i < n; ++i) mtp_toks.push_back(buf[i]);
            }
            int mm = 0;
            printf("  MTP K=2 toks: [");
            for (int i = 0; i < 16; ++i) {
                if (mtp_toks[i] == ar_toks[i]) mm++;
                printf("%d%s", mtp_toks[i], i < 15 ? ", " : "");
            }
            printf("]  (%d/16 bit-exact AR == MTP)\n", mm);
        }
    }

    if (mode == "parity") return 0;

    if (mode == "stageprof") {
        printf("\n=== STAGE PROFILE (Layer 6, Full Indexer + MoE) ===\n");
        eng.profile_layer(6, 1, 100);
        eng.profile_layer(6, 3, 100);
        eng.profile_layer(6, 4, 100);
        eng.profile_layer(6, 5, 100);
        eng.profile_layer(6, 8, 100);
        for (int bm64 : {1, 0}) {
            for (int bn32 : {1, 0}) {
                eng.ecfg.nax_use_bm64 = (bm64 != 0);
                eng.ecfg.moe_pf_use_bn32 = (bn32 != 0);
                printf("--- Config: BM%d + MoE_BN%d ---\n", bm64 ? 64 : 128, bn32 ? 32 : 64);
                eng.profile_layer(6, 512, 0);
                eng.profile_layer(6, 2048, 0);
                eng.profile_layer(6, 2048, 2048);
            }
        }
        // Quick 4K cold prefill timing with winning default (BM64 + BN32)
        eng.ecfg.nax_use_bm64 = true;
        eng.ecfg.moe_pf_use_bn32 = true;
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = raw_prompt[i % 10];
        double t0 = now_s();
        eng.prefill(0, p4k.data(), 4096, sp);
        double dt = now_s() - t0;
        printf("\n  [4K Cold BM64+BN32] %.1f tok/s (%.2fs)\n", 4096.0 / dt, dt);
        return 0;
    }

    if (mode == "diag") {
        SampleParams sp; sp.temperature = 0.0f;
        printf("\n=== DIAG: B=1 AR (5 steps) ===\n");
        eng.prefill(0, raw_prompt, 10, sp);
        for (int i = 0; i < 5; ++i) eng.decode_step_ar(0);
        printf("\n=== DIAG: B=3 MTP K=2 (5 steps) ===\n");
        eng.prefill(0, raw_prompt, 10, sp);
        for (int i = 0; i < 5; ++i) { int32_t b[8]; eng.decode_step_mtp(0, b, 8, 2); }
        printf("\n=== DIAG: B=512 Prefill Chunk ===\n");
        std::vector<int32_t> p512(512);
        for (int i = 0; i < 512; ++i) p512[i] = raw_prompt[i % 10];
        double t0 = now_s();
        eng.prefill(0, p512.data(), 512, sp);
        double dt = now_s() - t0;
        printf("  512 tok prefill: %.1f tok/s (%.3fs)\n", 512.0 / dt, dt);
        return 0;
    }

    // 2. Decode Speed Sweep: AR (K=0), MTP K=1, K=2, K=3 (128 tokens each)
    {
        printf("\n=== 2. Decode Sweep (c1 T=0.0, 128 tokens) ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        int ks[] = {0, 1, 2, 3, 4};
        for (int k : ks) {
            if (k > 0 && !eng.weights.has_mtp) continue;
            eng.stats = StepStats{};
            eng.prefill(0, raw_prompt, 10, sp);
            double t0 = now_s();
            int gen = 0;
            while (gen < 128) {
                int32_t buf[8];
                int n = eng.decode_step_mtp(0, buf, 128 - gen, k);
                if (n <= 0) break;
                gen += n;
            }
            double dt = now_s() - t0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            double tps = gen / dt;
            double e_per_step = eng.stats.total_steps ? ((double)gen / eng.stats.total_steps) : 1.0;
            printf("  K=%d: %.2f tok/s (%.2fs, %d tok, %.2f tok/step, accept=%.1f%%)\n",
                   k, tps, dt, gen, e_per_step, acc);
        }
    }

    // 3. Concurrent c4 Sweep (AR vs Batched MTP K=1, 64 steps)
    {
        printf("\n=== 3. Concurrent c4 Sweep (64 steps) ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        uint32_t slots[4] = {0, 1, 2, 3};
        for (uint32_t s = 0; s < 4; ++s) eng.prefill(s, raw_prompt, 10, sp);
        double t0 = now_s();
        int32_t out4[4];
        for (int step = 0; step < 64; ++step) eng.decode_batch_ar(slots, 4, out4);
        double dt = now_s() - t0;
        printf("  c4 AR:        %.2f agg tok/s (%.2f tok/s/stream, %.2fs)\n", (64 * 4) / dt, 64 / dt, dt);

        if (eng.weights.has_mtp) {
            for (int mode_b : {0, 1}) {
                eng.ecfg.bayes_prune_mode = (mode_b != 0) ? 2 : 0;
                eng.ecfg.c4_mtp_k = (mode_b != 0) ? 2 : 1;
                for (uint32_t s = 0; s < 4; ++s) eng.prefill(s, raw_prompt, 10, sp);
                eng.stats = StepStats{};
                double tm0 = now_s();
                int total_t = 0;
                int32_t out4[4][4]; int cnts[4];
                for (int step = 0; step < 64; ++step) {
                    eng.decode_batch_mtp_bayes(slots, 4, out4, cnts);
                    for (int s = 0; s < 4; ++s) total_t += cnts[s];
                }
                double dtm = now_s() - tm0;
                double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
                printf("  c4 MTP %s: %.2f agg tok/s (%.2f tok/s/stream, %d tok in %.2fs, accept=%.1f%%)\n",
                       mode_b ? "Bayes R* K2" : "Fixed K=1  ",
                       total_t / dtm, (total_t / 4.0) / dtm, total_t, dtm, acc);
            }
        }
    }

    // 4. Cold Prefill Benchmark (4096 & 16384 tokens)
    {
        printf("\n=== 4. Cold Prefill (4K & 16K) ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        for (uint32_t plen : {4096u, 16384u}) {
            std::vector<int32_t> p(plen);
            for (uint32_t i = 0; i < plen; ++i) p[i] = raw_prompt[i % 10];
            double t0 = now_s();
            eng.prefill(0, p.data(), plen, sp);
            double dt = now_s() - t0;
            // Measure 32 decode tokens right after long prefill (tests sparse DSA Indexer top-2048!)
            double td0 = now_s();
            int gen = 0;
            while (gen < 32) {
                int32_t buf[8];
                int n = eng.decode_step_mtp(0, buf, 32 - gen, eng.weights.has_mtp ? 2 : 0);
                if (n <= 0) break;
                gen += n;
            }
            double dtd = now_s() - td0;
            printf("  %u tok prefill: %.1f tok/s (%.2fs) | post-pf dec (K=%d): %.2f tok/s\n",
                   plen, plen / dt, dt, eng.weights.has_mtp ? 2 : 0, gen / dtd);
        }
    }

    return 0;
}
