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

    if (mode == "r8") {
        printf("\n=== MOVE 37 R8 PARITY & VERIFICATION SUITE ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        eng.ecfg.enable_prefix_cache = false;

        // 1. B = 32, 64, 96, 128 exact parity (R7 Ctrl vs R8 Winner)
        std::vector<int32_t> p128(128);
        for (uint32_t i = 0; i < 128; ++i) p128[i] = 1000 + (int32_t)((i * 53u + 7u) % 8000u);
        int b_pass = 0;
        for (uint32_t vb : {32u, 64u, 96u, 128u}) {
            eng.ecfg.r8_dense_bm64 = false; eng.ecfg.r8_sdpa_nax33 = false; eng.ecfg.r8_moe_3way = false;
            int32_t ref_tok = eng.prefill(0, p128.data(), vb, sp);
            eng.ecfg.r8_dense_bm64 = true; eng.ecfg.r8_sdpa_nax33 = true; eng.ecfg.r8_moe_3way = true;
            int32_t r8_tok = eng.prefill(0, p128.data(), vb, sp);
            bool ok = (r8_tok == ref_tok);
            if (ok) b_pass++;
            printf("  [B=%3u parity] ref=%d r8=%d (%s)\n", vb, ref_tok, r8_tok, ok ? "PASS" : "DIFF");
        }

        // 2. c1 2-CB Bank-2 Chained Draft exactness (64 tokens x 2 prompts)
        const int32_t c1_p1[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t c1_p2[] = {791, 2520, 315, 459, 6462, 13, 311, 2005, 264, 1511, 315, 5219, 304, 13325, 11, 358, 1205, 264, 729, 430, 5097, 264, 1160, 315, 15750, 323, 4780, 279, 5219, 449, 1022, 1020, 13};
        const int32_t* ps[2] = {c1_p1, c1_p2};
        uint32_t plens[2] = {10u, (uint32_t)(sizeof(c1_p2)/sizeof(c1_p2[0]))};
        int c1_m = 0, c1_tot = 0;
        for (int pi = 0; pi < 2; ++pi) {
            eng.ecfg.r8_c1_chain_mode = 0;
            int32_t t0 = eng.prefill(0, ps[pi], plens[pi], sp);
            std::vector<int32_t> s0 = {t0};
            while ((int)s0.size() < 64) { int32_t b[16]; int n = eng.decode_step_mtp(0, b, 64 - (int)s0.size()); for (int j=0;j<n;++j) s0.push_back(b[j]); }
            eng.ecfg.r8_c1_chain_mode = 1;
            int32_t t1 = eng.prefill(0, ps[pi], plens[pi], sp);
            std::vector<int32_t> s1 = {t1};
            while ((int)s1.size() < 64) { int32_t b[16]; int n = eng.decode_step_mtp(0, b, 64 - (int)s1.size()); for (int j=0;j<n;++j) s1.push_back(b[j]); }
            for (size_t j = 0; j < std::min(s0.size(), s1.size()); ++j) { if (s0[j] == s1[j]) c1_m++; c1_tot++; }
        }
        printf("  [c1 2-CB Chain parity] %d/%d (%s)\n", c1_m, c1_tot, c1_m == c1_tot ? "PASS" : "DIFF");
        printf("  [R8 SUITE SUMMARY] B32..128=%d/4 | c1_2CB=%d/%d | %s\n",
               b_pass, c1_m, c1_tot, (b_pass == 4 && c1_m == c1_tot) ? "ALL PASS" : "FAIL");
        return (b_pass == 4 && c1_m == c1_tot) ? 0 : 1;
    }

    if (mode == "r8prof") {
        printf("\n=== MOVE 37 R8 BASELINE PROFILE (L6 B=1..192 + LM_HEAD + 4K/16K + C16/C32) ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);
        eng.prefill(0, p4k.data(), 4096, sp);

        printf("\n--- 1. Layer 6 Decode/Verify Breakdown (real diverse activations, pos=128) ---\n");
        for (uint32_t B : {1u, 4u, 16u, 32u, 48u, 64u, 96u, 128u, 192u}) {
            eng.profile_layer(6, B, 128);
        }

        printf("\n--- 2. lm_head (N=154880, K=6144) Timing ---\n");
        for (uint32_t B : {1u, 4u, 16u, 32u, 48u, 64u, 96u}) {
            mm_cmd_set_bank(eng.ctx, 0);
            mm_cmd_begin(eng.ctx);
            mm_enc_begin(eng.ctx);
            eng.disp_q4(eng.b_h_norm.gpu_addr, eng.weights.lm_head, eng.b_logits.gpu_addr, B, 0u);
            mm_enc_end(eng.ctx);
            MMCommitTiming t{};
            mm_cmd_submit_and_wait(eng.ctx, &t);
            printf("  [lm_head B=%3u] gpu=%.2f ms\n", B, (t.gpu_end_ns - t.gpu_start_ns) / 1e6);
        }

        printf("\n--- 3. Layer 6 Prefill Breakdown (4K NonAbs vs Abs, 16K 2x8252) ---\n");
        eng.profile_layer(6, 4096, 0);
        eng.profile_r5_nonabs(6, 4096, 0);
        eng.profile_layer(6, 8252, 0);
        eng.profile_layer(6, 8252, 8252);

        printf("\n--- 4. Diverse c16 & c32 CLI Throughput (16 steps, 32 distinct prompts!) ---\n");
        eng.ecfg.r6_moe_split_th = 2; eng.ecfg.bayes_prune_mode = 2; eng.ecfg.c4_mtp_k = 3;
        std::vector<std::vector<int32_t>> p32(32);
        for (uint32_t s = 0; s < 32; ++s) {
            p32[s].resize(24);
            for (uint32_t j = 0; j < 24; ++j) p32[s][j] = 500 + (int32_t)(((s + 1u) * 197u + j * 41u) % 12000u);
        }
        for (uint32_t ns : {16u, 32u}) {
            uint32_t sls[32]; const int32_t* tptrs[32]; uint32_t lens[32]; SampleParams sps[32]; int32_t ftoks[32];
            for (uint32_t s = 0; s < ns; ++s) { sls[s] = s; tptrs[s] = p32[s].data(); lens[s] = 24u; sps[s] = sp; }
            double tp0 = now_s();
            eng.prefill_batch_cold(sls, tptrs, lens, sps, ns, ftoks);
            double dtp = (now_s() - tp0) * 1000.0;
            eng.stats = StepStats{};
            double tm0 = now_s(); int tot_t = 0;
            int32_t out_b[32][4]; int cnts[32];
            for (int step = 0; step < 16; ++step) {
                eng.decode_batch_mtp_bayes(sls, ns, out_b, cnts);
                for (uint32_t s = 0; s < ns; ++s) tot_t += cnts[s];
            }
            double dtm = now_s() - tm0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            printf("  [c%2u diverse32] pf_cold=%.1fms | %.2f agg tok/s (%.2f/s, %d tok in %.2fs, acc=%.1f%%)\n",
                   ns, dtp, tot_t / dtm, (tot_t / (double)ns) / dtm, tot_t, dtm, acc);
        }
        return 0;
    }

    if (mode == "w2prof") {
        printf("\n=== WAVE 2B+3 DECODE, SPLIT-K NAX, C4 K=3 & GPU PREFIX CACHE A/B ===\n");
        for (uint32_t mmin : {17u, 5u}) {
            eng.ecfg.nax_m16_min = mmin;
            printf("--- NAX_M16_MIN=%u (Split-K SK=4/8 on long-K) ---\n", mmin);
            eng.profile_layer(6, 4, 100);
            eng.profile_layer(6, 5, 100);
            eng.profile_layer(6, 8, 100);
            eng.profile_layer(6, 12, 100);
            eng.profile_layer(6, 16, 100);
        }
        eng.ecfg.nax_m16_min = 5u;
        eng.profile_layer(6, 4096, 4096);
        SampleParams sp; sp.temperature = 0.0f;
        printf("\n=== c1 Decode Sweep (128 tok, T=0.0 & T=0.6) ===\n");
        for (int k : {0, 3, 4}) {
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
            double e_per_step = eng.stats.total_steps ? ((double)gen / eng.stats.total_steps) : 1.0;
            printf("  T=0.0 K=%d: %.2f tok/s (%.2fs, %d tok, %.2f tok/step, accept=%.1f%%)\n",
                   k, gen / dt, dt, gen, e_per_step, acc);
        }
        {
            SampleParams sp06; sp06.temperature = 0.6f; sp06.seed = 12345;
            eng.stats = StepStats{};
            eng.prefill(0, raw_prompt, 10, sp06);
            double t0 = now_s();
            int gen = 0;
            while (gen < 128) {
                int32_t buf[8];
                int n = eng.decode_step_mtp(0, buf, 128 - gen, -1);
                if (n <= 0) break;
                gen += n;
            }
            double dt = now_s() - t0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            double e_per_step = eng.stats.total_steps ? ((double)gen / eng.stats.total_steps) : 1.0;
            printf("  T=0.6 Bay: %.2f tok/s (%.2fs, %d tok, %.2f tok/step, accept=%.1f%%)\n",
                   gen / dt, dt, gen, e_per_step, acc);
        }
        printf("\n=== c4 Concurrent Sweep (32 steps, diverse prompts!) ===\n");
        const int32_t p0[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t p1[] = {10445, 264, 4947, 13027, 4195, 315, 79565, 1667, 5047, 13};
        const int32_t p2[] = {849, 21435, 1246, 8162, 23244, 38126, 4944, 323, 14658, 13};
        const int32_t p3[] = {2028, 374, 264, 5977, 1023, 1419, 304, 15249, 389, 1495, 13};
        const int32_t* ps4[4] = {p0, p1, p2, p3};
        const uint32_t pl4[4] = {10, 10, 10, 11};
        uint32_t slots[4] = {0, 1, 2, 3};
        for (int m : {0, 1, 2}) {
            eng.ecfg.bayes_prune_mode = (m == 0) ? 0 : 2;
            eng.ecfg.c4_mtp_k = (m == 0) ? 0 : ((m == 1) ? 2 : 3);
            for (uint32_t s = 0; s < 4; ++s) eng.prefill(s, ps4[s], pl4[s], sp);
            eng.stats = StepStats{};
            double tm0 = now_s();
            int total_t = 0;
            int32_t out4[4][4]; int cnts[4];
            for (int step = 0; step < 32; ++step) {
                if (m == 0) {
                    int32_t o[4]; eng.decode_batch_ar(slots, 4, o);
                    total_t += 4;
                } else {
                    eng.decode_batch_mtp_bayes(slots, 4, out4, cnts);
                    for (int s = 0; s < 4; ++s) total_t += cnts[s];
                }
            }
            double dtm = now_s() - tm0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            printf("  c4 diverse %s: %.2f agg tok/s (%.2f/s, %d tok in %.2fs, acc=%.1f%%)\n",
                   m == 0 ? "AR       " : (m == 1 ? "Bayes K=2" : "Bayes K=3"),
                   total_t / dtm, (total_t / 4.0) / dtm, total_t, dtm, acc);
        }
        return 0;
    }

    if (mode == "spinab") {
        printf("\n=== WAVE 2: P-CORE DVFS SPIN-PINNING A/B + 4106/16504 PREFILL CHECK ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        const int32_t p0[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t p1[] = {10445, 264, 4947, 13027, 4195, 315, 79565, 1667, 5047, 13};
        const int32_t p2[] = {849, 21435, 1246, 8162, 23244, 38126, 4944, 323, 14658, 13};
        const int32_t p3[] = {2028, 374, 264, 5977, 1023, 1419, 304, 15249, 389, 1495, 13};
        const int32_t* ps4[4] = {p0, p1, p2, p3};
        const uint32_t pl4[4] = {10, 10, 10, 11};
        uint32_t slots[4] = {0, 1, 2, 3};

        const char* mnames[] = {"M0_legacy15ms", "M1_pure_wait ", "M2_full_spin ", "M3_adapt_tail"};
        int seq[] = {0, 1, 2, 3, 0};
        for (int sm : seq) {
            mm_set_spin_mode(sm);
            // c1 K=3 greedy (128 tok)
            eng.stats = StepStats{};
            eng.prefill(0, raw_prompt, 10, sp);
            double t0 = now_s();
            int gen = 0;
            while (gen < 128) {
                int32_t buf[8];
                int n = eng.decode_step_mtp(0, buf, 128 - gen, 3);
                if (n <= 0) break;
                gen += n;
            }
            double dt1 = now_s() - t0;
            // c4 diverse Bayes K=3 (24 steps)
            eng.ecfg.bayes_prune_mode = 2;
            eng.ecfg.c4_mtp_k = 3;
            for (uint32_t s = 0; s < 4; ++s) eng.prefill(s, ps4[s], pl4[s], sp);
            eng.stats = StepStats{};
            double t4 = now_s();
            int tot4 = 0;
            int32_t out4[4][4]; int cnts[4];
            for (int step = 0; step < 24; ++step) {
                eng.decode_batch_mtp_bayes(slots, 4, out4, cnts);
                for (int s = 0; s < 4; ++s) tot4 += cnts[s];
            }
            double dt4 = now_s() - t4;
            printf("  [%s] c1(K=3)=%.2f tok/s (%.2fs) | c4(div K=3)=%.2f agg tok/s (%.2fs, %d tok)\n",
                   mnames[sm], gen / dt1, dt1, tot4 / dt4, dt4, tot4);
        }

        // Verify exact qual_gate prompt lengths: 4106 (1-chunk non-abs!) and 16504 (2-chunk balanced 8252x2!)
        mm_set_spin_mode(3);
        for (uint32_t plen : {4106u, 16504u}) {
            std::vector<int32_t> p(plen);
            for (uint32_t i = 0; i < plen; ++i) p[i] = raw_prompt[i % 10];
            double t0 = now_s();
            eng.prefill(0, p.data(), plen, sp);
            double dt = now_s() - t0;
            printf("  [%u tok Cold] %.1f tok/s (%.2fs)\n", plen, plen / dt, dt);
        }
        return 0;
    }

    if (mode == "r7") {
        printf("\n=== MOVE 37 R7 CLI VERIFICATION: B=32/64/96 PARITY + LIVE-SLOT SUB-PREFIX + C32 ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);
        eng.ecfg.enable_prefix_cache = true;
        int32_t ref4 = eng.prefill(0, p4k.data(), 4096, sp);
        eng.mark_slot_idle(0);
        uint32_t cached_ex = 0;
        double t0 = now_s(); int32_t ex_tok = eng.prefill(0, p4k.data(), 4096, sp, &cached_ex); double dt_ex = (now_s() - t0) * 1000.0;
        eng.mark_slot_idle(0);
        std::vector<int32_t> p4k_edit = p4k;
        for (int i = 0; i < 8; ++i) p4k_edit[4088 + i] = 2000 + i;
        uint32_t cached_ed = 0;
        t0 = now_s(); int32_t ed_tok = eng.prefill(0, p4k_edit.data(), 4096, sp, &cached_ed); double dt_ed = (now_s() - t0) * 1000.0;
        eng.ecfg.enable_prefix_cache = false;
        int32_t ed_ref = eng.prefill(1, p4k_edit.data(), 4096, sp);
        eng.mark_slot_idle(0); eng.mark_slot_idle(1);
        printf("  [4K Live Exact] cached=%u/4096 | %.1f ms | %s\n", cached_ex, dt_ex, ex_tok==ref4?"PASS":"DIFF");
        printf("  [4K Live Edit ] cached=%u/4096 | %.1f ms | %s\n", cached_ed, dt_ed, ed_tok==ed_ref?"PASS":"DIFF");

        std::vector<int32_t> p96(96);
        for (uint32_t i = 0; i < 96; ++i) p96[i] = 1000 + (int32_t)((i * 53u + 7u) % 8000u);
        for (uint32_t vb : {32u, 64u, 96u}) {
            eng.ecfg.r6_moe_split_th = -1; int32_t r_bm = eng.prefill(0, p96.data(), vb, sp);
            eng.ecfg.r6_moe_split_th = 2;  int32_t r_sp = eng.prefill(0, p96.data(), vb, sp);
            printf("  [B=%2u parity] BM128=%d | R7_Split=%d (%s)\n", vb, r_bm, r_sp, r_sp==r_bm?"PASS":"DIFF");
        }
        eng.mark_slot_idle(0);

        eng.ecfg.r6_moe_split_th = 2; eng.ecfg.bayes_prune_mode = 2; eng.ecfg.c4_mtp_k = 3;
        const int32_t p0[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t p1[] = {10445, 264, 4947, 13027, 4195, 315, 79565, 1667, 5047, 13};
        const int32_t p2[] = {849, 21435, 1246, 8162, 23244, 38126, 4944, 323, 14658, 13};
        const int32_t p3[] = {2028, 374, 264, 5977, 1023, 1419, 304, 15249, 389, 1495, 13};
        const int32_t* ps4[4] = {p0, p1, p2, p3};
        const uint32_t pl4[4] = {10, 10, 10, 11};
        uint32_t sls[32]; const int32_t* tptrs[32]; uint32_t lens[32]; SampleParams sps[32]; int32_t ftoks[32];
        for (uint32_t s = 0; s < 32; ++s) { sls[s] = s; tptrs[s] = ps4[s & 3u]; lens[s] = pl4[s & 3u]; sps[s] = sp; }
        eng.prefill_batch_cold(sls, tptrs, lens, sps, 32, ftoks);
        eng.stats = StepStats{};
        double tm0 = now_s(); int tot_t = 0;
        int32_t out_b[32][4]; int cnts[32];
        for (int step = 0; step < 24; ++step) {
            eng.decode_batch_mtp_bayes(sls, 32, out_b, cnts);
            for (uint32_t s = 0; s < 32; ++s) tot_t += cnts[s];
        }
        double dtm = now_s() - tm0;
        double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
        printf("  [c32 Bayes K=3] %.2f agg tok/s (%.2f/s, %d tok in %.2fs, acc=%.1f%%)\n",
               tot_t / dtm, (tot_t / 32.0) / dtm, tot_t, dtm, acc);
        return 0;
    }

    if (mode == "r6w2") {
        printf("\n=== MOVE 37 R6 WAVE 2 A/B: SPLIT-K B=17..64 + NAX ABS/UNEMB + 2-WAY KB INDEXER + C4/C8/C16 ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096), p16k(16384);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);
        for (uint32_t i = 0; i < 16384; ++i) p16k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);

        // 1. 2-way kb Indexer A/B at 4K & 16K
        eng.ecfg.r6_idx_nax = false;
        double t4_0 = now_s(); int32_t r4 = eng.prefill(0, p4k.data(), 4096, sp); double dt4_r5 = now_s() - t4_0;
        double t16_0 = now_s(); int32_t r16 = eng.prefill(0, p16k.data(), 16384, sp); double dt16_r5 = now_s() - t16_0;
        eng.ecfg.r6_idx_nax = true;
        eng.profile_layer(6, 4096, 0);
        eng.profile_layer(6, 8252, 0);
        eng.profile_layer(6, 8252, 8252);
        double t4_1 = now_s(); int32_t g4 = eng.prefill(0, p4k.data(), 4096, sp); double dt4_r6 = now_s() - t4_1;
        double t16_1 = now_s(); int32_t g16 = eng.prefill(0, p16k.data(), 16384, sp); double dt16_r6 = now_s() - t16_1;
        printf("  [4K  E2E] R5=%.1f (%.2fs, %d) | R6_idx2=%.1f (%.2fs, %d, %s)\n", 4096.0/dt4_r5, dt4_r5, r4, 4096.0/dt4_r6, dt4_r6, g4, g4==r4?"PASS":"DIFF");
        printf("  [16K E2E] R5=%.1f (%.2fs, %d) | R6_idx2=%.1f (%.2fs, %d, %s)\n", 16384.0/dt16_r5, dt16_r5, r16, 16384.0/dt16_r6, dt16_r6, g16, g16==r16?"PASS":"DIFF");

        // 2. B=16..64 Split-K + NAX abs/unemb + Count-Split MoE profile + exact parity!
        printf("\n--- 2. B=16..64 Split-K + NAX abs/unemb + Count-Split th=2 Profile ---\n");
        eng.ecfg.r6_moe_split_th = 2;
        for (uint32_t vb : {16u, 24u, 32u, 48u, 64u}) eng.profile_layer(6, vb, 128);
        std::vector<int32_t> p64(64);
        for (uint32_t i = 0; i < 64; ++i) p64[i] = 1000 + (int32_t)((i * 53u + 7u) % 8000u);
        for (uint32_t vb : {32u, 64u}) {
            eng.ecfg.r6_moe_split_th = -1; int32_t r_bm = eng.prefill(0, p64.data(), vb, sp);
            eng.ecfg.r6_moe_split_th = 2;  int32_t r_sp = eng.prefill(0, p64.data(), vb, sp);
            printf("  [B=%2u parity] BM128=%d | R6_W2=%d (%s)\n", vb, r_bm, r_sp, r_sp==r_bm?"PASS":"DIFF");
        }

        // 3. c4 / c8 / c16 Diverse Throughput!
        printf("\n--- 3. c4 / c8 / c16 Diverse Throughput (R6 Wave 2!) ---\n");
        eng.ecfg.r6_moe_split_th = 2; eng.ecfg.bayes_prune_mode = 2; eng.ecfg.c4_mtp_k = 3;
        const int32_t p0[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t p1[] = {10445, 264, 4947, 13027, 4195, 315, 79565, 1667, 5047, 13};
        const int32_t p2[] = {849, 21435, 1246, 8162, 23244, 38126, 4944, 323, 14658, 13};
        const int32_t p3[] = {2028, 374, 264, 5977, 1023, 1419, 304, 15249, 389, 1495, 13};
        const int32_t* ps4[4] = {p0, p1, p2, p3};
        const uint32_t pl4[4] = {10, 10, 10, 11};
        for (uint32_t ns : {4u, 8u, 16u}) {
            uint32_t sls[16];
            for (uint32_t s = 0; s < ns; ++s) { sls[s] = s; eng.prefill(s, ps4[s & 3u], pl4[s & 3u], sp); }
            eng.stats = StepStats{};
            double tm0 = now_s(); int tot_t = 0;
            int32_t out_b[16][4]; int cnts[16];
            for (int step = 0; step < 24; ++step) {
                eng.decode_batch_mtp_bayes(sls, ns, out_b, cnts);
                for (uint32_t s = 0; s < ns; ++s) tot_t += cnts[s];
            }
            double dtm = now_s() - tm0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            printf("  [c%2u Bayes K=3] %.2f agg tok/s (%.2f/s, %d tok in %.2fs, acc=%.1f%%)\n",
                   ns, tot_t / dtm, (tot_t / (double)ns) / dtm, tot_t, dtm, acc);
        }
        return 0;
    }

    if (mode == "r6ab") {
        printf("\n=== MOVE 37 R6 WAVE 1 A/B: INDEXER 16R + 16K CHUNK0 NONABS + B=16..64 MOE SPLIT + C4/C8/C16 ===\n");
        SampleParams sp; sp.temperature = 0.0f;

        // 1. Indexer 16-row NAX A/B + 16K Chunk 0 Non-Absorbed A/B + Exact Parity!
        std::vector<int32_t> p4k(4096), p16k(16384);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);
        for (uint32_t i = 0; i < 16384; ++i) p16k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);

        printf("\n--- 1. Indexer R5 (1r) vs R6 (16r Register-Shuffle NAX) & 16K Non-Abs Chunk0 ---\n");
        eng.ecfg.r6_idx_nax = false; eng.ecfg.r5_nonabs_max = 4352u;
        double t0 = now_s(); int32_t ref_4k = eng.prefill(0, p4k.data(), 4096, sp); double dt_r5_4k = now_s() - t0;
        eng.profile_layer(6, 4096, 0);
        eng.profile_layer(6, 8252, 0);
        eng.profile_layer(6, 8252, 8252);

        eng.ecfg.r6_idx_nax = true;
        printf("  [R6 Indexer=ON (16-row Register-Shuffle NAX)]\n");
        eng.profile_layer(6, 4096, 0);
        eng.profile_layer(6, 8252, 0);
        eng.profile_layer(6, 8252, 8252);
        eng.profile_r5_nonabs(6, 8252, 0);

        // End-to-end 4K & 16K A/B + exact parity!
        eng.ecfg.r6_idx_nax = false; eng.ecfg.r5_nonabs_max = 4352u;
        double t16_r5_0 = now_s(); int32_t ref_16k = eng.prefill(0, p16k.data(), 16384, sp); double dt_r5_16k = now_s() - t16_r5_0;

        eng.ecfg.r6_idx_nax = true; eng.ecfg.r5_nonabs_max = 4352u;
        double t4_idx_0 = now_s(); int32_t got_4k_idx = eng.prefill(0, p4k.data(), 4096, sp); double dt_idx_4k = now_s() - t4_idx_0;
        double t16_idx_0 = now_s(); int32_t got_16k_idx = eng.prefill(0, p16k.data(), 16384, sp); double dt_idx_16k = now_s() - t16_idx_0;

        eng.ecfg.r6_idx_nax = true; eng.ecfg.r5_nonabs_max = 8448u;
        double t16_na_0 = now_s(); int32_t got_16k_na = eng.prefill(0, p16k.data(), 16384, sp); double dt_na_16k = now_s() - t16_na_0;

        printf("  [4K  E2E] R5=%.1f (%.2fs, tok=%d) | R6_idx=%.1f (%.2fs, tok=%d, %s)\n",
               4096.0/dt_r5_4k, dt_r5_4k, ref_4k, 4096.0/dt_idx_4k, dt_idx_4k, got_4k_idx, got_4k_idx==ref_4k?"PASS":"DIFF");
        printf("  [16K E2E] R5=%.1f (%.2fs, tok=%d) | R6_idx=%.1f (%.2fs, tok=%d, %s) | R6_idx+NonAbs8K=%.1f (%.2fs, tok=%d, %s)\n",
               16384.0/dt_r5_16k, dt_r5_16k, ref_16k,
               16384.0/dt_idx_16k, dt_idx_16k, got_16k_idx, got_16k_idx==ref_16k?"PASS":"DIFF",
               16384.0/dt_na_16k, dt_na_16k, got_16k_na, got_16k_na==ref_16k?"PASS":"DIFF");

        // 2. B=16..64 MoE Verify A/B (R5 BM=128 vs Pure GEMV vs Count-Split NAX16 DB th=2,3,4) + Parity!
        printf("\n--- 2. Diverse B=16..64 Layer 6 Profile (BM=128 vs Pure GEMV vs Count-Split NAX16) ---\n");
        for (int th : {-1, 999, 2, 3, 4}) {
            eng.ecfg.r6_moe_split_th = th;
            printf("  >> r6_moe_split_th = %d (%s)\n", th, th < 0 ? "BM=128 prefill" : (th == 999 ? "Pure stride-64 GEMV" : "Count-Split GEMV+NAX16"));
            for (uint32_t vb : {16u, 24u, 32u, 48u, 64u}) eng.profile_layer(6, vb, 128);
        }

        // Exact B=32 & B=64 forward parity check (BM=128 vs Pure GEMV vs Split th=2)
        printf("\n--- 3. Exact B=32 & B=64 MoE Parity Check ---\n");
        std::vector<int32_t> p64(64);
        for (uint32_t i = 0; i < 64; ++i) p64[i] = 1000 + (int32_t)((i * 53u + 7u) % 8000u);
        for (uint32_t vb : {32u, 64u}) {
            eng.ecfg.r6_moe_split_th = -1;
            int32_t r_bm128 = eng.prefill(0, p64.data(), vb, sp);
            eng.ecfg.r6_moe_split_th = 999;
            int32_t r_gemv  = eng.prefill(0, p64.data(), vb, sp);
            eng.ecfg.r6_moe_split_th = 2;
            int32_t r_sp2   = eng.prefill(0, p64.data(), vb, sp);
            printf("  [B=%2u] BM128=%d | GEMV=%d (%s) | Split2=%d (%s)\n",
                   vb, r_bm128, r_gemv, r_gemv==r_bm128?"PASS":"DIFF", r_sp2, r_sp2==r_bm128?"PASS":"DIFF");
        }

        // 4. Multi-slot c4 / c8 / c16 CLI Throughput (Lazy 16 slots!)
        printf("\n--- 4. Multi-Slot c4 / c8 / c16 Diverse Throughput (16 Lazy Slots!) ---\n");
        eng.ecfg.r6_moe_split_th = 2;
        eng.ecfg.bayes_prune_mode = 2;
        eng.ecfg.c4_mtp_k = 3;
        const int32_t p0[] = {3838, 374, 220, 99419, 353, 220, 99619, 30, 21754, 25};
        const int32_t p1[] = {10445, 264, 4947, 13027, 4195, 315, 79565, 1667, 5047, 13};
        const int32_t p2[] = {849, 21435, 1246, 8162, 23244, 38126, 4944, 323, 14658, 13};
        const int32_t p3[] = {2028, 374, 264, 5977, 1023, 1419, 304, 15249, 389, 1495, 13};
        const int32_t* ps4[4] = {p0, p1, p2, p3};
        const uint32_t pl4[4] = {10, 10, 10, 11};
        for (uint32_t ns : {4u, 8u, 16u}) {
            uint32_t sls[16];
            for (uint32_t s = 0; s < ns; ++s) {
                sls[s] = s;
                eng.prefill(s, ps4[s & 3u], pl4[s & 3u], sp);
            }
            eng.stats = StepStats{};
            double tm0 = now_s();
            int tot_t = 0;
            int32_t out_b[16][4]; int cnts[16];
            for (int step = 0; step < 24; ++step) {
                eng.decode_batch_mtp_bayes(sls, ns, out_b, cnts);
                for (uint32_t s = 0; s < ns; ++s) tot_t += cnts[s];
            }
            double dtm = now_s() - tm0;
            double acc = eng.stats.mtp_drafted ? (100.0 * eng.stats.mtp_accepted / eng.stats.mtp_drafted) : 0.0;
            printf("  [c%2u Bayes K=3] %.2f agg tok/s (%.2f/s, %d tok in %.2fs, acc=%.1f%%)\n",
                   ns, tot_t / dtm, (tot_t / (double)ns) / dtm, tot_t, dtm, acc);
        }
        return 0;
    }

    if (mode == "r5prof") {
        printf("\n=== MOVE 37 R5 BASELINE PROFILE (DECODE B=1..16 + 4K NONABS + 16K 2x8252) ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = 1000 + (int32_t)((i * 37u + (i / 23u) * 13u) % 8000u);
        eng.prefill(0, p4k.data(), 4096, sp);
        printf("--- Decode Layer 6 (pos=128) ---\n");
        for (uint32_t B : {1u, 2u, 3u, 4u, 5u, 8u, 12u, 16u}) eng.profile_layer(6, B, 128);
        printf("--- Decode Layer 6 (pos=4096, sparse top-2048) ---\n");
        for (uint32_t B : {1u, 4u, 8u, 12u, 16u}) eng.profile_layer(6, B, 4096);
        printf("--- Prefill 4K (B=4096 pos=0) Absorbed vs Non-Absorbed ---\n");
        eng.profile_layer(6, 4096, 0);
        eng.profile_r5_nonabs(6, 4096, 0);
        printf("--- Prefill 16K (2x8252: pos=0 and pos=8252) ---\n");
        eng.profile_layer(6, 8252, 0);
        eng.profile_layer(6, 8252, 8252);
        return 0;
    }

    if (mode == "r4ab3") {
        printf("\n=== WAVE 1.5B: NON-ABSORBED MASKED FLASHMLA (4K) + CHUNK 8192 (16K) + PARITY ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = raw_prompt[i % 10];

        // Control: Absorbed R4 (SDPA_MODE=1 bf*bf)
        eng.ecfg.r4_non_abs = false;
        eng.ecfg.r4_sdpa_mode = 1;
        printf("\n--- Control: Absorbed R4 (bf*bf) ---\n");
        eng.profile_layer(6, 4096, 0);
        double t_abs4 = now_s();
        int32_t a0 = eng.prefill(0, p4k.data(), 4096, sp);
        t_abs4 = now_s() - t_abs4;
        std::vector<int32_t> ref4 = {a0};
        for (int i = 1; i < 8; ++i) ref4.push_back(eng.decode_step_ar(0));
        printf("  [4K Absorbed R4] %.1f tok/s (%.2fs) | toks=[", 4096.0 / t_abs4, t_abs4);
        for (int i = 0; i < 8; ++i) printf("%d%s", ref4[i], i < 7 ? ", " : "");
        printf("]\n");

        // Candidate: Non-Absorbed Masked FlashMLA (D=256+256)
        eng.ecfg.r4_non_abs = true;
        printf("\n--- Candidate: Non-Absorbed Masked FlashMLA (D=256+256) ---\n");
        eng.profile_layer(6, 4096, 0);
        double t_na4 = now_s();
        int32_t n0 = eng.prefill(0, p4k.data(), 4096, sp);
        t_na4 = now_s() - t_na4;
        std::vector<int32_t> got4 = {n0};
        for (int i = 1; i < 8; ++i) got4.push_back(eng.decode_step_ar(0));
        int pm = 0;
        for (int i = 0; i < 8; ++i) if (got4[i] == ref4[i]) pm++;
        printf("  [4K Non-Abs R4]  %.1f tok/s (%.2fs) | parity=%d/8 [", 4096.0 / t_na4, t_na4, pm);
        for (int i = 0; i < 8; ++i) printf("%d%s", got4[i], i < 7 ? ", " : "");
        printf("]\n");

        // 16K Cold with max_batch=8192 (2 chunks of 8192, absorbed bf*bf!)
        std::vector<int32_t> p16k(16384);
        for (uint32_t i = 0; i < 16384; ++i) p16k[i] = raw_prompt[i % 10];
        double t16_8k = now_s();
        int32_t t16_a = eng.prefill(0, p16k.data(), 16384, sp);
        t16_8k = now_s() - t16_8k;
        printf("\n  [16K 2x8192 R4 bf*bf] %.1f tok/s (%.2fs) | tok0=%d\n", 16384.0 / t16_8k, t16_8k, t16_a);
        return 0;
    }

    if (mode == "r4ab2") {
        printf("\n=== WAVE 1.5A: M-OUTER MOE + TOPK_R8 + SDPA PV (BF vs FP16) + 4K PARITY ===\n");
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = raw_prompt[i % 10];
        // Reference R3 4K tokens
        eng.ecfg.r4_dense = eng.ecfg.r4_mla_proj = eng.ecfg.r4_idx = eng.ecfg.r4_moe = false;
        eng.ecfg.r4_sdpa_mode = 0;
        int32_t r3_t0 = eng.prefill(0, p4k.data(), 4096, sp);
        std::vector<int32_t> r3_toks = {r3_t0};
        for (int i = 1; i < 8; ++i) r3_toks.push_back(eng.decode_step_ar(0));

        eng.ecfg.r4_dense = eng.ecfg.r4_mla_proj = eng.ecfg.r4_idx = eng.ecfg.r4_moe = true;
        for (int sm : {0, 1, 2}) {
            eng.ecfg.r4_sdpa_mode = sm;
            printf("\n--- R4 (m-outer MoE, topk_r8) + SDPA_MODE=%d (%s) ---\n",
                   sm, sm == 0 ? "half*bf" : (sm == 1 ? "bf*bf" : "fp16*fp16"));
            eng.profile_layer(6, 4096, 0);
            eng.profile_layer(6, 4096, 4096);
            double t0 = now_s();
            int32_t t_first = eng.prefill(0, p4k.data(), 4096, sp);
            double dt4 = now_s() - t0;
            std::vector<int32_t> got = {t_first};
            for (int i = 1; i < 8; ++i) got.push_back(eng.decode_step_ar(0));
            int pm = 0;
            for (int i = 0; i < 8; ++i) if (got[i] == r3_toks[i]) pm++;
            printf("  [4K SDPA=%d] %.1f tok/s (%.2fs) | parity=%d/8\n", sm, 4096.0 / dt4, dt4, pm);
        }
        // Test 16K with best sdpa mode (also check chunk=8192 if max_batch==8192)
        eng.ecfg.r4_sdpa_mode = 2;
        std::vector<int32_t> p16k(16384);
        for (uint32_t i = 0; i < 16384; ++i) p16k[i] = raw_prompt[i % 10];
        double t16 = now_s();
        eng.prefill(0, p16k.data(), 16384, sp);
        t16 = now_s() - t16;
        printf("\n  [16K max_batch=%u SDPA=2] %.1f tok/s (%.2fs)\n", eng.ecfg.max_batch, 16384.0 / t16, t16);
        return 0;
    }

    if (mode == "r4ab") {
        printf("\n=== WAVE 1 R4 PREFILL A/B + 4K PARITY ===\n");
        auto set_flags = [&](bool d, bool m, bool idx, bool moe) {
            eng.ecfg.r4_dense = d; eng.ecfg.r4_mla_proj = m; eng.ecfg.r4_idx = idx; eng.ecfg.r4_moe = moe;
        };
        SampleParams sp; sp.temperature = 0.0f;
        std::vector<int32_t> p4k(4096);
        for (uint32_t i = 0; i < 4096; ++i) p4k[i] = raw_prompt[i % 10];

        set_flags(false, false, false, false);
        double t_r3_4k = now_s();
        int32_t r3_t0 = eng.prefill(0, p4k.data(), 4096, sp);
        t_r3_4k = now_s() - t_r3_4k;
        std::vector<int32_t> r3_toks = {r3_t0};
        for (int i = 1; i < 8; ++i) r3_toks.push_back(eng.decode_step_ar(0));
        printf("  [4K Control R3] %.1f tok/s (%.2fs) | first 8 toks: [", 4096.0 / t_r3_4k, t_r3_4k);
        for (int i = 0; i < 8; ++i) printf("%d%s", r3_toks[i], i < 7 ? ", " : "");
        printf("]\n");

        printf("\n--- Layer 6 B=4096 Ablation ---\n");
        struct Cfg { const char* name; bool d, m, i, moe; };
        Cfg cfgs[] = {
            {"Ctrl0 (R3)        ", false, false, false, false},
            {"+R4 Dense         ", true,  false, false, false},
            {"+R4 Dense+MLA     ", true,  true,  false, false},
            {"+R4 Dense+MLA+Idx ", true,  true,  true,  false},
            {"+R4 ALL (+MoE)    ", true,  true,  true,  true },
            {"Ctrl1 (R3)        ", false, false, false, false},
        };
        for (auto& c : cfgs) {
            set_flags(c.d, c.m, c.i, c.moe);
            printf("  >> %s\n", c.name);
            eng.profile_layer(6, 4096, 0);
            eng.profile_layer(6, 4096, 4096);
        }

        set_flags(true, true, true, true);
        double t_r4_4k = now_s();
        int32_t r4_t0 = eng.prefill(0, p4k.data(), 4096, sp);
        t_r4_4k = now_s() - t_r4_4k;
        std::vector<int32_t> r4_toks = {r4_t0};
        for (int i = 1; i < 8; ++i) r4_toks.push_back(eng.decode_step_ar(0));
        int pm = 0;
        for (int i = 0; i < 8; ++i) if (r4_toks[i] == r3_toks[i]) pm++;
        printf("\n  [4K R4 ALL] %.1f tok/s (%.2fs) | parity=%d/8 [", 4096.0 / t_r4_4k, t_r4_4k, pm);
        for (int i = 0; i < 8; ++i) printf("%d%s", r4_toks[i], i < 7 ? ", " : "");
        printf("]\n");

        std::vector<int32_t> p16k(16384);
        for (uint32_t i = 0; i < 16384; ++i) p16k[i] = raw_prompt[i % 10];
        double t_r4_16k = now_s();
        eng.prefill(0, p16k.data(), 16384, sp);
        t_r4_16k = now_s() - t_r4_16k;
        printf("  [16K R4 ALL] %.1f tok/s (%.2fs)\n", 16384.0 / t_r4_16k, t_r4_16k);
        return 0;
    }

    if (mode == "stageprof") {
        printf("\n=== STAGE PROFILE (Layer 6, Full Indexer + MoE) ===\n");
        eng.profile_layer(6, 1, 100);
        eng.profile_layer(6, 3, 100);
        eng.profile_layer(6, 4, 100);
        eng.profile_layer(6, 5, 100);
        eng.profile_layer(6, 8, 100);
        eng.profile_layer(6, 12, 100);
        for (int st : {0, 1}) {
            eng.ecfg.moe_pf_stacked = (st != 0);
            eng.ecfg.nax_use_bm64 = (st == 0);
            printf("--- Config: %s ---\n", st ? "R3 Stacked 8SG-BM128 + 8SG-DenseM128" : "R2 Legacy BM64+BN32");
            eng.profile_layer(6, 2048, 0);
            eng.profile_layer(6, 2048, 2048);
            if (eng.ecfg.max_batch >= 4096) {
                eng.profile_layer(6, 4096, 0);
                eng.profile_layer(6, 4096, 4096);
            }
        }
        eng.ecfg.moe_pf_stacked = true;
        eng.ecfg.nax_use_bm64 = false;
        SampleParams sp; sp.temperature = 0.0f;
        for (uint32_t plen : {4096u, 16384u}) {
            std::vector<int32_t> p(plen);
            for (uint32_t i = 0; i < plen; ++i) p[i] = raw_prompt[i % 10];
            double t0 = now_s();
            eng.prefill(0, p.data(), plen, sp);
            double dt = now_s() - t0;
            printf("\n  [%uK Cold R3] %.1f tok/s (%.2fs)\n", plen / 1024u, plen / dt, dt);
        }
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
