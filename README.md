# glm53-4bit-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native HTTP/SSE server for **`GLM-5.3` 4-bit** (`744B` total / `~40B` active MoE, `395 GiB` on disk, `GlmMoeDsaForCausalLM`: 78 layers = 3 Dense + 75 MoE `256E top-8`, MLA 64H `512+64` with traditional interleaved RoPE, DSA sparse top-2048 indexer across 21 full / 57 shared layers, full **BF16 KV cache**, and embedded/external 4-bit Multi-Token Prediction).

Built and hill-climbed through **Move 37 Rounds 1 → 7** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** running on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`16/16` bit-exact greedy parity vs `mlx-lm` Control 0, `16/16` bit-exact `AR == MTP`, `8/8` exact 4K Non-Absorbed vs Absorbed parity, `B=32/64/96` exact Count-Split MoE parity, `4/4` concurrent `c4` parity, exact live-slot sub-prefix parity, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 R7, 32 Elastic Slots)

- **NEW `c32`: `207.69 tok/s` sum-dec / `161.49–162.82 tok/s` agg-e2e (`c32 T=0.0` HTTP SSE; `343.42 tok/s` CLI!)** and **`171.62–178.60 sum / 120.49–135.51 agg` (`c32 T=0.6`)** — breaking **`>200 tok/s` live HTTP** (`343 tok/s` CLI!) on a **744B model** while holding peak RSS after full `c1..c32` + `4K` + `16K` at **`395.07 GiB`** (**`+0.03 GiB` vs R6 for `2×` more slots `16 → 32`**, `0.00 MB` swap!) via a **Single Lazy Elastic Contiguous KV Pool (`32×4K = 128K` virtual, `c32@4K / c16@8K / c8@16K / c4@32K`, zero runtime `mm_residency_commit` stalls!)** + **`MAX_DEC_B = 96` Stride-96 Count-Split NAX16 MoE** (eliminating `c32` extra MTP sync CBs -> `+25.1%` CLI `c32`!).
- **NEW `c16` / `c8` / `c4` Records:** **`149.76 sum / 120.51 agg` (`c16 T=0.0` HTTP SSE; `223.43` CLI = `+39.1%` vs R6 CLI!)**, **`104.03 sum / 85.45 agg` (`c8 T=0.0`, `+9.8% / +5.9%` vs R6!)** & **`98.50 / 81.11` (`c8 T=0.6`)**, and **`76.21 sum / 63.62 agg` (`c4 T=0.0`, `4/4` bit-exact, `+3.5% / +3.3%`!)** & **`73.98 / 60.03` (`c4 T=0.6`, `+7.3%` sum!)**.
- **`109.96 tok/s` `file_edit` (`+43.1%` vs R6 `76.86`, `2.19×` `c1`!)** via Move 37 **Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K = 7 → 15 → 31 → 63` Lossless PLD** (with zero-RSS GPU `b_h_norm` MTP flush); **`50.15 tok/s` median / `56.03–56.14 tok/s` peak `c1 T=0.0`** (`+5.0%` med / `+6.1%` peak vs R6!) and **`39.11 tok/s` `c1 T=0.6`** (`+6.1%` vs R6!).
- **Zero-Copy Live-Slot Exact & Sub-Prefix Matching + Two-Level Safe `\n\n` BPE Prefix LRU:** Slashes **`4K` Warm Exact TTFT `43.5 → 38.7 ms`** (`-11.0%`, `0.0 ms` DMA) and **`16K` Warm Exact TTFT `57.3 → 40.4 ms`** (**`-29.5%`, `388×` faster than cold 16K!**), AND unlocks **`4K` Warm Tail-Edit (`196.6 ms`, `18.3×` vs cold, Needle PASS)** and **`16K` Warm Tail-Edit (`210.3 ms`, `74.5×` vs cold, Needle PASS)** while maintaining **`1,140.2` (4K) / `1,053.9` (16K steady, `3/3` true cold `cached=0` Needle PASS)** prefill (`1,149.0 / 1,063.7` CLI).
- **4-Thread Parallel PSO Overlapped with Weights Load (`PSO_join = 0.0 ms`) + Zero-Xcode Runtime Metal 4.1 Freshness Check:** **`38.25 s`** engine & HTTP cold start (`-0.45 s` faster than R6 even with live runtime `.metal` compile!), **`395.07 GiB` peak RSS**, **`0.00 MB` swap growth**, `0` IOGPU/Metal errors.
- **Full OpenAI + Anthropic Native C++ API:** `/v1/chat/completions` (NS + SSE, Thinking ON/OFF), `/v1/completions` (NS + SSE), `/v1/messages` (Anthropic NS + SSE), `/v1/models`, `/health`.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with either full **Xcode** (`xcrun metal -std=metal4.1`) or **CommandLineTools only** (automatic runtime `.metal` Metal 4.1 compilation!), plus **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

---

## Intended Model Weights

This engine loads native **MLX affine 4-bit (`group_size=64`) `GlmMoeDsaForCausalLM`** checkpoints derived from [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3), preserving **100% pure BF16 KV cache precision**, with optional embedded or external 4-bit MTP (`mtp.*`) weights:

- **Base 4-bit MLX Checkpoint:** [`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit) (quantized from [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3))
- **With Embedded 4-bit MTP:** Any `GLM-5.3-4bit-MTP` safetensors directory containing `mtp.eh_proj.weight` (or pass an external MTP directory via `GLM53_MTP_DIR` / `--mtp-dir`; falls back gracefully to pure AR if no MTP weights are present).

```bash
hf download mlx-community/GLM-5.3-4bit --local-dir "$HOME/models/zhipu/GLM-5.3-4bit"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Round 1 → Round 7 Breakthroughs

1. **UltraFusion Residency (`~395.0 GiB < 480 GiB` maxWS) & 16-Thread Direct-DMA Loader:** Zero IOGPU eviction (`0.00 MB` swap growth on stock `iogpu.wired_limit_mb=0`), loading 395 GiB across 92 safetensors shards with GPU first-touch page striping.
2. **Single-CB Fused `Sync + Draft0..K-1 + 78L Verify` MTP + Full `154,880`-Vocab `lm_head`:** Lazily fuses the previous step's exact target MTP KV sync into Draft 0 inside one `MTL4CommandBuffer`, eliminating 65K OOV misses (`K=3` acceptance `57.6% → 94.0%`, `+36.3% tok/s`).
3. **Move 37 R2/R3 — Early-Stop Martingale Bayes + Split `_hi` Kernels + Indirect Active-Expert Dedup:** Unbiased Leviathan/Chen stochastic speculative decoding (`T > 0`), register-clean split `B<=4` vs `B=5..16` kernels, and compact `dispatchThreadgroupsIndirect` active-expert MoE decode (`94.7%` of M5 Ultra 990.7 GB/s DRAM bandwidth).
4. **Move 37 R4 — `BM=128 BK=128` Padded `Ws[64×136]` Direct-Gather NAX MoE & Dense Q4 GEMMs (`metal/kernels_r4.metal`):**
   - Padded `Ws[64×136]` threadgroup staging (zero bank conflicts), `0x4300` bitwise BF16 nibble dequantization, pre-barrier Q4 weight prefetching, and `execution_simdgroup` `16×32×16` NAX tiles (`q_b_proj` `121.2 TFLOPS`, `o_proj` `116.3 TFLOPS`, routed 256E MoE `106.5 TFLOPS`).
   - Direct-gather `moe_pf_up_seg128_mlx4` reads `x_norm[sorted_tok[r]]` directly and computes in-register SwiGLU, eliminating `moe_pf_gather_x` (`-402 MB/layer`).
   - 8-bit 256-bin byte-radix top-2048 selection (`mla_index_topk_r8`, 4 passes vs 8) + subblock `pos < 2048` skip (`-16%` to `-17%` indexer latency).
   - Native C++20 HTTP/1.1 Keep-Alive + SSE server (`build/glm53-http`) + O(1) ByteLevel BPE detokenizer (`src/bpe_detok.hpp`, `0/1556` mismatches vs `PreTrainedTokenizerFast`) + `QOS_CLASS_USER_INTERACTIVE` C++ GPU worker thread + emit-before-save & emit-before-prime deferred MTP KV priming.
5. **Move 37 R5 — Zero-Spill `2×4 BK=128` FlashMLA + `Q_head`/`o_lat` Layout + `TokGuard`/`prefill_batch_cold` + Global-Argmax Concave `HETERO_BATCH` + DVFS Hardening:**
   - **Zero-Copy Head-Major `Q_head` (`flags=5u` in `q_b_proj`) + Zero-Spill `2×4` SG `BQ=32 BK=128` `9 KB` FlashMLA (`mla_sdpa_dense_nax_256_bk128`):** Cuts output accumulators in half (`o0, o1` = 32 floats vs 64), eliminates `ok0/ok1` register arrays via in-place score masking, halves `K`-tiles (`BK=128` vs `64`), and preserves `3 TGs/core` occupancy (`sdpa` `6.94 → 6.72 ms/L`, lifting 4K to `1,157.9` CLI / `1,138.2–1,139.2` HTTP with `8/8` exact parity).
   - **Contiguous Head-Major `o_lat` (`[64, B, 512]`):** Eliminates the 64 KB power-of-2 cache-set aliasing stride in `mla_unembed_out_seg128_mlx4` (`unemb` `2.92 → 2.76 ms/L` at `B=8252`, lifting 16K CLI to `1,068.8 tok/s`).
   - **`NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` + `caffeinate -dims -w`:** Guarantees zero macOS Background launchd / App Nap AGX GPU DVFS throttling over SSH.
   - **`TokGuard` + `prefill_batch_cold`:** Coalesces simultaneous cold short requests (zero penalty on `c1`) into ONE batched multi-slot `forward_main` + ONE batched `forward_mtp_kv_only`, cutting 4-way cold prefill `~3×` and lifting `c4` `agg_e2e` `+4.9%–7.6%` (`58.60 → 61.45–63.07 tok/s`).
   - **Global-Argmax Concave `HETERO_BATCH` + Cumulative-Survival Draft Gate:** Replaces myopic 1-step greedy allocation (which could stall on the `B=4 → 5` local kernel cliff) with global prefix argmax over a measured concave `T_ver(B)` table + cumulative survival draft pruning (`c4 T=0` up to `74.62 sum / 63.07 agg`, `c1 T=1.0` up to `51.02 tok/s`).
   - **Full OpenAI `/v1/completions` (NS + SSE)** + upgraded **6/8-gram cooldown-guarded `PromptLookupDrafter`**.
6. **Move 37 R6 — Lazy Adaptive-Capacity 16-Slot KV (`-75%` Init KV, `c16` at `+0.02 GiB` RSS!) + Count-Split `BM=16` Q4 NAX MoE + `M<=64` Split-K NAX + Prompt-Only 8-Gram PLD:**
   - **Lazy Adaptive-Capacity Per-Slot KV Arena (`MAX_SLOTS=16`, `b_kv_ptrs`/`b_idx_ptrs` GPU address tables) + Capacity-Aware Lowest-ID Slot Picker:** Eagerly allocates ONLY slot 0 at full `max_ctx=32768` (`2.95 GiB` vs R5's `11.80 GiB` = **`-75%` init KV**!) and lazily allocates slots `1..15` on demand at `4,096` tokens (`0.37 GiB/slot`, auto-growing to `max_ctx` via single-CB GPU DMA if needed). The capacity-aware lowest-ID slot picker always reuses GPU-first-touched slot 0 for `c1`/`4K`/`16K`/warm cache (saving `-55 ms` on warm cache TTFT and holding peak RSS after `c16` + `16K` at **`395.04 GiB`**, `0.00 MB` swap!).
   - **Count-Split Double-Buffered `BM=16` Q4 NAX MoE (`metal/kernels_r6.metal` — `moe_dedup_split_r6`, `moe_up/dn_dedup_r6`, `moe_up/dn_nax16_db_r6`) + `M<=64` Split-K NAX (`gemm_mlx4_nax_m16_bn32_sk`) + NAX `absorb`/`unembed` (`B=17..64`):** Splits 256 routed experts in 1 TG into light (`c<=2` zero-barrier GEMV) + heavy (`c>=3` double-buffered `17 KiB` `Ws[2][64×68]` 1-barrier/K64 `TG=64` NAX16) running concurrently in the same GPU wave, and extends `Split-K` NAX (`x_proj`/`o_proj` `-50%`) + `p_mla_absorb_nax`/`p_mla_unembed_nax` (`-75%`) across `B=17..64` — slashing full Layer-6 latency by **`-25.1%` @ `B=24`**, **`-23.9%` @ `B=32`**, **`-23.8%` @ `B=48`**, and **`-21.3%` @ `B=64`** with 100% exact parity, unlocking **`c8` `94.7–98.5 sum / 80.7–81.4 agg` HTTP (`111.8` CLI)** and **`c16` `146.8–147.3 sum / 120.6–121.6 agg` HTTP (`160.6` CLI)**!
   - **Prompt-Only 8-Gram Escalating PLD (`7 → 11` tokens, `<=3072` haystack guard) + 3-Way Parallel Cold Start:** Accelerates lossless `file_edit` to **`76.86 tok/s` (`+56%`)** with zero false hits on 4K/16K Needle haystacks, and overlaps `BpeDetokenizer` + `tokenizer_helper.py` + Metal weight loading for **`38.40 s` engine / `38.70 s` HTTP ready**.
7. **Move 37 R7 — Elastic 32-Slot Contiguous KV Pool + `MAX_DEC_B=96` `c32` (`>200` HTTP / `343` CLI!) + Zero-Copy Live-Slot Sub-Prefix + Escalating `K=63` PLD + 4-Thread Parallel PSO:**
   - **Single Lazy Elastic Contiguous KV Pool (`32 × 4K = 128K` virtual, `span = 1..8`, `MAX_SLOTS = 32`):** Replaces per-slot `MetalArena` allocations with ONE demand-paged contiguous KV pool (`c32@4K / c16@8K / c8@16K / c4@32K`) with in-place shrink/right-extend and lazy idle-slot eviction — eliminating all runtime `mm_residency_commit` (`+55 ms/slot`) stalls while holding peak RSS after full `c1..c32` + `16K` at **`395.07 GiB`** (`+0.03 GiB` vs R6 for `2×` slots, `0.00 MB` swap!).
   - **`MAX_DEC_B = 96` Stride-96 Count-Split NAX16 MoE & Zero-Flush `c32` Sync+Draft0:** Widens `u_rows`/`u_slots`/`u_scores` stride to `96` (`+27 MiB` scratch) and extends `Split-K` NAX to `M<=96`, eliminating per-stream `forward_mtp_kv_only` overflow flushes at `c32` (`+25.1%` CLI `c32` `274.4 → 343.42 agg tok/s`, live HTTP `c32` **`207.69 sum / 161.49–162.82 agg tok/s`**, `c16` CLI **`223.43` (`+39.1%`)**, `c8` HTTP **`104.03 / 85.45` (`+9.8% / +5.9%`)**!).
   - **Zero-Copy Live-Slot Exact & Sub-Prefix Matching (`0.0 ms` DMA) + `PrefixCache` Sub-Prefix Restore + Two-Level Safe `\n\n` BPE Prefix LRU (`tokenizer_helper.py`):** Live-prefix-aware slot picker lands warm exact and warm tail-edited prompts directly on their resident GPU KV slot (`4K` warm `43.5 → 38.7 ms`, `16K` warm `57.3 → 40.4 ms` [`-29.5%`, `388×` vs cold!], `4K` tail-edit `196.6 ms`, `16K` tail-edit `210.3 ms` [`74.5×` vs cold!], 100% bit-exact Main + MTP KV via exact `saved_prefix_h`).
   - **Edit-Boundary `>=10`-Gram Cooldown-Bypass Escalating `K = 7 → 15 → 31 → 63` Lossless PLD:** Adds prompt-only `idx10` that immediately bypasses cooldown (`4` steps) after edit boundaries and escalates up to `K=63` with zero-RSS direct GPU `b_h_norm` MTP flush — rocketing `file_edit` from `76.86` to **`109.96 tok/s` (`+43.1%`, `2.19×` `c1`)**!
   - **4-Thread Parallel PSO Overlapped with `weights.load()` (`PSO_join = 0.0 ms`) + Zero-Xcode `.metal` Freshness Check:** Hides 100% of Metal 4.1 PSO compilation behind weight loading (`38.25 s` ready via runtime `.metal` compile!) and automatically prefers `.metal` source whenever shaders are newer than `.metallib`.
   - *(Prefill Roofline Verification: A/B tested `BM=192` MoE/GEMM, coalesced `smK` SDPA v3, and `8.5 KiB` 3-TG `4-SG BN=32` BK=128/DB64 — all passed 100% parity but confirmed R4/R6 `BM=128 BN=64 BK=128` `seg128` already saturates 95–97% of M5 Ultra's 120.8 TFLOPS NAX peak on Q4 weights, so rejected variants were cleanly removed!)*

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-lm 0.32.2`) | Move 37 R5 (`e5c83bc`, 4 slots) | Move 37 R6 (`e4767f9`, 16 lazy slots) | **Move 37 R7 Winner (32 elastic slots)** | Gain vs R6 / C0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (Engine / HTTP Ready)** | `33.36 s` (no HTTP) | `40 s` | `38.40 s` / `38.70 s` | **`38.25 s`** (`PSO_join=0.0ms`, runtime `.metal`!) | **`-0.45 s`, 2× slots** |
| **Peak RSS / Swap Growth** | `358.4 GiB` / `+1.3 MB` | `395.02 GiB` / `+0.00 MB` | `395.04 GiB` / `+0.00 MB` | **`395.07 GiB` / `+0.00 MB`** (after **`c32`** + `16K`!) | **`+0.03 GiB` for 2× slots (`0.00 MB` swap)** |
| **Golden Parity (C0, MTP, MoE, c4)** | Reference | `16/16` AR/MTP, `8/8` 4K | `16/16`, `B32/64`, `4/4` c4 | **`16/16` C0/MTP, `B32/64/96`, `4/4` c4, Live Sub-Prefix** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `26.24 tok/s` med | `49.12 / 52.53` | `47.74 / 52.82` | **`50.15 med / 56.03–56.14 peak`** (`61.6` CLI) | **`+5.0%` med / `+6.1%` peak (`2.14×` vs C0)** |
| **`file_edit` (Escalating `K=63` PLD)** | — | `~49 tok/s` (off) | `76.86 tok/s` (`K=7→11`) | **`109.96 tok/s`** (`K=7→15→31→63`, lossless!) | **`+43.1%` vs R6 (`2.19×` `c1`!)** |
| **`c1 T=0.6` / `T=1.0` (Stochastic)** | — | `38.14 / 51.02 tok/s` | `36.87 / 51.52 tok/s` | **`39.11 / 48.63 tok/s`** | **`+6.1%` `T=0.6` vs R6** |
| **`c4 T=0.0` (4× SSE, sum / agg)** | — | `72.47 / 61.45` | `73.62 / 61.56` | **`76.21 / 63.62 tok/s`** (`4/4` exact) | **`+3.5%` sum / `+3.3%` agg** |
| **`c4 T=0.6` (4× SSE, sum / agg)** | — | `69.70 / 58.18` | `68.96 / 58.59` | **`73.98 / 60.03 tok/s`** | **`+7.3%` sum / `+2.5%` agg** |
| **`c8 T=0.0` (8× SSE, sum / agg)** | — | *(4-slot max)* | `94.74 / 80.69` (`111.8` CLI) | **`104.03 / 85.45 tok/s`** | **`+9.8%` sum / `+5.9%` agg** |
| **`c8 T=0.6` (8× SSE, sum / agg)** | — | *(4-slot max)* | `92.23 / 77.94` | **`98.50 / 81.11 tok/s`** | **`+6.8%` sum / `+4.1%` agg** |
| **`c16 T=0.0` (16× SSE, sum / agg / CLI)** | — | *(4-slot max)* | `146.81 / 120.56` (`160.6` CLI) | **`149.76 / 120.51 tok/s`** (**`223.43` CLI!**) | **`+2.0%` HTTP sum / `+39.1%` CLI!** |
| **`c16 T=0.6` (16× SSE, sum / agg)** | — | *(4-slot max)* | `129.10 / 105.61` | **`132.12 / 103.28 tok/s`** | **`+2.3%` sum** |
| **`c32 T=0.0` (32× SSE, sum / agg / CLI)** | — | *(4-slot max)* | *(16-slot max)* | **`207.69 / 161.49–162.82 tok/s`** (**`343.42` CLI!**) | **NEW `c32` (`>200` HTTP / `343` CLI on 744B!)** |
| **`c32 T=0.6` (32× SSE, sum / agg)** | — | *(4-slot max)* | *(16-slot max)* | **`171.62–178.60 / 120.49–135.51 tok/s`** | **NEW `c32` stochastic (`0.00 MB` swap)** |
| **`4K` Cold Prefill (HTTP / CLI)** | `419.7 tok/s` | `1,139.2 / 1,157.9` | `1,140.4 / 1,157.9` | **`1,140.2` HTTP / `1,149.0` CLI** (`4K` Needle PASS) | Matches R6 (`2.72×` vs C0) |
| **`4K` Warm Exact / Warm Tail-Edit TTFT** | `10,090 ms` (cold) | `43.7 ms` / *(miss)* | `43.5 ms` / *(miss)* | **`38.7 ms` exact / `196.6 ms` tail-edit** (PASS) | **`-11.0%` exact / `18.3×` tail-edit!** |
| **`16K` Cold Prefill (HTTP steady / CLI)** | — | `1,056.5 / 1,068.8` | `1,054.7 / 1,068.8` | **`1,053.9` steady (`cached=0`) / `1,063.7` CLI** | True cold `3/3` Needle PASS |
| **`16K` Warm Exact / Warm Tail-Edit TTFT** | — | `57.3 ms` / *(miss)* | `57.3 ms` / *(miss)* | **`40.4 ms` exact / `210.3 ms` tail-edit** (PASS) | **`-29.5%` exact (`388×`) / `74.5×` tail-edit!** |
| **Thinking ON/OFF, Anthropic & `/v1/completions`** | — | ALL PASS | ALL PASS | **ALL PASS (NS + SSE) + `0` IOGPU errors** | Verified |

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build native C++20/ObjC++ binaries (glm53-http, glm53-test, libglm53_metal.dylib)
# Automatically builds build/glm53_4bit.metallib if full Xcode is installed, or falls back
# cleanly to runtime Metal 4.1 .metal compilation on CommandLineTools-only Macs!
make -j4

# Create isolated Python virtual environment with uv (used by tokenizer_helper.py & qual_gate.py)
uv sync
```

### 2. Start the Server

```bash
# Start native C++ HTTP/SSE server (default, wrapped in taskpolicy + caffeinate -dims)
MODEL_DIR="$HOME/models/zhipu/GLM-5.3-4bit-MTP" ./start.sh start --port 8119 --max-ctx 32768 --slots 32
./start.sh status
./start.sh restart
./start.sh stop

# Optional fallback to legacy Python FastAPI server:
GLM53_USE_PYTHON_SERVER=1 ./start.sh start --port 8119 --max-ctx 32768 --slots 4
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`glm53-http` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `GLM53_MODEL` | `$HOME/models/zhipu/GLM-5.3-4bit-MTP` | Path to GLM-5.3-4bit(-MTP) model directory |
| `--mtp-dir` | `MTP_DIR` / `GLM53_MTP_DIR` | *(auto-detect)* | Optional external 4-bit MTP directory |
| `--model-name` | `MODEL_NAME` / `GLM53_MODEL_NAME` | `GLM-5.3-4bit` | Model ID advertised on `/v1/models` |
| `--host` | `HOST` / `GLM53_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `GLM53_PORT` | `8119` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `GLM53_MAX_CTX` | `32768` | Maximum KV cache length (`2048`–`131072`) |
| `--slots` | `SLOTS` / `GLM53_SLOTS` | `32` | Maximum concurrent elastic KV decode slots (`1`–`32` over a single lazy `32×4K = 128K` elastic pool: `c32@4K / c16@8K / c8@16K / c4@32K`) |
| `--metallib` | — | `build/glm53_4bit.metallib` or `metal/kernels_glm53_4bit.metal` | Compiled `.metallib` or automatic runtime `.metal` source (with automatic mtime freshness check) |
| — | `GLM53_MTP_K` | `3` | Single-stream MTP draft depth (`0`–`6`) |
| — | `GLM53_C4_MTP_K` | `3` | Multi-stream batched MTP depth (`0`–`3`) |
| — | `GLM53_BAYES_PRUNE` | `2` | Bayes pruner mode (`0`=off, `1`=c1, `2`=c1+c4) |
| — | `GLM53_PLD` | `1` | Edit-boundary `>=10`-gram cooldown-bypass escalating PLD (`7→15→31→63`, `<=3072` haystack guard; `0` to disable) |
| — | `GLM53_R6_MOE_SPLIT_TH` | `2` | Count-Split MoE threshold for `B=17..96` (`c<=th` GEMV, `c>th` `BM=16` NAX16 DB; `999`=pure GEMV, `-1`=BM128) |
| — | `GLM53_R7_DEC_B_CAP` | `96` | Multi-slot Bayes verify token budget cap (`MAX_DEC_B = 96`) |
| — | `GLM53_R6_IDX` | `0` | Optional 16-row register-shuffle NAX indexer (`0` keeps L2-hot R5 1-row indexer) |
| — | `GLM53_R4_NONABS` | `1` | `1`=Non-Absorbed Masked FlashMLA for `L_kv<=4352` |
| — | `GLM53_R5_BK128` | `1` | `1`=Zero-spill `2×4` SG `BQ=32 BK=128` 9KB FlashMLA |
| — | `GLM53_USE_PYTHON_SERVER` | `0` | Set `1` to run legacy `server.py` instead of `build/glm53-http` |
| — | `GLM53_LOAD_THREADS` | `16` | Direct-DMA loader thread count |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:8119/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-4bit",
    "messages": [{"role": "user", "content": "Write a fast Python matrix-exponentiation Fibonacci function."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"}
  }'
```

### OpenAI `/v1/completions`

```bash
curl http://127.0.0.1:8119/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-4bit",
    "prompt": "The capital of France is",
    "max_tokens": 16,
    "temperature": 0.0
  }'
```

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8119/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-4bit",
    "max_tokens": 256,
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

### Native Parity & Qualification Tests

```bash
# Run native C++ golden parity + 4K/16K non-absorbed verification
./build/glm53-test "$HOME/models/zhipu/GLM-5.3-4bit-MTP" metal/kernels_glm53_4bit.metal r4ab3

# Run full live HTTP qualification gate against a running server
uv run python qual_gate.py http://127.0.0.1:8119 /tmp/glm53_qual.json
```

---

## Acknowledgements & Credits

Move 37 R4 → R7 directly build upon, adapt, and benchmark against pioneering open-source Apple Silicon / Metal 4.1 + NAX research from the community:

- **Apoorv Saxena (`@apoorvumang`)** — [Prompt Lookup Decoding (`apoorvumang/prompt-lookup-decoding`)](https://github.com/apoorvumang/prompt-lookup-decoding): n-gram prompt-lookup speculative drafting adapted into our Move 37 R7 edit-boundary `>=10`-gram cooldown-bypass escalating (`7→15→31→63`) PLD with haystack guard (`109.96 tok/s` `file_edit`).

- **`@LazyLocalLLM` (Loaf)** — [X post (1M-context BF16 KV & M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and verified GitHub repository [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra) (`engine/opt-v8b.patch`): inspired our `BM=128 BK=128` padded `Ws[64×136]` threadgroup layout, `0x4300` bitwise BF16 nibble dequantization, direct-gather MoE FFN with in-register SwiGLU (`moe_pf_up_seg128_mlx4` / `moe_pf_dn_seg128_mlx4`), 8-bit 256-bin byte-radix top-k selection (`mla_index_topk_r8`), and independent empirical validation that native MTP outperforms DFlash2 on single-Mac M5 Ultra (`47.19` vs `37.97 tok/s`).
- **`@u1tra_instinct` (`drowzeys`)** — Verified GitHub repository [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit): upstream Apple M5 Ultra full GLM-5.3 MLX 4-bit Metal/TensorFold kernels that `@LazyLocalLLM`'s patches built on.
- **`@ashxhart` (Ash Hart) & TensorFold contributors** — TensorFold Apple Silicon Metal engine architecture underlying the upstream M5 Ultra GLM-5.3 work.
- **`@VTX_727` (Ultima Forge)** — [X post (`1,145.4 tok/s` 4K MLX4 prefill benchmark)](https://x.com/VTX_727/status/2129959061118468563) and [parent video post](https://x.com/VTX_727/status/2129957474665128219): set the `1,145.4 tok/s` 4K MLX4 prefill target and surfaced query-panel MLA traversal, barrier wave-slicing, and combine/RMS optimization ideas.
- **`@BobClawblaw`** — [X post](https://x.com/BobClawblaw/status/2128835952944546271): motivated our quantitative and empirical evaluation of DFlash2 speculative drafting vs native 4-bit MTP on GLM-5.3.
- **Inco AI, RedHatAI, AlayaNeW & DFlash2 Authors** — Public full-model GLM-5.3 DFlash2 drafters evaluated in our single-Mac roofline audit ([`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2), [`RedHatAI/GLM-5.3-speculator.dflash2-FP8`](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dflash2-FP8), [`AlayaNeW/GLM-5.3-DFlash2`](https://huggingface.co/AlayaNeW/GLM-5.3-DFlash2)).
- **Zhipu / Z.ai & `mlx-community`** — Base [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) model architecture and [`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit) affine 4-bit MLX checkpoint format.
- **Methodology & Skills** — [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`@0xSero` / Sybil Solutions) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([DannyMac180 / Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT — see [LICENSE](LICENSE).
