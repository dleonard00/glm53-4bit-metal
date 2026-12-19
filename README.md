# glm53-4bit-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native HTTP/SSE server for **`GLM-5.3` 4-bit** (`744B` total / `~40B` active MoE, `395 GiB` on disk, `GlmMoeDsaForCausalLM`: 78 layers = 3 Dense + 75 MoE `256E top-8`, MLA 64H `512+64` with traditional interleaved RoPE, DSA sparse top-2048 indexer across 21 full / 57 shared layers, full **BF16 KV cache**, and embedded/external 4-bit Multi-Token Prediction).

Built and hill-climbed through **Move 37 Rounds 1 → 5** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** running on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`16/16` bit-exact greedy parity vs `mlx-lm` Control 0, `16/16` bit-exact `AR == MTP`, `8/8` exact 4K Non-Absorbed vs Absorbed parity, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 R5)

- **`1,157.9 tok/s` (4K CLI, `3.54 s`) / `1,138.2–1,139.2 tok/s` (4K Cold HTTP, 4,106 tok)** — **`2.76×` faster than `mlx-lm`** (`419.7 tok/s`), beating Ultima Forge's `1,145.4 tok/s` 4K MLX4 prefill benchmark via zero-copy head-major `Q_head` store in `q_b_proj`, zero-spill `2×4` SG `BQ=32 BK=128` `9 KB` FlashMLA (`3 TGs/core`), and direct-gather `BM=128 BK=128` MoE NAX (`98%` of M5 Ultra 120.8 TFLOPS ceiling on dense+MoE!).
- **`1,068.8 tok/s` (16K CLI, `15.33 s`) / `1,055.0–1,056.5 tok/s` (16K Cold HTTP, 16,503–16,504 tok)** — balanced `2×8K` chunking (`max_batch=8448`), contiguous head-major `o_lat` (`[64, B, 512]` eliminating 64 KB cache-set aliasing), 8-bit 256-bin byte-radix top-k, and `bf16×bf16` FlashMLA.
- **`43.7 ms` (4K) / `57.3 ms` (16K)** warm prefix cache TTFT (`273×` faster than cold 16K prefill), **`3/3` cold 16K Needle-in-a-Haystack PASS** (`10% / 50% / 90%`) + **`4K` Needle PASS**.
- **`49.12–49.32 tok/s` median / `52.05–52.53 tok/s` peak** (`c1 T=0.0` native C++ HTTP SSE, `61.62 tok/s` raw probe `K=4`) and **`51.02 tok/s` (`c1 T=1.0`) / `38.14 tok/s` (`c1 T=0.6`)** — **`1.87×–2.35×` faster than `mlx-lm`** (`26.24 tok/s`), breaking past the `43.1 tok/s` pure-AR DRAM bandwidth ceiling (`94.7%` DRAM efficiency on `B=1..4` MoE) with `NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` + `caffeinate -dims -w`.
- **`72.47–74.62 tok/s` sum-dec / `61.45–63.07 tok/s` agg-e2e** (`c4 T=0.0` 4× concurrent HTTP SSE, **`+4.9%–7.6%` agg-e2e over R4**) and **`69.70–71.07 tok/s` sum-dec / `58.18–59.69 tok/s` agg-e2e** (`c4 T=0.6`) — powered by **`TokGuard` + `prefill_batch_cold`** (1 batched weight pass for simultaneous cold requests), **Global-Argmax Concave `HETERO_BATCH`** per-stream Bayes packing, and cumulative-survival multi-draft gating.
- **Full OpenAI + Anthropic Native C++ API:** `/v1/chat/completions` (NS + SSE, Thinking ON/OFF), `/v1/completions` (NS + SSE), `/v1/messages` (Anthropic NS + SSE), `/v1/models`, `/health`.
- **`40 s` cold start**, **`395.02 GiB` peak RSS** (`30 GiB` below 425 GiB cap), **`0.00 MB` swap growth**, `0` IOGPU errors.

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

### Key Architecture & Move 37 Round 1 → Round 5 Breakthroughs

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
   - **Full OpenAI `/v1/completions` (NS + SSE)** + upgraded **6/8-gram cooldown-guarded `PromptLookupDrafter`** (`opt-in GLM53_PLD=1`; off by default to preserve `47.3 tok/s` long-context haystack decode).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-lm 0.32.2`) | Move 37 R3 | Move 37 R4 (`c3c9a68`) | Move 37 R5 (Final Winner) | Gain vs C0 / R4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `33.36 s` (no HTTP) | `39 s` | `41 s` | **`40 s`** | Full C++ HTTP + 32K KV + MTP |
| **Peak RSS / Swap Growth** | `358.4 GiB` / `+1.3 MB` | `395.38 GiB` / `+0.00 MB` | `395.02 GiB` / `+0.00 MB` | **`395.02 GiB` / `+0.00 MB`** | **`30 GiB` below cap, `0.00 MB` swap** |
| **Golden Parity (Raw Probe + 4K)** | Reference | `16/16` AR, `16/16` MTP | `16/16` AR/MTP, `8/8` 4K | **`16/16` AR/MTP, `8/8` 4K** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `26.24 tok/s` med | `48.98 / 51.50` | `49.08 / 52.02` | **`49.12–49.32 med / 52.05–52.53 peak`** | **`1.88×–2.00×` vs C0** |
| **`c1 T=0.0` (Raw Probe MTP)** | `26.24 tok/s` | `57.6–61.6 tok/s` | `57.6–61.6 tok/s` | **`57.6–61.6 tok/s`** | **`2.35×` vs C0** |
| **`c1 T=0.6` / `T=1.0` (Stochastic)** | — | `39.6 / 48.0 tok/s` | `37.25 / 44.74 tok/s` | **`38.14 / 51.02 tok/s`** | **`+2.4%` / `+14.0%` vs R4** |
| **`c4 T=0.0` (4× SSE, sum / agg)** | — | `70.15 / 56.04 tok/s` | `73.02 / 58.60 tok/s` | **`72.47–74.62 / 61.45–63.07 tok/s`** | **`+4.9%–7.6%` agg-e2e vs R4** |
| **`c4 T=0.6` (4× SSE, sum / agg)** | — | — | `69.83 / 56.50 tok/s` | **`69.70–71.07 / 58.18–59.69 tok/s`** | **`+3.0%–5.6%` agg-e2e vs R4** |
| **`4K` Cold Prefill (CLI `4096` / HTTP `4106`)** | `419.7 tok/s` | `911.1 / 871.7 tok/s` | `1,157.3 / 1,133.7 tok/s` | **`1,157.9 / 1,138.2–1,139.2 tok/s`** | **`2.76×` vs C0, beats Ultima Forge** |
| **`4K` Warm Prefix Cache TTFT** | `10,090 ms` (cold) | `44.4 ms` | `43.5 ms` | **`43.7 ms`** (`4,105/4,106` cached) | **`231×` vs C0** |
| **`16K` Cold Prefill (CLI `16384` / HTTP `16504`)** | — | `870.2 / 835.6 tok/s` | `1,066.3 / 1,056.5 tok/s` | **`1,068.8 / 1,055.0–1,056.5 tok/s`** | **`+22.8%` CLI / `+26.3%` HTTP vs R3** |
| **`16K` Warm Prefix Cache TTFT** | — | `58.3 ms` | `57.8 ms` | **`57.3 ms`** (`16,503` cached) | **`273×` vs cold 16K** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `FAIL` (4K) | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS` (+ `4K` PASS)** | Verified |
| **Thinking ON/OFF, Anthropic & `/v1/completions`** | — | Chat+Anth PASS | Chat+Anth PASS | **ALL PASS (NS + SSE)** | Verified |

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
MODEL_DIR="$HOME/models/zhipu/GLM-5.3-4bit-MTP" ./start.sh start --port 8119 --max-ctx 32768 --slots 4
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
| `--slots` | `SLOTS` / `GLM53_SLOTS` | `4` | Maximum concurrent decode slots |
| `--metallib` | — | `build/glm53_4bit.metallib` or `metal/kernels_glm53_4bit.metal` | Compiled `.metallib` or runtime `.metal` source |
| — | `GLM53_MTP_K` | `3` | Single-stream MTP draft depth (`0`–`6`) |
| — | `GLM53_C4_MTP_K` | `3` | Multi-stream batched MTP depth (`0`–`3`) |
| — | `GLM53_BAYES_PRUNE` | `2` | Bayes pruner mode (`0`=off, `1`=c1, `2`=c1+c4) |
| — | `GLM53_PLD` | `0` | Set `1` to enable 6/8-gram cooldown-guarded PLD hybrid |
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

Move 37 R4 & R5 directly build upon, adapt, and benchmark against pioneering open-source Apple Silicon / Metal 4.1 + NAX research from the community:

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
