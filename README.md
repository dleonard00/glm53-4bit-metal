# glm53-4bit-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native HTTP/SSE server for **`GLM-5.3` 4-bit** (`744B` total / `~40B` active MoE, `395 GiB` on disk, `GlmMoeDsaForCausalLM`: 78 layers = 3 Dense + 75 MoE `256E top-8`, MLA 64H `512+64` with traditional interleaved RoPE, DSA sparse top-2048 indexer across 21 full / 57 shared layers, full **BF16 KV cache**, and embedded/external 4-bit Multi-Token Prediction).

Built and hill-climbed through **Move 37 Rounds 1 → 4** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** running on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`16/16` bit-exact greedy parity vs `mlx-lm` Control 0, `16/16` bit-exact `AR == MTP`, `8/8` exact 4K Non-Absorbed vs Absorbed parity, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Move 37 R4)

- **`1,157.3 tok/s` (4K CLI, `3.54 s`) / `1,133.7–1,136.1 tok/s` (4K Cold HTTP, 4,106 tok)** — **`2.76×` faster than `mlx-lm`** (`419.7 tok/s`), **`+30%` over R3**, and beating Ultima Forge's `1,145.4 tok/s` 4K MLX4 prefill benchmark via Non-Absorbed Masked FlashMLA (`D=256+256`), direct-gather `BM=128 BK=128` MoE NAX, and homogeneous `bf16×bf16` NAX PV.
- **`1,066.3 tok/s` (16K CLI, `15.36 s`) / `1,056.5 tok/s` (16K Cold HTTP, 16,503–16,504 tok)** — **`+26.4%` over R3** (`835.6 tok/s`) via balanced `2×8K` chunking (`max_batch=8448`), 8-bit 256-bin byte-radix top-k, and `bf16×bf16` FlashMLA.
- **`43.5 ms` (4K) / `57.8 ms` (16K)** warm prefix cache TTFT (`270×` faster than cold 16K prefill), **`3/3` cold 16K Needle-in-a-Haystack PASS** (`10% / 50% / 90%`) + **`4K` Needle PASS**.
- **`49.08 tok/s` median / `52.02 tok/s` peak** (`c1 T=0.0` native C++ HTTP SSE, `61.62 tok/s` raw probe `K=4`) — **`1.87×–2.35×` faster than `mlx-lm`** (`26.24 tok/s`), breaking past the `43.1 tok/s` pure-AR DRAM bandwidth ceiling via single-CB fused MTP, with short-prompt TTFT cut `-19%` (`304–371 ms`).
- **`73.02 tok/s` sum-dec / `58.60 tok/s` agg-e2e** (`c4 T=0.0` 4× concurrent HTTP SSE) and **`69.83–71.03 tok/s` sum-dec** (`c4 T=0.6`) — zero Python/GIL decode overhead via native C++20 `glm53-http` + O(1) ByteLevel BPE detokenizer (`0/1556` mismatches vs `PreTrainedTokenizerFast`), matching raw diverse C++ CLI (`71.74 tok/s`).
- **`39–41 s` cold start**, **`395.02 GiB` peak RSS** (`11.3 GiB` lower than R2, well under `430 GiB`), **`0.00 MB` swap growth**, `0` IOGPU errors.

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

### Key Architecture & Move 37 Round 1 → Round 4 Breakthroughs

1. **Single-Bank / 3-Bank UltraFusion Residency (`~395.0 GiB < 480 GiB` maxWS):** Eliminates IOGPU eviction/re-wiring (`0.00 MB` swap growth on stock `iogpu.wired_limit_mb=0`), with 16-thread Direct-DMA (`F_NOCACHE`) safetensors loading and GPU first-touch page striping.
2. **Single-CB Fused `Sync + Draft0..K-1 + 78L Verify` MTP + Full `154,880`-Vocab `lm_head`:** Lazily fuses the previous step's exact target MTP KV sync into Draft 0 inside one `MTL4CommandBuffer`, eliminating 65K OOV misses (`K=3` acceptance `57.6% → 94.0%`, `+36.3% tok/s`).
3. **Move 37 R2 — Early-Stop Martingale Bayes `K_max=4` + Lazy-Fused Multi-Stream `R*` (`K=2`) + Split `_hi` Kernels:** Unbiased Leviathan/Chen stochastic speculative decoding (`T > 0`) and register-clean split `B<=4` vs `B=5..12` Metal kernels.
4. **Move 37 R4 — `BM=128 BK=128` Padded `Ws[64×136]` Direct-Gather NAX MoE & Dense Q4 GEMMs (`metal/kernels_r4.metal`):**
   - Padded `Ws[64×136]` threadgroup staging (zero bank conflicts), `0x4300` bitwise BF16 nibble dequantization, pre-barrier Q4 weight prefetching, and `execution_simdgroup` `16×32×16` NAX tiles (`q_b_proj` hits `121.2 TFLOPS`, `o_proj` hits `116.3 TFLOPS`, routed 256E MoE hits `106.5 TFLOPS`).
   - Direct-gather `moe_pf_up_seg128_mlx4` reads `x_norm[sorted_tok[r]]` directly and computes in-register SwiGLU, eliminating `moe_pf_gather_x` (`-402 MB/layer`) and TG epilogue staging.
   - 8-bit 256-bin byte-radix top-2048 selection (`mla_index_topk_r8`, 4 passes vs 8) + subblock `pos < 2048` skip (`-16%` to `-17%` indexer latency).
5. **Move 37 R4 — Homogeneous `bf16×bf16` FlashMLA + Non-Absorbed Masked FlashMLA (`D=256+256`):**
   - `mla_sdpa_mpp_pf_bf` switches PV from mixed `half×bfloat` to native homogeneous `bfloat×bfloat` NAX tiles with reversed row scheduling (`-19%` SDPA latency at 4K and `-20%` at 16K, `8/8` exact parity).
   - For `L_kv <= 4352`, `mla_sdpa_dense_nax_256` runs non-absorbed masked FlashMLA (`D_qk=256, D_v=256`) with `BK=128` `mla_kv_proj_k/v` overlapped with `q_b_proj` and `mla_q_rope_inplace` on all 57 shared layers — cutting 4K SDPA FLOPs nearly in half with zero extra RAM (`pool_a` aliasing) and `8/8` exact parity.
   - Balanced `2×8K` chunking (`max_batch=8448`) eliminates the 3rd chunk on 16K prompts (`16,504 = 2 × 8,252`).
6. **Move 37 R4 — Native C++20 HTTP/SSE Server (`build/glm53-http`) + P-Core QoS Pinning:**
   - Moves the entire HTTP/1.1 Keep-Alive + chunked SSE serving loop, batching scheduler, and O(1) ByteLevel BPE detokenizer (`src/bpe_detok.hpp`) into native C++20 with zero Python/GIL overhead during decode (retaining a lightweight `tokenizer_helper.py` sidecar strictly for one-time Jinja chat template rendering, plus full `GLM53_USE_PYTHON_SERVER=1` fallback to `server.py`).
   - Dedicated C++ GPU worker thread pinned to `QOS_CLASS_USER_INTERACTIVE` + empirically validated `M0` (`15 ms` spin → kernel wait, winning sandwich A/B over pure wait, full spin, and adaptive tail) + emit-before-save & emit-before-prime deferred last-chunk MTP KV priming (`100%` bit-exact).
   - Note on DFlash2: We evaluated public GLM-5.3 DFlash2 drafters (`incoai/GLM-5.3-DFlash2` `4.92 GB` BF16, `RedHatAI/GLM-5.3-speculator.dflash2-FP8` `2.12 GB` FP8, `AlayaNeW/GLM-5.3-DFlash2`). On a single M5 Ultra (`990.7 GB/s`), verifying an 8-token DFlash2 block reads `~12.74 GB` of distinct MoE experts (`~107 ms/step`) + `3–5 ms` draft + `2–5 GiB` extra RSS, losing to bundled 4-bit MTP (`~1.2 ms/draft`, `0` extra RAM, BF16 KV preserved) — independently confirmed by `@LazyLocalLLM` (`37.97` vs `47.19 tok/s`).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-lm 0.32.2`) | Move 37 R2 | Move 37 R3 | Move 37 R4 (Final Winner) | Gain vs C0 / R3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `33.36 s` (no HTTP) | `39.0 s` | `39 s` | **`39–41 s`** | Full native C++ HTTP + 32K KV + MTP |
| **Peak RSS / Swap Growth** | `358.4 GiB` / `+1.3 MB` | `406.31 GiB` / `+0.00 MB` | `395.38 GiB` / `+0.00 MB` | **`395.02 GiB` / `+0.00 MB`** | **`-11.3 GiB` vs R2, `0.00 MB` swap** |
| **Golden Parity (Raw Probe)** | Reference | `16/16` AR, `16/16` MTP | `16/16` AR, `16/16` MTP | **`16/16` AR, `16/16` MTP, `8/8` 4K** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `26.24 tok/s` med | `49.10 med / 52.37 peak` | `48.98 med / 51.50 peak` | **`49.08 med / 52.02 peak`** | **`1.87×–1.98×` vs C0**, TTFT `-19%` |
| **`c1 T=0.0` (Raw Probe MTP)** | `26.24 tok/s` | `61.62 tok/s` (`K=4`) | `57.6–61.6 tok/s` | **`57.6–61.6 tok/s`** | **`2.35×` vs C0** |
| **`c1 T=0.6` / `T=1.0` (Stochastic)** | — | `41.67 / 50.39 tok/s` | `39.6 / 48.0 tok/s` | **`37.3–39.6 / 44.7–50.2 tok/s`** | Unbiased Leviathan/Chen MTP |
| **`c4 T=0.0` (4× SSE, sum / agg)** | — | `64.00 / 51.74 tok/s` | `70.15 / 56.04 tok/s` | **`73.02 / 58.60 tok/s`** | **`+4.1%` sum / `+4.6%` agg vs R3** |
| **`c4 T=0.6` (4× SSE, sum / agg)** | — | `65.78 / 56.96 tok/s` | — | **`69.83–71.03 / 56.50 tok/s`** | **`+6.2%–8.0%` vs R2** |
| **`4K` Cold Prefill (CLI `4096` / HTTP `4106`)** | `419.7 tok/s` | `776.4 / 740.2 tok/s` | `911.1 / 871.7 tok/s` | **`1,157.3 / 1,133.7–1,136.1 tok/s`** | **`2.76×` vs C0 / `+27%–30%` vs R3** |
| **`4K` Warm Prefix Cache TTFT** | `10,090 ms` (cold) | `53.7 ms` | `44.4 ms` | **`43.5 ms`** (`4,105/4,106` cached) | **`232×` vs C0 / `-2.0%` vs R3** |
| **`16K` Cold Prefill (CLI `16384` / HTTP `16504`)** | — | `744.5 / 715.5 tok/s` | `870.2 / 835.6 tok/s` | **`1,066.3 / 1,056.5 tok/s`** | **`+22.5%` CLI / `+26.4%` HTTP vs R3** |
| **`16K` Warm Prefix Cache TTFT** | — | `100.4 ms` | `58.3 ms` | **`57.8 ms`** (`16,503` cached) | **`270×` vs cold / `-42.4%` vs R2** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `FAIL` (4K) | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS` (+ `4K` PASS)** | Verified |
| **Thinking ON/OFF & Anthropic `/v1/messages`** | — | ALL PASS | ALL PASS | **ALL PASS (NS + SSE)** | Verified |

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
# Start native C++ HTTP/SSE server (default) with start.sh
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
| — | `GLM53_C4_MTP_K` | `2` | Multi-stream batched MTP depth (`0`–`3`) |
| — | `GLM53_BAYES_PRUNE` | `2` | Bayes pruner mode (`0`=off, `1`=c1, `2`=c1+c4) |
| — | `GLM53_R4_NONABS` | `1` | `1`=Non-Absorbed Masked FlashMLA for `L_kv<=4352` |
| — | `GLM53_R4_SDPA` | `1` | Absorbed FlashMLA PV mode (`0`=half×bf, `1`=bf×bf, `2`=fp16×fp16) |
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

Move 37 R4 directly builds upon, adapts, and benchmarks against pioneering open-source Apple Silicon / Metal 4.1 + NAX research from the community:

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
