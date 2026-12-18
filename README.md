# glm53-4bit-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine for **`GLM-5.3` 4-bit** (`744B` total / `~40B` active MoE, `395 GiB` on disk, `GlmMoeDsaForCausalLM`: 78 layers = 3 Dense + 75 MoE `256E top-8`, MLA 64H `512+64` with traditional interleaved RoPE, DSA sparse top-2048 indexer across 21 full / 57 shared layers, and embedded/external 4-bit Multi-Token Prediction).

Built and hill-climbed through **Move 37 Rounds 1 & 2** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** running on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`5/5` exact Top-5 rank order, `16/16` bit-exact greedy parity vs `mlx-lm` Control 0, `16/16` bit-exact `AR == MTP`, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB)

- **`49.10 tok/s` median / `52.37 tok/s` peak** (`c1 T=0.0` HTTP SSE, `61.62 tok/s` raw probe `K=4`) — **`1.87×–2.35×` faster than `mlx-lm`** (`26.24 tok/s`), breaking past the `43.1 tok/s` pure-AR DRAM bandwidth ceiling via lossless single-command-buffer MTP.
- **`41.67 tok/s` (`T=0.6`) / `50.39 tok/s` (`T=1.0`)** lossless stochastic decode via Early-Stop Martingale Bayes `K_max=4` + GPU sparse candidate extraction.
- **`64.00 tok/s` sum-dec (`T=0.0`) / `65.78 tok/s` sum-dec (`T=0.6`)** across 4 concurrent HTTP SSE streams (`121.09 tok/s` raw `c4` probe) via Lazy-Fused Multi-Stream `R*` (`K=2`).
- **`740.2 tok/s` (4K) / `715.5 tok/s` (16K)** cold HTTP prefill (`776.4` / `744.5 tok/s` raw C++), **`53.7 ms` (4K) / `100.4 ms` (16K)** warm prefix cache TTFT (`103×–230×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS**.
- **`39.0 s` cold start** (`35.86 s` native Direct-DMA load), **`395.5 GiB` post-load / `406.3 GiB` peak RSS**, **`0.00 MB` swap delta**.

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** 512 GB Mac Studio. If you are deploying across dual Mac Studios (e.g., for full 8-bit weights or multi-Mac tensor parallelism), configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, point-to-point static IPv4 on Thunderbolt Bridge, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

This engine loads native **MLX affine 4-bit (`group_size=64`) `GlmMoeDsaForCausalLM`** checkpoints derived from [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3), with optional embedded or external 4-bit MTP (`mtp.*`) weights:

- **Base 4-bit MLX Checkpoint:** [`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit) (quantized from [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3))
- **With Embedded 4-bit MTP:** Any `GLM-5.3-4bit-MTP` safetensors directory containing `mtp.eh_proj.weight` (or pass an external MTP directory via `GLM53_MTP_DIR` / `--mtp-dir`; if omitted, the engine also checks a sibling `GLM-5.3-MTP-MLX` folder and falls back gracefully to pure AR if no MTP weights are present).

```bash
# Install the Hugging Face CLI if needed (via uv or Homebrew)
hf download mlx-community/GLM-5.3-4bit --local-dir "$HOME/models/zhipu/GLM-5.3-4bit"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Move 37 Round 1 → Round 2 Breakthroughs

1. **Single-Bank 16 GiB UltraFusion Residency (`~395 GiB < 480 GiB` maxWS):** Eliminated multi-bank IOGPU eviction/re-wiring (`0.22 ms` submit overhead, `0.00 MB` swap growth on stock `iogpu.wired_limit_mb=0`), jumping `c1` AR from `3.67` → `30.52 tok/s` (`8.3×`). Optional 3-bank mode remains available via `GLM53_SINGLE_BANK=0`.
2. **16-Thread Direct-DMA (`F_NOCACHE`) Loader + GPU First-Touch Page Striping:** Loads `395 GiB` across 92 safetensors shards in `35.86 s` (`39.0 s` full HTTP ready) with zero macOS UBC double-caching.
3. **Single-CB Fused `Sync + Draft0..K-1 + 78L Verify` MTP + Full `154,880`-Vocab `lm_head`:** Lazily fuses the previous step's exact target MTP KV sync into Draft 0 inside one `MTL4CommandBuffer`, and replaces the truncated 65K draft head (which missed GLM-5 BPE tokens `>= 65536`) with the full `154,880`-vocab `lm_head` (`K=3` acceptance jumped `57.6% → 94.0%`, `+36.3% tok/s`).
4. **Move 37 R2 — Early-Stop Martingale Bayes `K_max=4` + GPU Sparse Candidate Extraction (`T > 0`):** Keeps `T=0.0` locked on zero-overhead single-CB `K=3` while running Wald-identity early-stop Bayes pruning up to `K_max=4` for stochastic decoding (`+11.3%` on `T=0.6`, `+14.3%` on `T=1.0`), 100% mathematically lossless via exact Leviathan/Chen rejection sampling.
5. **Move 37 R2 — Lazy-Fused Multi-Stream `c4` `R*` (`K=2`) + Split `B<=4` vs `B=5..12` `_hi` Kernels:** Splitting `B=5..12` into dedicated `_hi` Metal kernels prevented register inflation in the `B<=4` single-stream hot path while accelerating batched `c4` MTP (`+15.5%` `c4 T=0.0`, `65.78 tok/s` sum-dec / `56.96 tok/s` agg-e2e on `c4 T=0.6`).
6. **Move 37 R2 — Single-Pass FP16 Flash MLA Prefill + Zero-Spill `BN=32 BK=64` Dynamic `BM=32/64` MoE Prefill:** Dropped redundant `p_lo` staging in `mla_sdpa_mpp_pf`, tuned `BK=64` (`8 KiB` TG memory) dynamic `BM=32/64` MoE NAX and `M<=512 BM=64 / M>512 BM=128` dense NAX — pushing live HTTP prefill `+13.9%` (`649.9 → 740.2 tok/s` 4K, `629.6 → 715.5 tok/s` 16K).
7. **8-Thread Parallel Exact Prefix Cache Restore:** Caches 78L MLA KV + 21L Indexer K + MTP KV, cutting 16K warm TTFT by `-22.7%` (`129.9 ms → 100.4 ms`, `230×` faster than cold 16K prefill).

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-lm 0.32.2`) | Move 37 R1 (`v1` Winner) | Move 37 R2 (Final Winner) | Gain vs Control 0 / R1 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `33.36 s` (no HTTP) | `38.92 s` | **`39.0 s`** (`35.86 s` load) | Full HTTP + 32K KV + MTP |
| **Peak RSS / Swap Growth** | `358.4 GiB` / `+1.3 MB` | `406.31 GiB` / `+0.00 MB` | **`406.31 GiB` / `+0.00 MB`** | **`0.00 MB` swap** |
| **Golden Parity (Raw Probe)** | Reference | `5/5`, `16/16` AR, `16/16` MTP | **`5/5`, `16/16` AR, `16/16` MTP** | **100% Lossless** |
| **`c1 T=0.0` (6 prompts, HTTP SSE)** | `26.24 tok/s` med | `49.65 med / 53.80 peak` | **`49.10 med / 52.37 peak`** | **`1.87×–2.00×` vs C0** |
| **`c1 T=0.0` (Raw Probe MTP)** | `26.24 tok/s` | `57.82 tok/s` (`K=3`) | **`61.62 tok/s` (`K=4`)** | **`2.35×` vs C0 / `+6.6%` vs R1** |
| **`c1 T=0.6` (Lossless Stochastic)** | — | `37.44 tok/s` | **`41.67 tok/s`** | **`+11.3%` vs R1** |
| **`c1 T=1.0` (Lossless Stochastic)** | — | `44.10 tok/s` | **`50.39 tok/s`** | **`+14.3%` vs R1** |
| **`c4 T=0.0` (4× SSE, sum-dec / agg-e2e)** | — | `55.41 / 48.16 tok/s` | **`64.00 / 51.74 tok/s`** | **`+15.5%` sum-dec vs R1** |
| **`c4 T=0.6` (4× SSE, sum-dec / agg-e2e)** | — | — | **`65.78 / 56.96 tok/s`** | Multi-stream `R* K=2` |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `419.7 tok/s` | `649.9 / 694.1 tok/s` | **`740.2 / 776.4 tok/s`** | **`1.76×` vs C0 / `+13.9%` vs R1** |
| **`4K` Warm Prefix Cache TTFT** | `10,090 ms` (cold) | `60.3 ms` | **`53.7 ms`** (`4,105/4,106` cached) | **`188×` vs C0 / `-10.9%` vs R1** |
| **`16K` Cold Prefill (HTTP / Raw C++)** | — | `629.6 / 754.3 tok/s` | **`715.5 / 744.5 tok/s`** | **`+13.6%` HTTP vs R1** |
| **`16K` Warm Prefix Cache TTFT** | — | `129.9 ms` | **`100.4 ms`** (`16,503` cached) | **`230×` vs cold / `-22.7%` vs R1** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | `FAIL` (4K) | `3/3 PASS` | **`3/3 PASS`** | Verified |
| **Thinking ON/OFF & Anthropic `/v1/messages`** | — | ALL PASS | **ALL PASS (NS + SSE)** | Verified |

---

## How We Did It & Skills Used

This engine was engineered and hill-climbed using a disciplined theoretical-roofline + noise-controlled A/B + ledger-tracked methodology powered by two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Computes hardware DRAM/FLOP theoretical ceilings first (`22.98 GB/tok` active ÷ `990.7 GB/s` = `43.1 tok/s` AR ceiling), captures an honest Control 0 + bit-exact golden reference before writing code, logs every experiment to a JSONL ledger, and enforces a strict live HTTP qualification gate (parity, `c1`, `c4`, `4K`/`16K` prefill, warm prefix cache, `3/3` 16K Needle, Thinking ON/OFF, Anthropic `/v1/messages`, and `0.00 MB` swap growth).
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Used between rounds to step back from incremental kernel tweaks and surface structural breakthroughs (Single-Bank 16 GiB UltraFusion Residency, Full-Vocab Single-CB Fused MTP, Martingale Bayes Early-Stop Pruner, Split `B<=4` vs `_hi` register-clean Metal kernels, and Zero-Spill `BK=64` NAX MoE tiling).

---

## Self-Contained Recreation Prompt

Want to verify or recreate this exact bare-metal Metal 4.1 engine from scratch on your own Apple M5 Ultra Mac Studio without trusting pre-written code? Paste this prompt into your coding agent (with `inference-optimisation-skill` and `move-37` installed):

```text
Build a 100% mathematically lossless, bare-metal C++20 / Objective-C++ / Metal 4.1 + NAX single-Mac inference engine (`glm53-4bit-metal`) for `GLM-5.3-4bit` (`GlmMoeDsaForCausalLM`: 78 layers = 3 Dense + 75 MoE 256E top-8, MLA 64H 512+64 interleaved RoPE, DSA sparse top-2048 indexer across 21 full / 57 shared layers, and 4-bit MTP) on a single 512 GB Apple M5 Ultra Mac Studio running stock `iogpu.wired_limit_mb=0`.

Follow the `inference-optimisation-skill` and `move-37` playbooks strictly:
1. First compute the exact DRAM roofline (`~23 GB/tok` active / `990.7 GB/s` = `~43.1 tok/s` pure AR) and capture an honest Control 0 + golden Top-5 & 16-token greedy parity reference with `mlx-lm`.
2. Build a native Metal 4.1 (`xcrun -sdk macosx metal -std=metal4.1 -O3 -ffast-math`) engine + `libglm53_metal.dylib` + isolated `uv` FastAPI/uvicorn HTTP server supporting OpenAI `/v1/chat/completions` (SSE + non-stream, `enable_thinking`, `reasoning_effort`) and Anthropic `/v1/messages` (SSE + non-stream).
3. Implement and A/B-verify these core optimizations while keeping `16/16` bit-exact parity (`AR == Control 0` and `AR == MTP`), `3/3` 16K Needle-in-a-Haystack, and `0.00 MB` swap growth:
   - Single-Bank 16 GiB slab Metal 4 residency (`<480 GiB` maxWS) with 16-thread Direct-DMA (`F_NOCACHE`) safetensors loading and GPU first-touch page striping.
   - Single-command-buffer fused `Sync + Draft0..K-1 + 78L Verify` MTP using the full `154,880`-vocab `lm_head` (avoiding 65K OOV misses).
   - Zero-spill split `B<=4` vs `B=5..12` `_hi` Metal GEMV/MoE kernels (keeping `B<=4` register pressure minimal for `c1` while accelerating `c4`).
   - Single-pass FP16 NAX Flash MLA prefill (`mla_sdpa_mpp_pf`) + zero-spill `BN=32 BK=64` (`8 KiB` TG mem) dynamic `BM=32/64` MoE NAX prefill + `M<=512 BM=64 / M>512 BM=128` dense NAX.
   - Lossless `T>0` Leviathan/Chen speculative sampling with Early-Stop Martingale Bayes `K_max=4` on `c1` and Lazy-Fused Multi-Stream `R*` (`K=2`) on `c4`.
   - 8-thread parallel exact prefix cache (78L MLA KV + 21L Indexer K + MTP KV).
4. Record every experiment in a JSONL ledger and pass the full live HTTP qualification gate (`c1 T=0/0.6/1.0`, `c4 T=0/0.6`, `4K`/`16K` cold + warm prefill, `3/3` 16K Needle, Thinking ON/OFF, Anthropic NS+SSE, `0.00 MB` swap delta).
```

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build compiled Metal 4.1 library (.metallib) + C++20/ObjC++ shared library & test harness
make -j8

# Create isolated Python virtual environment with uv
uv sync
```

### 2. Start the Server

```bash
# Start with start.sh (background daemon with health check)
MODEL_DIR="$HOME/models/zhipu/GLM-5.3-4bit-MTP" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or pass CLI flags directly to start.sh or server.py
./start.sh start --model "$HOME/models/zhipu/GLM-5.3-4bit-MTP" --port 8119 --max-ctx 32768 --slots 4
uv run python server.py --model "$HOME/models/zhipu/GLM-5.3-4bit-MTP" --host 0.0.0.0 --port 8119
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`server.py` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `GLM53_MODEL` | `$HOME/models/zhipu/GLM-5.3-4bit-MTP` | Path to GLM-5.3-4bit(-MTP) model directory |
| `--mtp-dir` | `MTP_DIR` / `GLM53_MTP_DIR` | *(auto-detect)* | Optional external 4-bit MTP directory |
| `--model-name` | `MODEL_NAME` / `GLM53_MODEL_NAME` | `GLM-5.3-4bit` | Model ID advertised on `/v1/models` |
| `--host` | `HOST` / `GLM53_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `GLM53_PORT` | `8119` | HTTP listen port |
| `--max-ctx` | `MAX_CTX` / `GLM53_MAX_CTX` | `32768` | Maximum KV cache length (`2048`–`131072`) |
| `--slots` | `SLOTS` / `GLM53_SLOTS` | `4` | Maximum concurrent decode slots |
| `--mtp-k` (`server.py`) | `GLM53_MTP_K` | `3` | Single-stream MTP draft depth (`0`–`6`) |
| `--c4-mtp-k` (`server.py`) | `GLM53_C4_MTP_K` | `2` | Multi-stream batched MTP depth (`0`–`3`) |
| `--bayes-prune` (`server.py`) | `GLM53_BAYES_PRUNE` | `2` | Bayes pruner mode (`0`=off, `1`=c1, `2`=c1+c4) |
| `--single-bank` (`server.py`) | `GLM53_SINGLE_BANK` | `1` | `1`=single-bank 16 GiB slabs, `0`=3-bank split |
| `--metallib` (`server.py`) | — | `build/glm53_4bit.metallib` | Explicit path to compiled `.metallib` |
| — | `GLM53_NO_MTP` | `0` | Set `1` to disable MTP (pure AR) |
| — | `GLM53_DRAFT_FULL` | `1` | `1`=full `154,880`-vocab MTP `lm_head` |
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
# Run native C++ golden parity + speed sweep
./build/glm53-test "$HOME/models/zhipu/GLM-5.3-4bit-MTP" build/glm53_4bit.metallib parity

# Run full live HTTP qualification gate against a running server
uv run python qual_gate.py http://127.0.0.1:8119 /tmp/glm53_qual.json
```

---

## License

MIT — see [LICENSE](LICENSE).
