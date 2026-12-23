# glm53-4bit-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and native HTTP server for **[`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit)** (quantized from [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)), built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

GLM-5.3 is a massive 744-billion-parameter Mixture-of-Experts model (40 billion active parameters per token, ~395 GB on disk in Apple's 4-bit **MLX** quantized format). This engine fits the entire 744B model, its full 16-bit precision (**BF16**) conversation memory cache, and optional 4-bit multi-token prediction heads cleanly inside unified memory with **0 MB of disk swap**—delivering **1.9x faster single-user generation**, **2.7x faster 4K prompt reading**, and **64 simultaneous users** with 100% mathematically lossless output.

## Performance at a Glance

![glm53-4bit-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with default macOS memory settings, zero swap growth, and zero GPU errors:

| Benchmark | Stock Baseline (`mlx-lm`) | `glm53-4bit-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 26.2 tokens/s | **50.5 tokens/s** (**52.2** thinking / **58.0** CLI) | **1.9x faster** |
| **Single-User Speed (creative, temp 0.6 / 1.0)** | 25.9 / 25.9 tokens/s | **39.8** / **46.3 tokens/s** | **1.5x / 1.8x faster** (100% lossless) |
| **Code & File Editing (verbatim edits)** | 25.1 tokens/s *(20.7 e2e)* | **168.4 tokens/s** (140.6 full 423-token file) | **6.7x faster** |
| **16 Simultaneous Users** | 65.4 e2e / 80.0 comb *(9/16 OK)* | **133.4 tokens/s** end-to-end (**161.9** combined) | **2.0x** e2e / **2.0x** comb (16/16 OK) |
| **32 Simultaneous Users** | 82.7 e2e / 92.9 comb *(19/32 OK)* | **191.1 tokens/s** end-to-end (**230.4** combined) | **2.3x** e2e / **2.5x** comb (32/32 OK) |
| **64 Simultaneous Users** | 83.0 e2e / 96.8 comb *(22/64 OK)* | **274.8 tokens/s** end-to-end (**348.7** combined) | **3.3x** e2e / **3.6x** comb (64/64 OK) |
| **4K Prompt Reading (cold / exact repeat)** | 419.7 tokens/s *(492.2 at 7.4K)* / 127.6 ms | **1,139.7 tokens/s** / **1.8 ms** repeat | **2.7x faster** cold (**71x** repeat) |
| **16K Prompt Reading (cold / exact repeat)** | 211.3 tokens/s *(29.8K tok)* / 210.1 ms | **1,054.3 tokens/s** / **2.2 ms** repeat | **5.0x** cold (**95x** repeat), 3/3 needle pass |
| **Cold Startup / Peak Memory** | 67.9 s HTTP / 370.1 GiB *(+108.5 MB swap)* | **38.6 s** HTTP ready / **~395.1 GB** RAM | **1.8x faster** HTTP start; **0 MB** swap (64 slots) |

*Note on stock `mlx_lm.server` concurrency & memory: under burst concurrency, Python's `ThreadingHTTPServer` dropped/reset connections (`c16`: 9/16 OK, `c32`: 19/32 OK, `c64`: 22/64 OK), and the stock server reached `370.1 GiB` peak RSS with `+108.5 MB` swap delta (`460.3 ms` 4K / `1,220.1 ms` 16K tail-edit latency).*

## What This Engine Accomplishes

- **Runs a frontier 744B model on one workstation with zero swap:** Streams all 395 GB across 92 weight files directly into GPU-resident memory with a single elastic conversation memory pool, staying at **~395.1 GB** even under 64 simultaneous users and 16K prompts.
- **Nearly doubles single-user speed and triples prompt reading:** Combines built-in 4-bit multi-token prediction with Apple M5 matrix-acceleration shaders to hit **50.5 tokens/s** single-user generation and **1,139.7 tokens/s** 4K prompt reading—matching stock output bit-for-bit.
- **Scales to 64 simultaneous users:** Reaches **274.8 tokens/s** end-to-end (**348.7 tokens/s** combined decode) across 64 concurrent users (**229.7 tokens/s** end-to-end under creative sampling).
- **Sub-2 ms repeat prompts and 168 tokens/s code edits:** Replays repeated 4K prompts in **1.77 ms** and 16K prompts in **2.15 ms**, while accelerating verbatim code refactoring to **168.4 tokens/s**.
- **Full native OpenAI and Anthropic HTTP server:** Runs directly in C++20 with zero Python overhead during generation, supporting streaming and non-streaming `/v1/chat/completions` (thinking on/off), `/v1/completions`, and Anthropic `/v1/messages`.

## How We Achieved These Improvements

- **Apple M5 Matrix Acceleration Across Every Layer:** Hand-tuned **Metal 4.1** (Apple's GPU programming framework) shaders unpack 4-bit MLX weights directly into registers with bank-conflict-free staging and fused activation math, reaching over 95% of the M5 Ultra's peak matrix throughput on 4K and 16K prompt reading. For multi-user attention, 32 attention heads run in lockstep to speed up attention by over 4x on larger batches.
- **Three-Way Concurrent Mixture-of-Experts Execution:** Across GLM-5.3's 256 routed experts per layer, a single GPU router splits active experts into three parallel paths—lightweight vector kernels for 1–2 tokens, double-buffered tiles for 3–16 tokens, and high-occupancy wide tiles for busy experts—executing simultaneously in one GPU wave.
- **GPU-Chained Multi-Token Prediction + Escalating Code-Edit Lookup:** Native 4-bit multi-token prediction drafts multiple candidate tokens inside GPU-chained command buffers with no CPU round-trips in between, paired with an online statistical pruner that adapts draft depth to live acceptance rates. For code editing, prompt-lookup decoding matches phrases across edit boundaries and escalates up to 127 verified tokens per pass.
- **Single Elastic 64-Slot Conversation Memory Pool:** A demand-paged contiguous memory pool shares 128K tokens of virtual capacity dynamically across up to 64 active users (for example, 64 users at 2K tokens or 4 users at 32K tokens) with live in-place resizing and zero startup allocation stalls.
- **Deferred Post-First-Token Prefix Caching:** Exact-repeat snapshots save asynchronously on the GPU *after* the first token is already sent to the client—adding zero latency to cold prompts while cutting warm repeat latency to **1.8 ms** (4K) and **2.2 ms** (16K). Live-slot prefix reuse and a 4-worker parallel tokenizer pool also cut warm tail-edit latency by 24%.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **65.9%** raw overall → **65.9%** nuanced adjusted overall (**+0.0 pts**; 26 `answer_in_thinking` items under standard reasoning budget on `ARC-AGI`/`AMC/AIME`).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `GSM8K` **100.0%**, `Multilingual MMLU` **80.0%**, `AMC/AIME` **70.0%**, `SEAL-Tools` **70.0%**.
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that structure an AI assistant's workflow around disciplined measurement, verification, and creative problem-solving:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline-first hardware modeling, exact baseline parity verification against stock `mlx-lm`, noise-controlled A/B experiments, and full live-server qualification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used whenever incremental kernel gains level off to reframe bottlenecks and introduce structural leaps—including three-way concurrent Mixture-of-Experts execution, GPU-chained multi-token prediction, an elastic 64-slot conversation memory pool, and deferred post-first-token repeat caching.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS memory settings (`0 MB` swap growth; no system tweaks needed).
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20; compiles Metal 4.1 shaders automatically at runtime even without full Xcode), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the 4-bit MLX checkpoint (~395 GB). If you have a `GLM-5.3-4bit-MTP` checkpoint with embedded 4-bit multi-token prediction weights (or an external multi-token prediction directory passed via `--mtp-dir`), the engine uses it automatically; otherwise it falls back cleanly to standard generation:

```bash
hf download mlx-community/GLM-5.3-4bit \
  --local-dir "$HOME/models/zhipu/GLM-5.3-4bit"
```

### 2. Build & Start the Server

```bash
# Build native C++20 HTTP server, test suite, and shared library
make -j4

# Set up the isolated Python environment for the tokenizer helper
uv sync

# Start the native C++ HTTP server (up to 64 elastic concurrent slots)
MODEL_DIR="$HOME/models/zhipu/GLM-5.3-4bit-MTP" \
./start.sh start --port 8119 --max-ctx 32768 --slots 64

# Check status, restart, or stop
./start.sh status
./start.sh restart
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions (with thinking enabled)
curl -s http://127.0.0.1:8119/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-4bit",
    "messages": [{"role": "user", "content": "Write a fast Python matrix-exponentiation Fibonacci function."}],
    "temperature": 0.6,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "high"}
  }'

# Anthropic-compatible Messages API
curl -s http://127.0.0.1:8119/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-4bit",
    "max_tokens": 256,
    "thinking": {"type": "disabled"},
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Apple Silicon GLM-5.3 Community:** [`@LazyLocalLLM`](https://x.com/LazyLocalLLM/status/2131403134408991219) (Loaf, [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra)) for bank-conflict-free 4-bit matrix staging, direct-gather Mixture-of-Experts kernels, fast radix top-k selection, and empirical multi-token prediction vs DFlash2 benchmarks; [`@u1tra_instinct`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit) (`drowzeys`) for upstream M5 Ultra GLM-5.3 Metal kernels; and [`@ashxhart`](https://x.com/ashxhart) (Ash Hart) & TensorFold contributors for the foundational Metal engine architecture.
- **Prefill & Speculative Benchmarks:** [`@VTX_727`](https://x.com/VTX_727/status/2129959061118468563) (Ultima Forge, [video post](https://x.com/VTX_727/status/2129957474665128219)) for setting the 4K 4-bit MLX prompt-reading benchmark target and sharing attention and barrier-wave insights; [`@BobClawblaw`](https://x.com/BobClawblaw/status/2128835952944546271) for motivating our comparison of DFlash2 drafters vs native multi-token prediction; and Inco AI ([`incoai/GLM-5.3-DFlash2`](https://huggingface.co/incoai/GLM-5.3-DFlash2)), RedHatAI ([`RedHatAI/GLM-5.3-speculator.dflash2-FP8`](https://huggingface.co/RedHatAI/GLM-5.3-speculator.dflash2-FP8)), and AlayaNeW ([`AlayaNeW/GLM-5.3-DFlash2`](https://huggingface.co/AlayaNeW/GLM-5.3-DFlash2)) for public GLM-5.3 DFlash2 checkpoints evaluated in our roofline audit.
- **Prefix Caching, Prompt Lookup & Sampling:** Daniel Dalcu (`@ddalcu` / `@CerebralCoding_`) and `mlx-lm` contributors for [`mlx-lm` PR `#1825`](https://github.com/ml-explore/mlx-lm/pull/1825); Apoorv Saxena (`@apoorvumang`) for [Prompt Lookup Decoding](https://github.com/apoorvumang/prompt-lookup-decoding); and Yaniv Leviathan et al. ([`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192)) & Charlie Chen et al. ([`arXiv:2302.01318`](https://arxiv.org/abs/2302.01318)) for lossless speculative rejection sampling.
- **Model, Format & Methodology:** Zhipu / Z.ai ([`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)), `mlx-community` ([`mlx-community/GLM-5.3-4bit`](https://huggingface.co/mlx-community/GLM-5.3-4bit)), Apple MLX ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)), [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (`@0xSero` / Sybil Solutions), and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([DannyMac180 / Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
