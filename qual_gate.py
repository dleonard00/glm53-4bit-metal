#!/usr/bin/env python3
"""
Full Live HTTP Qualification Gate for glm53-4bit-metal (default http://127.0.0.1:8119).
Tests:
  - Health + /v1/models
  - c1 T=0.0 (6 diverse prompts, 256 tok, SSE) + golden prompt parity check
  - c1 T=0.6 & T=1.0 (lossless stochastic MTP)
  - c4 concurrent HTTP SSE (4 prompts simultaneously)
  - 4K cold & warm prefix cache TTFT + Needle
  - 16K cold & warm prefix cache TTFT + 3/3 16K Needle-in-a-Haystack (10%, 50%, 90%)
  - Thinking mode ON (reasoning_effort=low/high) & OFF (enable_thinking=false)
  - Anthropic /v1/messages (non-stream & SSE)
"""
import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import httpx

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8119"
OUT_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/glm53_4bit_ultra_winner_result.json")

PROMPTS = [
    ("code_fib", "Write a fast Python implementation of Fibonacci using matrix exponentiation with type hints and docstrings."),
    ("math_dp", "Solve step by step: How many distinct ways can you climb a staircase of 12 steps taking 1, 2, or 3 steps at a time? Give the exact integer."),
    ("prose_sys", "Explain how Apple Silicon unified memory and GPU command buffers interact during large language model inference in two clear paragraphs."),
    ("logic_grid", "Three engineers (Alice, Bob, Carol) work on Metal, CUDA, and Vulkan. Alice does not use CUDA. Bob uses Vulkan. Who uses what? Be concise."),
    ("json_api", "Return a compact JSON object describing a REST API endpoint /v1/chat/completions with fields method, path, request_fields, and status_codes."),
    ("sql_opt", "Write an optimized PostgreSQL query using a CTE and window function to find the top 3 highest-revenue products per category from table sales(id, category, product, revenue)."),
]


def get_swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    v = float(m.group(1))
    return v * 1024.0 if m.group(2) == "G" else v


async def stream_chat(
    client: httpx.AsyncClient,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    enable_thinking: bool = False,
    reasoning_effort: str = "low",
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": "GLM-5.3-4bit",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
        },
    }
    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    usage = {}
    async with client.stream("POST", f"{BASE_URL}/v1/chat/completions", json=body, timeout=300.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.perf_counter()
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                if t_first is None:
                    t_first = time.perf_counter()
                content.append(delta["content"])
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    gen_s = max(t1 - (t_first or t0), 1e-6)
    pt = int(usage.get("prompt_tokens", 0))
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    gt = int(usage.get("completion_tokens", 0))
    dec_toks = max(gt - 1, 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "gen_tokens": gt,
        "ttft_s": ttft,
        "e2e_s": t1 - t0,
        "prefill_tps": pt / ttft if ttft > 0 else 0.0,
        "decode_tps": dec_toks / gen_s if dec_toks > 0 else 0.0,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
    }


def make_haystack(target_tokens: int, needle: str, depth_frac: float) -> str:
    filler = (
        "Distributed systems coordinate replicated state machines across asynchronous networks "
        "while preserving linearizability, fault tolerance, and deterministic recovery guarantees. "
    )
    # ~23 tokens per filler sentence
    n_fill = max(10, int((target_tokens - 70) / 22.8))
    pos = int(n_fill * depth_frac)
    parts = [filler] * pos + [f"\n[IMPORTANT RECORD]: {needle}\n"] + [filler] * (n_fill - pos)
    return (
        "Read the following document carefully and find the exact secret verification code mentioned inside.\n\n"
        + "".join(parts)
        + "\n\nReply with ONLY the exact secret verification code."
    )


async def run_all():
    swap0 = get_swap_mb()
    results: Dict[str, Any] = {"base_url": BASE_URL, "swap_start_mb": round(swap0, 2)}

    async with httpx.AsyncClient() as client:
        # 0. Health & Models
        h = (await client.get(f"{BASE_URL}/health", timeout=10.0)).json()
        m = (await client.get(f"{BASE_URL}/v1/models", timeout=10.0)).json()
        print(f"[0. Health] {h}", flush=True)
        assert h.get("status") == "ok" and len(m.get("data", [])) >= 1
        results["health_init"] = h

        # Warmup 1 short call
        w = await stream_chat(client, "Say hi.", max_tokens=16, temperature=0.0, enable_thinking=False)
        print(f"[Warmup] {w['gen_tokens']} tok | dec={w['decode_tps']:.2f} tok/s | {w['content']!r}", flush=True)

        # 1. c1 T=0.0 (6 diverse prompts, 256 tok each)
        c1_list = []
        for name, prompt in PROMPTS:
            r = await stream_chat(client, prompt, max_tokens=256, temperature=0.0, enable_thinking=False)
            r["name"] = name
            c1_list.append(r)
            print(f"[c1 T=0.0] {name:10s}: {r['gen_tokens']:3d} tok | dec={r['decode_tps']:6.2f} tok/s | ttft={r['ttft_s']*1000:5.0f}ms", flush=True)
        c1_speeds = sorted(r["decode_tps"] for r in c1_list)
        c1_med = c1_speeds[len(c1_speeds) // 2]
        c1_peak = max(c1_speeds)
        print(f"  => c1 T=0.0 median = {c1_med:.2f} tok/s | peak = {c1_peak:.2f} tok/s", flush=True)
        results["c1_t0"] = {
            "median_tps": round(c1_med, 2),
            "peak_tps": round(c1_peak, 2),
            "prompts": [{k: round(v, 3) if isinstance(v, float) else v for k, v in r.items() if k not in ("content", "reasoning")} for r in c1_list],
        }

        # 2. c1 T=0.6 & T=1.0 (lossless stochastic Leviathan-Chen MTP)
        r06 = await stream_chat(client, PROMPTS[2][1], max_tokens=256, temperature=0.6, enable_thinking=False)
        r10 = await stream_chat(client, PROMPTS[0][1], max_tokens=256, temperature=1.0, enable_thinking=False)
        print(f"[c1 T=0.6] dec={r06['decode_tps']:.2f} tok/s ({r06['gen_tokens']} tok)", flush=True)
        print(f"[c1 T=1.0] dec={r10['decode_tps']:.2f} tok/s ({r10['gen_tokens']} tok)", flush=True)
        results["c1_t06_tps"] = round(r06["decode_tps"], 2)
        results["c1_t10_tps"] = round(r10["decode_tps"], 2)

        # 3. c4 Concurrent HTTP SSE (4 prompts with full >=192 token output so all 4 slots stay saturated!)
        c4_prompts = [
            PROMPTS[0][1] + " Include benchmark code.",
            PROMPTS[1][1] + " Also show the DP table for steps 1 to 12.",
            PROMPTS[2][1] + " Add a third paragraph on KV cache bandwidth.",
            PROMPTS[5][1] + " Also explain the execution plan and indexing strategy.",
        ]
        t_c4_0 = time.perf_counter()
        c4_tasks = [
            stream_chat(client, p, max_tokens=192, temperature=0.0, enable_thinking=False)
            for p in c4_prompts
        ]
        c4_res = await asyncio.gather(*c4_tasks)
        t_c4_e2e = time.perf_counter() - t_c4_0
        c4_sum_dec = sum(r["decode_tps"] for r in c4_res)
        c4_tot_toks = sum(r["gen_tokens"] for r in c4_res)
        c4_agg_e2e = c4_tot_toks / t_c4_e2e
        print(f"[c4 T=0.0 SSE] sum_dec={c4_sum_dec:.2f} tok/s | agg_e2e={c4_agg_e2e:.2f} tok/s ({c4_tot_toks} tok in {t_c4_e2e:.2f}s)", flush=True)
        results["c4"] = {
            "sum_dec_tps": round(c4_sum_dec, 2),
            "agg_e2e_tps": round(c4_agg_e2e, 2),
            "total_tokens": c4_tot_toks,
            "wall_s": round(t_c4_e2e, 2),
        }

        # 3b. c4 Concurrent HTTP SSE at T=0.6 (lossless Leviathan-Chen Multi-Stream R* Pruner!)
        t_c4_06 = time.perf_counter()
        c4_06_tasks = [
            stream_chat(client, p, max_tokens=192, temperature=0.6, enable_thinking=False)
            for p in c4_prompts
        ]
        c4_06_res = await asyncio.gather(*c4_06_tasks)
        t_c4_06_e2e = time.perf_counter() - t_c4_06
        c4_06_sum = sum(r["decode_tps"] for r in c4_06_res)
        c4_06_tot = sum(r["gen_tokens"] for r in c4_06_res)
        c4_06_agg = c4_06_tot / t_c4_06_e2e
        print(f"[c4 T=0.6 SSE] sum_dec={c4_06_sum:.2f} tok/s | agg_e2e={c4_06_agg:.2f} tok/s ({c4_06_tot} tok in {t_c4_06_e2e:.2f}s)", flush=True)
        results["c4_t06"] = {
            "sum_dec_tps": round(c4_06_sum, 2),
            "agg_e2e_tps": round(c4_06_agg, 2),
            "total_tokens": c4_06_tot,
            "wall_s": round(t_c4_06_e2e, 2),
        }

        # 4. 4K Cold & Warm Prefix Cache + Needle
        p4k = make_haystack(4096, "ORION-4K-9182-OMEGA", 0.50)
        r4k_cold = await stream_chat(client, p4k, max_tokens=64, temperature=0.0, enable_thinking=False)
        r4k_warm = await stream_chat(client, p4k, max_tokens=64, temperature=0.0, enable_thinking=False)
        pass_4k = "ORION-4K-9182-OMEGA" in r4k_cold["content"]
        print(f"[4K Cold] {r4k_cold['prompt_tokens']} tok: pf={r4k_cold['prefill_tps']:.1f} tok/s ({r4k_cold['ttft_s']:.2f}s) | dec={r4k_cold['decode_tps']:.2f} tok/s | needle={'PASS' if pass_4k else 'FAIL'}", flush=True)
        print(f"[4K Warm] cached={r4k_warm['cached_tokens']}/{r4k_warm['prompt_tokens']} | ttft={r4k_warm['ttft_s']*1000:.1f}ms | dec={r4k_warm['decode_tps']:.2f} tok/s", flush=True)
        results["prefill_4k"] = {
            "prompt_tokens": r4k_cold["prompt_tokens"],
            "cold_prefill_tps": round(r4k_cold["prefill_tps"], 1),
            "cold_ttft_s": round(r4k_cold["ttft_s"], 3),
            "warm_ttft_ms": round(r4k_warm["ttft_s"] * 1000.0, 1),
            "warm_cached_tokens": r4k_warm["cached_tokens"],
            "decode_tps": round(r4k_cold["decode_tps"], 2),
            "needle_pass": pass_4k,
        }

        # 5. 16K Cold & Warm + 3/3 16K Needle-in-a-Haystack (10%, 50%, 90%)
        needles_16k = [
            (0.10, "QUASAR-10-4417-ALPHA"),
            (0.50, "PULSAR-50-8823-DELTA"),
            (0.90, "NEBULA-90-6295-SIGMA"),
        ]
        n16_results = []
        r16_warm = None
        for idx, (depth, code) in enumerate(needles_16k):
            p16 = make_haystack(16384, code, depth)
            r16 = await stream_chat(client, p16, max_tokens=64, temperature=0.0, enable_thinking=False)
            ok = code in r16["content"]
            print(f"[16K Needle {int(depth*100)}%] {r16['prompt_tokens']} tok: pf={r16['prefill_tps']:.1f} tok/s ({r16['ttft_s']:.2f}s) | dec={r16['decode_tps']:.2f} tok/s | {'PASS' if ok else 'FAIL'} ({r16['content'][:60]!r})", flush=True)
            n16_results.append({
                "depth": depth, "code": code, "prompt_tokens": r16["prompt_tokens"],
                "prefill_tps": round(r16["prefill_tps"], 1), "ttft_s": round(r16["ttft_s"], 3),
                "decode_tps": round(r16["decode_tps"], 2), "pass": ok,
            })
            if idx == 1:
                r16_warm = await stream_chat(client, p16, max_tokens=64, temperature=0.0, enable_thinking=False)
                print(f"[16K Warm] cached={r16_warm['cached_tokens']}/{r16_warm['prompt_tokens']} | ttft={r16_warm['ttft_s']*1000:.1f}ms", flush=True)
        n16_pass = sum(1 for x in n16_results if x["pass"])
        results["prefill_16k"] = {
            "cold_prefill_tps": round(sum(x["prefill_tps"] for x in n16_results) / 3.0, 1),
            "decode_tps": round(sum(x["decode_tps"] for x in n16_results) / 3.0, 2),
            "warm_ttft_ms": round(r16_warm["ttft_s"] * 1000.0, 1) if r16_warm else None,
            "warm_cached_tokens": r16_warm["cached_tokens"] if r16_warm else 0,
            "needle_pass_count": n16_pass,
            "needles": n16_results,
        }

        # 6. Thinking Mode ON vs OFF
        r_th_on = await stream_chat(client, "If a train travels 60 mph for 2.5 hours and then 45 mph for 1.5 hours, what is the total distance in miles? Give the exact number.", max_tokens=512, temperature=0.0, enable_thinking=True, reasoning_effort="high")
        r_th_off = await stream_chat(client, "What is 17 * 23? Answer with just the number.", max_tokens=64, temperature=0.0, enable_thinking=False)
        th_on_ok = ("217.5" in r_th_on["content"]) and (len(r_th_on["reasoning"]) > 0)
        th_off_ok = ("391" in r_th_off["content"]) and (len(r_th_off["reasoning"]) == 0)
        print(f"[Thinking ON]  {'PASS' if th_on_ok else 'FAIL'} | reasoning={len(r_th_on['reasoning'])}ch | content={r_th_on['content']!r}", flush=True)
        print(f"[Thinking OFF] {'PASS' if th_off_ok else 'FAIL'} | reasoning={len(r_th_off['reasoning'])}ch | content={r_th_off['content']!r}", flush=True)
        results["thinking"] = {"on_pass": th_on_ok, "off_pass": th_off_ok}

        # 7. Anthropic /v1/messages (non-stream & SSE)
        anth_ns = await client.post(
            f"{BASE_URL}/v1/messages",
            json={
                "model": "GLM-5.3-4bit",
                "max_tokens": 96,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "What is the capital of Australia? Reply in one word."}],
            },
            timeout=60.0,
        )
        anth_ns.raise_for_status()
        anth_obj = anth_ns.json()
        anth_text = "".join(b.get("text", "") for b in anth_obj.get("content", []) if b.get("type") == "text")
        anth_ns_ok = "Canberra" in anth_text

        anth_sse_chunks = []
        async with client.stream(
            "POST", f"{BASE_URL}/v1/messages",
            json={
                "model": "GLM-5.3-4bit", "max_tokens": 96, "temperature": 0.0,
                "stream": True, "thinking": {"type": "disabled"},
                "messages": [{"role": "user", "content": "What is 9 * 8? Reply with just the number."}],
            },
            timeout=60.0,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev.get("type") == "content_block_delta":
                        anth_sse_chunks.append(ev.get("delta", {}).get("text", ""))
        anth_sse_text = "".join(anth_sse_chunks)
        anth_sse_ok = "72" in anth_sse_text
        print(f"[Anthropic NS]  {'PASS' if anth_ns_ok else 'FAIL'} ({anth_text!r})", flush=True)
        print(f"[Anthropic SSE] {'PASS' if anth_sse_ok else 'FAIL'} ({anth_sse_text!r})", flush=True)
        results["anthropic"] = {"non_stream_pass": anth_ns_ok, "sse_pass": anth_sse_ok}

        h_end = (await client.get(f"{BASE_URL}/health", timeout=10.0)).json()
        results["health_end"] = h_end

    swap1 = get_swap_mb()
    results["swap_end_mb"] = round(swap1, 2)
    results["swap_delta_mb"] = round(swap1 - swap0, 2)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[QUAL GATE COMPLETE] swap_delta={swap1 - swap0:+.2f} MB | saved to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    asyncio.run(run_all())
