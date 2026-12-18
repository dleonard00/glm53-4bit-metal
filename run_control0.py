#!/usr/bin/env python3
"""
Honest Control 0 + Golden Parity Reference for GLM-5.3-4bit on Apple Silicon M5 Ultra
using latest mlx (0.32.5) + mlx-lm (0.32.2) with exact indexer_types ('full'|'shared') support.
"""
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models import deepseek_v32 as dsv32
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.utils import load_config, load_tokenizer

MODEL_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("MODEL_DIR", os.path.expanduser("~/models/zhipu/GLM-5.3-4bit")))
OUT_C0 = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/glm53_4bit_ultra_control0.json")
OUT_GOLD = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/glm53_4bit_golden_ref.json")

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
    for part in out.split():
        pass
    import re
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    v = float(m.group(1))
    return v * 1024.0 if m.group(2) == "G" else v


def get_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)


def patch_glm_shared_indexer(model, config_dict):
    """Patch DeepseekV32Model to honor GLM-5.3's indexer_types ('full' vs 'shared')."""
    indexer_types = config_dict.get("indexer_types")
    if not indexer_types:
        return
    # Remove unused indexer modules on 'shared' layers so load_weights(strict=True) succeeds
    # and forward passes reuse the previous 'full' layer's topk_indices.
    for i, itype in enumerate(indexer_types):
        if itype == "shared":
            model.model.layers[i].self_attn.indexer = None

    # Patch DeepseekV32Attention.__call__ and DeepseekV32DecoderLayer.__call__ and Model.__call__
    orig_attn_call = dsv32.DeepseekV32Attention.__call__

    def attn_call_shared(self, x, mask=None, cache=None, shared_topk=None):
        B, L, D = x.shape
        qr = self.q_a_layernorm(self.q_a_proj(x))
        q = self.q_b_proj(qr)
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        compressed_kv = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = self.kv_a_layernorm(compressed_kv)

        offset = cache[0].offset if cache is not None else 0
        q_pe = self.rope(q_pe, offset)
        k_pe = self.rope(k_pe, offset)
        kv_latent = mx.expand_dims(kv_latent, axis=1)

        if cache is not None:
            kv_latent, k_pe = cache[0].update_and_fetch(kv_latent, k_pe)
        else:
            cache = [None] * 2

        if self.indexer is not None:
            topk_indices = self.indexer(x, qr, mask, cache=cache[1])
            if cache is not None and cache[0] is not None and cache[1] is not None:
                cache[0].keys = mx.depends(cache[0].keys, (cache[1].keys, cache[1].values))
        else:
            topk_indices = shared_topk

        out_topk = topk_indices
        if topk_indices is not None:
            topk_indices = mx.stop_gradient(topk_indices)
            if L == 1:
                idx = topk_indices[:, :, 0, :, None]
                kv_latent = mx.take_along_axis(
                    kv_latent,
                    mx.broadcast_to(idx, idx.shape[:-1] + (kv_latent.shape[-1],)),
                    axis=2,
                )
                k_pe = mx.take_along_axis(
                    k_pe,
                    mx.broadcast_to(idx, idx.shape[:-1] + (k_pe.shape[-1],)),
                    axis=2,
                )
                if mask is not None:
                    mask = mx.take_along_axis(mask, topk_indices, axis=-1)
            else:
                shape = list(topk_indices.shape)
                shape[-1] = kv_latent.shape[2]
                sparse_mask = mx.zeros(shape, dtype=mx.bool_)
                sparse_mask = mx.put_along_axis(
                    sparse_mask, topk_indices, mx.array(True), axis=-1
                )
                if mask is not None:
                    sparse_mask = sparse_mask & mask
                mask = sparse_mask

        pe_scores = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )

        if L == 1:
            q_nope = self.embed_q(q_nope)
            k = v = kv_latent
        else:
            k = self.embed_q(kv_latent, transpose=False)
            v = self.unembed_out(kv_latent)

        output = scaled_dot_product_attention(
            q_nope, k, v, cache=cache, scale=self.scale, mask=pe_scores
        )
        if L == 1:
            output = self.unembed_out(output)

        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output), out_topk

    def forward_glm53(inputs, cache=None):
        h = model.model.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(model.model.layers)
        mask = create_attention_mask(h, cache[0][0] if cache[0] is not None else None, return_array=True)
        last_topk = None
        for layer, c in zip(model.model.layers, cache):
            r, last_topk = attn_call_shared(layer.self_attn, layer.input_layernorm(h), mask, c, shared_topk=last_topk)
            h = h + r
            r = layer.mlp(layer.post_attention_layernorm(h))
            h = h + r
        return model.lm_head(model.model.norm(h))

    model._forward_shared = forward_glm53


def load_glm53(model_dir: Path):
    from mlx_lm.models import glm_moe_dsa
    config = load_config(model_dir)
    args = glm_moe_dsa.ModelArgs.from_dict(config)
    model = glm_moe_dsa.Model(args)
    patch_glm_shared_indexer(model, config)

    qcfg = config.get("quantization", {})
    if qcfg:
        def class_pred(p, m):
            if p.endswith("mlp.gate") or "k_norm" in p or "layernorm" in p or p.endswith(".norm"):
                return False
            return hasattr(m, "to_quantized")
        nn.quantize(model, group_size=qcfg["group_size"], bits=qcfg["bits"], mode=qcfg.get("mode", "affine"), class_predicate=class_pred)

    # Load all safetensors shards
    idx_file = model_dir / "model.safetensors.index.json"
    with open(idx_file) as f:
        wmap = json.load(f)["weight_map"]
    shards = sorted(set(wmap.values()))
    weights = {}
    for sh in shards:
        w = mx.load(str(model_dir / sh))
        for k, v in w.items():
            if not k.startswith("mtp."):
                weights[k] = v
    weights = model.sanitize(weights)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()
    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, config


def format_prompt(tokenizer, user_msg: str, enable_thinking: bool = False) -> list[int]:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def generate_greedy(model, prompt_ids: list[int], max_tokens: int = 128, eos_ids=(154820, 154827, 154829), chunk_size: int = 512):
    cache = model.make_cache()
    t0 = time.perf_counter()
    # Chunked prefill
    n = len(prompt_ids)
    pos = 0
    logits = None
    while pos < n:
        end = min(pos + chunk_size, n)
        x = mx.array([prompt_ids[pos:end]], dtype=mx.int32)
        logits = model._forward_shared(x, cache=cache)
        mx.eval(logits)
        pos = end
    t_pf = time.perf_counter()
    pf_s = t_pf - t0

    last_logits = logits[0, -1, :].astype(mx.float32)
    mx.eval(last_logits)
    top5_idx = mx.argsort(-last_logits)[:5].tolist()
    top5_val = [float(last_logits[i].item()) for i in top5_idx]

    toks = [top5_idx[0]]
    t_dec0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        if toks[-1] in eos_ids:
            break
        x = mx.array([[toks[-1]]], dtype=mx.int32)
        out = model._forward_shared(x, cache=cache)
        nxt = int(mx.argmax(out[0, -1, :]).item())
        toks.append(nxt)
    t_dec1 = time.perf_counter()
    dec_s = t_dec1 - t_dec0
    dec_toks = max(len(toks) - 1, 0)
    del cache
    gc.collect()
    mx.clear_cache()
    return {
        "prompt_tokens": n,
        "prefill_s": pf_s,
        "prefill_tps": n / pf_s if pf_s > 0 else 0.0,
        "gen_tokens": len(toks),
        "decode_s": dec_s,
        "decode_tps": dec_toks / dec_s if dec_s > 0 else 0.0,
        "tokens": toks,
        "top5_idx": top5_idx,
        "top5_val": top5_val,
    }


def main():
    # Match mlx_lm.generate's standard wired_limit() behavior (uses stock max_recommended_working_set_size, no sudo)
    max_rec = int(mx.device_info().get("max_recommended_working_set_size", 0))
    if max_rec > 0:
        mx.set_wired_limit(max_rec)
    swap0 = get_swap_mb()
    print(f"[Control 0] Loading {MODEL_DIR} (mlx {mx.__version__}, wired_limit={max_rec/(1024**3):.1f} GiB, swap0={swap0:.1f} MB)...", flush=True)
    t_load0 = time.perf_counter()
    model, tokenizer, config = load_glm53(MODEL_DIR)
    load_s = time.perf_counter() - t_load0
    swap1 = get_swap_mb()
    rss_gb = get_rss_gb()
    print(f"[Control 0] Loaded in {load_s:.2f}s | RSS={rss_gb:.1f} GiB | swap_delta={swap1 - swap0:+.1f} MB", flush=True)

    # 1. Exact golden probe ("What is 17 * 23?")
    gold_prompt_ids = format_prompt(tokenizer, "What is 17 * 23? Answer with just the number.", enable_thinking=False)
    print(f"[Golden] Running probe ({len(gold_prompt_ids)} tokens)...", flush=True)
    gold_probe = generate_greedy(model, gold_prompt_ids, max_tokens=32)
    print(f"[Golden] top5={list(zip(gold_probe['top5_idx'], [round(v, 4) for v in gold_probe['top5_val']]))}", flush=True)
    print(f"[Golden] text={tokenizer.decode(gold_probe['tokens'])!r} | dec={gold_probe['decode_tps']:.2f} tok/s", flush=True)

    # Also raw token probe (no chat template) for deterministic C++ engine parity check!
    raw_ids = tokenizer.encode("What is 17 * 23? Answer:", add_special_tokens=False)
    raw_probe = generate_greedy(model, raw_ids, max_tokens=16)
    print(f"[Golden Raw] ids={raw_ids} -> top5={list(zip(raw_probe['top5_idx'], [round(v, 4) for v in raw_probe['top5_val']]))}", flush=True)
    print(f"[Golden Raw] gen={raw_probe['tokens']} ({tokenizer.decode(raw_probe['tokens'])!r})", flush=True)

    # 2. 6 diverse prompts (c1 T=0.0, 128 tok each)
    c1_results = []
    for name, prompt in PROMPTS:
        pids = format_prompt(tokenizer, prompt, enable_thinking=False)
        res = generate_greedy(model, pids, max_tokens=128)
        res["name"] = name
        res["prompt"] = prompt
        res["prompt_ids"] = pids
        res["text"] = tokenizer.decode(res["tokens"])
        c1_results.append(res)
        print(f"  [c1 T=0.0] {name}: pf={res['prefill_tps']:.1f} tok/s | dec={res['decode_tps']:.2f} tok/s ({res['gen_tokens']} tok)", flush=True)

    dec_speeds = sorted(r["decode_tps"] for r in c1_results)
    med_c1 = dec_speeds[len(dec_speeds) // 2]

    # 3. 4K Cold Prefill + Needle-in-a-Haystack
    filler = "The quick brown fox jumps over the lazy dog while distributed consensus algorithms ensure fault tolerance across nodes. "
    needle = "The secret verification code for project Orion is ALPHA-7391-ZETA."
    parts = [filler] * 110 + [needle] + [filler] * 110
    p4k = "Read the following document carefully and extract the exact secret verification code for project Orion.\n\n" + "".join(parts) + "\n\nWhat is the exact secret verification code for project Orion?"
    p4k_ids = format_prompt(tokenizer, p4k, enable_thinking=False)
    print(f"[4K Cold] Running {len(p4k_ids)} prompt tokens...", flush=True)
    r4k = generate_greedy(model, p4k_ids, max_tokens=32, chunk_size=512)
    r4k_text = tokenizer.decode(r4k["tokens"])
    r4k_pass = "ALPHA-7391-ZETA" in r4k_text
    print(f"  [4K Cold] {len(p4k_ids)} tok: pf={r4k['prefill_tps']:.1f} tok/s ({r4k['prefill_s']:.2f}s) | dec={r4k['decode_tps']:.2f} tok/s | needle={'PASS' if r4k_pass else 'FAIL'} ({r4k_text[:80]!r})", flush=True)

    swap2 = get_swap_mb()
    rss_peak = get_rss_gb()

    gold_out = {
        "model": str(MODEL_DIR),
        "mlx_version": mx.__version__,
        "chat_probe": {
            "prompt_ids": gold_prompt_ids,
            "top5_idx": gold_probe["top5_idx"],
            "top5_val": gold_probe["top5_val"],
            "tokens": gold_probe["tokens"],
            "text": tokenizer.decode(gold_probe["tokens"]),
        },
        "raw_probe": {
            "prompt_ids": raw_ids,
            "top5_idx": raw_probe["top5_idx"],
            "top5_val": raw_probe["top5_val"],
            "tokens": raw_probe["tokens"],
            "text": tokenizer.decode(raw_probe["tokens"]),
        },
        "prompts_6": [
            {
                "name": r["name"],
                "prompt_ids": r["prompt_ids"],
                "top5_idx": r["top5_idx"],
                "top5_val": r["top5_val"],
                "tokens": r["tokens"],
                "text": r["text"],
            }
            for r in c1_results
        ],
    }
    OUT_GOLD.write_text(json.dumps(gold_out, indent=2))

    c0_out = {
        "engine": f"mlx-lm {mx.__version__} (patched glm_moe_dsa shared indexer)",
        "model": str(MODEL_DIR),
        "host": "Apple M5 Ultra (512 GiB, stock iogpu.wired_limit_mb=0)",
        "cold_load_s": round(load_s, 2),
        "rss_peak_gb": round(rss_peak, 2),
        "swap_before_mb": round(swap0, 1),
        "swap_after_mb": round(swap2, 1),
        "swap_delta_mb": round(swap2 - swap0, 1),
        "c1_t0_median_tps": round(med_c1, 2),
        "c1_t0_per_prompt": [
            {"name": r["name"], "prompt_tokens": r["prompt_tokens"], "gen_tokens": r["gen_tokens"], "decode_tps": round(r["decode_tps"], 2), "prefill_tps": round(r["prefill_tps"], 1)}
            for r in c1_results
        ],
        "prefill_4k": {
            "prompt_tokens": r4k["prompt_tokens"],
            "prefill_s": round(r4k["prefill_s"], 2),
            "prefill_tps": round(r4k["prefill_tps"], 1),
            "decode_tps": round(r4k["decode_tps"], 2),
            "needle_pass": r4k_pass,
        },
    }
    OUT_C0.write_text(json.dumps(c0_out, indent=2))
    print(f"[Control 0] DONE! Median c1 T=0.0 = {med_c1:.2f} tok/s | 4K pf = {r4k['prefill_tps']:.1f} tok/s | swap_delta = {swap2 - swap0:+.1f} MB", flush=True)


if __name__ == "__main__":
    main()
