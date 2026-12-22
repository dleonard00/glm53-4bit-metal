#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for glm53-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Move 37 R7: Exact LRU + Two-Level Bit-Exact BPE Prefix LRU (<|user|>/<|assistant|> & safe \n\n).
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import PreTrainedTokenizerFast


class BitExactBpeCache:
    def __init__(self, tok, max_exact: int = 64, max_prefix: int = 64):
        self.tok = tok
        self.max_exact = max_exact
        self.max_prefix = max_prefix
        self.exact: OrderedDict[str, list[int]] = OrderedDict()
        self.prefix: OrderedDict[str, list[int]] = OrderedDict()

    def _put(self, cache: OrderedDict, key: str, val: list[int], cap: int):
        cache[key] = val
        cache.move_to_end(key)
        while len(cache) > cap:
            cache.popitem(last=False)

    @staticmethod
    def _find_split(text: str) -> int:
        n = len(text)
        if n < 512:
            return -1
        # Level 1: Multi-turn special-token boundary (never merges across special tokens!)
        for marker in ("<|user|>", "<|assistant|>"):
            idx = text.rfind(marker)
            if idx >= 256:
                return idx
        # Level 2: Safe \n\n paragraph boundary (guard against \n\n\n merge!)
        pos = n - 1
        while pos > 256:
            idx = text.rfind("\n\n", 0, pos)
            if idx < 256:
                break
            after = idx + 2
            prev_ok = (idx == 0) or (text[idx - 1] != "\n")
            next_ok = (after < n) and (text[after] != "\n")
            if prev_ok and next_ok:
                return after
            pos = idx
        return -1

    def encode(self, text: str) -> list[int]:
        hit = self.exact.get(text)
        if hit is not None:
            self.exact.move_to_end(text)
            return hit

        split = self._find_split(text)
        if split > 0:
            pref = text[:split]
            p_ids = self.prefix.get(pref)
            if p_ids is not None:
                self.prefix.move_to_end(pref)
                tail_ids = self.tok.encode(text[split:], add_special_tokens=False)
                ids = p_ids + tail_ids
                self._put(self.exact, text, ids, self.max_exact)
                return ids
            p_ids = self.tok.encode(pref, add_special_tokens=False)
            tail_ids = self.tok.encode(text[split:], add_special_tokens=False)
            self._put(self.prefix, pref, p_ids, self.max_prefix)
            ids = p_ids + tail_ids
            self._put(self.exact, text, ids, self.max_exact)
            return ids

        ids = self.tok.encode(text, add_special_tokens=False)
        if len(text) >= 128:
            self._put(self.exact, text, ids, self.max_exact)
        return ids


def main():
    model_dir = Path(sys.argv[1])
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        chat_template=(model_dir / "chat_template.jinja").read_text(),
    )
    bpe_cache = BitExactBpeCache(tok)
    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    if prompt and isinstance(prompt[0], int):
                        ids = [int(x) for x in prompt]
                    else:
                        ids = bpe_cache.encode(str(prompt[0]) if prompt else "")
                else:
                    ids = bpe_cache.encode(str(prompt))
                if not ids:
                    ids = [tok.eos_token_id or 154820]
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "ids": ids,
                    "in_thinking": False,
                    "stream": bool(body.get("stream", False)),
                    "max_tokens": int(body.get("max_tokens") or 16),
                    "temperature": float(body.get("temperature", 0.0) or 0.0),
                    "top_p": float(body.get("top_p", 1.0) or 1.0),
                    "top_k": int(body.get("top_k", 0) or 0),
                    "seed": body.get("seed"),
                    "stop": stop,
                }
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue
            messages = list(body.get("messages", []))
            if endpoint == "anthropic":
                sys_prompt = body.get("system")
                if sys_prompt:
                    if isinstance(sys_prompt, list):
                        sys_text = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                    else:
                        sys_text = str(sys_prompt)
                    messages = [{"role": "system", "content": sys_text}] + messages
            ct_kwargs = body.get("chat_template_kwargs") or {}
            enable_thinking = ct_kwargs.get("enable_thinking", body.get("enable_thinking", True))
            reasoning_effort = ct_kwargs.get("reasoning_effort", body.get("reasoning_effort", "max"))
            if isinstance(body.get("thinking"), dict):
                t_type = body["thinking"].get("type", "enabled")
                if t_type == "disabled":
                    enable_thinking = False
                elif t_type == "enabled":
                    enable_thinking = True

            tpl_kwargs = {}
            if reasoning_effort in ("low", "high", "max"):
                tpl_kwargs["reasoning_effort"] = reasoning_effort
            tools = body.get("tools")
            if tools:
                tpl_kwargs["tools"] = tools

            norm_msgs = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if content is None:
                    content = ""
                elif isinstance(content, list):
                    parts = []
                    for p in content:
                        if isinstance(p, str):
                            parts.append(p)
                        elif isinstance(p, dict) and p.get("type") == "text":
                            parts.append(p.get("text", ""))
                    content = "".join(parts)
                nm = {"role": role, "content": content}
                if m.get("tool_calls"):
                    norm_tcs = []
                    for tc in m["tool_calls"]:
                        if not isinstance(tc, dict):
                            continue
                        tc_copy = dict(tc)
                        fn = tc_copy.get("function")
                        if isinstance(fn, dict):
                            fn_copy = dict(fn)
                            args = fn_copy.get("arguments")
                            if isinstance(args, str):
                                try:
                                    fn_copy["arguments"] = json.loads(args)
                                except Exception:
                                    fn_copy["arguments"] = {}
                            elif args is None:
                                fn_copy["arguments"] = {}
                            tc_copy["function"] = fn_copy
                        norm_tcs.append(tc_copy)
                    nm["tool_calls"] = norm_tcs
                if m.get("tool_call_id") is not None:
                    nm["tool_call_id"] = m["tool_call_id"]
                if m.get("name") is not None:
                    nm["name"] = m["name"]
                if isinstance(m.get("reasoning_content"), str):
                    nm["reasoning_content"] = m["reasoning_content"]
                norm_msgs.append(nm)

            rendered = tok.apply_chat_template(
                norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs
            )
            in_thinking = True
            if enable_thinking is False:
                if rendered.endswith("<think>"):
                    rendered = rendered + "</think>"
                in_thinking = False
            ids = bpe_cache.encode(rendered)
            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                "temperature": float(body.get("temperature", 0.0) or 0.0),
                "top_p": float(body.get("top_p", 1.0) or 1.0),
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "stop": stop,
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
