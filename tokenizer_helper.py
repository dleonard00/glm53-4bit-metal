#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for glm53-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
"""
import json
import sys
from pathlib import Path
from transformers import PreTrainedTokenizerFast


def main():
    model_dir = Path(sys.argv[1])
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        chat_template=(model_dir / "chat_template.jinja").read_text(),
    )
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
                        ids = tok.encode(str(prompt[0]) if prompt else "", add_special_tokens=False)
                else:
                    ids = tok.encode(str(prompt), add_special_tokens=False)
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
                if isinstance(content, list):
                    parts = []
                    for p in content:
                        if isinstance(p, str):
                            parts.append(p)
                        elif isinstance(p, dict) and p.get("type") == "text":
                            parts.append(p.get("text", ""))
                    content = "".join(parts)
                norm_msgs.append({"role": role, "content": content})

            rendered = tok.apply_chat_template(
                norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs
            )
            in_thinking = True
            if enable_thinking is False:
                if rendered.endswith("<think>"):
                    rendered = rendered + "</think>"
                in_thinking = False
            ids = tok.encode(rendered, add_special_tokens=False)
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
