#!/usr/bin/env python3
import os, sys, json, time
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
import lm_eval
from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion
from functools import cached_property

@register_model("nitro-chat")
class NitroChat(LocalChatCompletion):
    @cached_property
    def api_key(self):
        return os.environ.get("NITRO_KEY", "")
    def parse_generations(self, outputs, **kwargs):
        res = super().parse_generations(outputs, **kwargs)
        if os.environ.get("NITRO_STRIP_FENCES") in ("1", "mbpp"):
            import re
            out = []
            for x in res:
                if not isinstance(x, str):
                    out.append(x); continue
                m = re.search(r"```(?:python)?\n(.*?)```", x, re.S)
                out.append((("\n" + m.group(1).rstrip() + "\n```") if os.environ.get("NITRO_STRIP_FENCES") == "mbpp" else m.group(1).rstrip()) if m else x)
            return out
        return res
    def _create_payload(self, messages, generate=False, gen_kwargs=None, seed=1234, eos=None, **kwargs):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        payload = super()._create_payload(messages, generate=generate, gen_kwargs=gen_kwargs, seed=seed, eos=eos, **kwargs)
        mode = os.environ.get("NITRO_REASONING", "off")
        if mode == "high":
            payload["reasoning_effort"] = "high"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        elif mode == "max":
            payload["reasoning_effort"] = "max"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload.pop("stop", None)
        return payload

def main():
    ap = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    tasks = ap.get("tasks", [])
    out = ap.get("out", "bench-results.json")
    limit = ap.get("limit")
    max_gen = ap.get("max_gen_toks", 4096)
    os.environ["NITRO_REASONING"] = ap.get("reasoning", "off")
    model_args = {
        "base_url": "http://127.0.0.1:8000/v1/chat/completions",
        "model": "RDW-Nitro-35B-A3B-Hybrid-R11",
        "tokenizer_backend": "none",
        "num_concurrent": 1,
        "timeout": 600,
        "max_retries": 2,
    }
    t0 = time.time()
    res = simple_evaluate(
        model="nitro-chat",
        model_args=model_args,
        tasks=tasks,
        num_fewshot=ap.get("num_fewshot"),
        limit=limit,
        apply_chat_template=False,
        gen_kwargs={"max_gen_toks": max_gen, "temperature": 0, "do_sample": False},
        confirm_run_unsafe_code=True,
    )
    dt = time.time() - t0
    outd = {"meta": {"tasks": tasks, "limit": limit, "reasoning": os.environ["NITRO_REASONING"], "max_gen_toks": max_gen, "secs": round(dt,1), "lm_eval": lm_eval.__version__}, "results": res.get("results"), "configs": res.get("configs"), "truth": {k: (v[:3] if isinstance(v,list) else v) for k,v in (res.get("samples") or {}).items()}}
    with open(out, "w") as f: json.dump(outd, f, indent=1, default=str)
    print("DONE", out, "secs", round(dt,1))
    for k, v in (res.get("results") or {}).items():
        print(k, {kk: vv for kk, vv in v.items() if not kk.startswith("_") and "stderr" not in kk})
if __name__ == "__main__":
    main()
