#!/usr/bin/env python3
"""Same temperature-0 requests against a server; prints time and saves the replies (to compare a
speculative and a plain server). Usage: spec_server_test.py <port> <out.json>"""
import json, sys, time, urllib.request

PORT, OUT = int(sys.argv[1]), sys.argv[2]
CODE = open(__file__.replace("spec_server_test.py", "data/spec_code.py")).read()
TH = json.load(open(__file__.replace("spec_server_test.py", "data/thai_prompts.json"), encoding="utf-8"))
CASES = [
    ("code rewrite", [{"role": "user", "content": "Add type hints and a one-line docstring to every function below. Return the whole file.\n\n```python\n" + CODE + "```"}], False),
    ("story", [{"role": "user", "content": "Write a short story about a robot who learns to paint, in about 150 words."}], False),
    ("thai", [{"role": "user", "content": TH["spec_server"]}], False),  # why the sky is blue, for children
    ("thinking (budget 128)", [{"role": "user", "content": "Is 391 a prime number? Answer yes or no with the reason."}], True),
]
res = {}
for name, msgs, think in CASES:
    body = {"messages": msgs, "max_tokens": 300, "temperature": 0, "enable_thinking": think, "thinking_budget": 128}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.time() - t
    m = r["choices"][0]["message"]
    text = (m.get("reasoning_content") or "") + "\n||\n" + (m.get("content") or "")
    res[name] = {"seconds": round(dt, 2), "tokens": r["usage"]["completion_tokens"], "text": text}
    print(f"  {name:24s} {r['usage']['completion_tokens']:4d} tokens in {dt:6.1f} s ({r['usage']['completion_tokens'] / dt:5.1f} tok/s incl. prompt)", flush=True)
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
