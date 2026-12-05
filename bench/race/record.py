#!/usr/bin/env python3
"""Record one streamed answer with the time of every piece of text, for the side-by-side replay.

  python3 bench/race/record.py --url http://127.0.0.1:8080/v1 --name cpurun27 --out bench/race/cpurun27.json

Run each engine alone on an idle machine. Same prompt, temperature 0, thinking off. Standard library only.
"""
import argparse, json, time, urllib.request

PROMPT = ("A customer wrote: \"I ordered a blue jacket in size M on March 3, but I received a red one in "
          "size L, and the zipper is broken.\" Write a short, polite reply that apologizes, lists what went "
          "wrong as bullet points, and says what we will do next.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=200)
    a = ap.parse_args()
    body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": a.max_tokens, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}

    def post(b):
        req = urllib.request.Request(a.url.rstrip("/") + "/chat/completions", json.dumps(b).encode(),
                                     {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=3600)

    with post({**body, "stream": False, "max_tokens": 4,  # warm-up: page the weights in, not timed
               "messages": [{"role": "user", "content": "Hello"}]}) as r:
        r.read()
    events, usage = [], None
    t0 = time.time()
    with post(body) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            j = json.loads(line[5:])
            usage = j.get("usage") or usage
            for ch in j.get("choices", []):
                d = (ch.get("delta") or {}).get("content")
                if d:
                    events.append([round(time.time() - t0, 3), d])
    total = round(time.time() - t0, 3)
    n = (usage or {}).get("completion_tokens") or len(events)
    first = events[0][0] if events else total
    out = {"name": a.name, "label": a.label, "prompt": PROMPT, "tokens": n, "first_s": first,
           "total_s": total, "decode_tok_s": round((n - 1) / max(total - first, 1e-9), 2), "events": events}
    json.dump(out, open(a.out, "w"), indent=0, ensure_ascii=False)
    print(f"{a.name}: {n} tokens, first after {first:.2f} s, done in {total:.1f} s, "
          f"{out['decode_tok_s']} tok/s")


if __name__ == "__main__":
    main()
