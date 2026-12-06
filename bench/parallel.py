"""Concurrent requests against a running cpurun27 server: the same greedy answers as one at a time,
and the total speed. Usage: python3 bench/parallel.py <port> <max_tokens> <requests>"""
import json, sys, time, threading, urllib.request
port, n_tok = int(sys.argv[1]), int(sys.argv[2])
url = f"http://127.0.0.1:{port}/v1/chat/completions"
Q = ["Explain what a CPU cache is.", "Write a haiku about the sea.", "List five uses of Python.",
     "What is the capital of Japan and why is it famous?", "อธิบายการทำงานของรถไฟฟ้าสั้นๆ",
     "Give three tips for writing clean code.", "What is photosynthesis?", "Describe a cat in two sentences."]
def ask(q, stream=False):
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": n_tok, "temperature": 0, "stream": stream}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        if not stream:
            j = json.load(r); return j["choices"][0]["message"]["content"], j["usage"]["completion_tokens"]
        text, toks = "", 0
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            j = json.loads(line[6:])
            if "usage" in j: toks = j["usage"]["completion_tokens"]
            d = j["choices"][0].get("delta", {}) if j.get("choices") else {}
            text += d.get("content") or ""
        return text, toks
k = int(sys.argv[3]) if len(sys.argv) > 3 else 4
qs = Q[:k]
t = time.time(); seq = [ask(q) for q in qs]; ts = time.time() - t
res = [None] * k
def w(i): res[i] = ask(qs[i], stream=(i % 2 == 1))
th = [threading.Thread(target=w, args=(i,)) for i in range(k)]
t = time.time(); [x.start() for x in th]; [x.join() for x in th]; tp = time.time() - t
tot = sum(n for _, n in seq)
same = [seq[i][0] == res[i][0] for i in range(k)]
print(f"{k} requests, {tot} tokens: one at a time {ts:.1f} s ({tot/ts:.1f} tok/s), together {tp:.1f} s ({sum(n for _,n in res)/tp:.1f} tok/s), speedup {ts/tp:.2f}x")
print("same answers:", same)
for i in range(k):
    if not same[i]:
        a, b = seq[i][0], res[i][0]
        d = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b)))
        print("--", i, f"tokens {seq[i][1]} vs {res[i][1]}, lengths {len(a)} vs {len(b)}, first difference at char {d}")
        print("   one:     ", repr(a[max(0,d-80):d+120]))
        print("   together:", repr(b[max(0,d-80):d+120]))
