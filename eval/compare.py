#!/usr/bin/env python3
"""Benchmark + eval any OpenAI-compatible server the same way (cpurun27, llama-server, mlx_lm.server).

  python3 eval/compare.py --url http://127.0.0.1:8091/v1 --name cpurun27-cpu --out bench/compare/cpurun27-cpu.json
  python3 eval/compare.py --report bench/compare/*.json        # markdown table of all results

Tasks (thinking off, temperature 0):
  speed  time to first token and prefill tok/s at ~0.5k/2k/8k-token prompts, decode tok/s (128 tokens)
  gsm8k  grade-school math, final number (eval/data/gsm8k.jsonl)
  mmlu   multiple choice A-D, 5 questions from each of the 57 subjects (eval/data/mmlu.jsonl)
  thai   Thai O-NET exam, 5 choices a-e (eval/data/thai_onet.jsonl, typhoon-ai/thai_exam)
  tools  function calling: right tool and arguments, or no tool for plain questions (eval/data/tool_cases.json)
Standard library only.
"""
import argparse, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# Thai prompts and test cases live in a data file (the code has no Thai text)
TH = json.load(open(os.path.join(HERE, "data", "thai_prompts.json"), encoding="utf-8"))


def load(name):
    with open(os.path.join(HERE, "data", name), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Client:
    def __init__(self, url, timeout=3600):
        self.url, self.timeout = url.rstrip("/"), timeout
        try:
            with urllib.request.urlopen(self.url + "/models", timeout=30) as r:
                self.model = json.load(r)["data"][0]["id"]
        except Exception:
            self.model = "default"

    def chat(self, messages, max_tokens, tools=None, stream=True):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "stream": stream, "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": False}}
        if stream:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "Authorization": "Bearer none"})
        t0 = time.time()
        out = {"content": "", "first": None, "times": [], "usage": None, "msg": None}
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            if not stream:
                j = json.load(r)
                out["msg"] = j["choices"][0]["message"]
                out["content"] = out["msg"].get("content") or ""
                out["usage"] = j.get("usage")
                out["total"] = time.time() - t0
                return out
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                if ev.get("usage"):
                    out["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                    if piece:
                        now = time.time()
                        if out["first"] is None:
                            out["first"] = now - t0
                        out["times"].append(now)
                        out["content"] += d.get("content") or ""
        out["total"] = time.time() - t0
        return out


def strip_think(s):
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S)
    return s.replace("<think>", "").replace("</think>", "").strip()


# ------------------------------------------------------------------ tasks

SEC = ("Section {i}. The city library extended its opening hours, added a reading room for students, "
       "and started a weekly workshop on repairing old bicycles. ")


def task_speed(c, lengths):
    res = []
    for n_sec in lengths:  # ~31 tokens per section
        nonce = f"Session {time.time_ns()}. "  # different prompt every time: no prefix cache
        text = nonce + "".join(SEC.format(i=i) for i in range(n_sec)) + \
            "Now write a detailed 200-word essay about why public libraries matter."
        o = c.chat([{"role": "user", "content": text}], 128)
        n_prompt = (o["usage"] or {}).get("prompt_tokens") or int(len(text) / 4.2)
        n_gen = (o["usage"] or {}).get("completion_tokens") or len(o["times"])
        dec = (len(o["times"]) - 1) / (o["times"][-1] - o["times"][0]) if len(o["times"]) > 2 else None
        r = {"prompt_tokens": n_prompt, "ttft_s": round(o["first"] or o["total"], 2),
             "prefill_tok_s": round(n_prompt / (o["first"] or o["total"]), 1),
             "decode_tok_s": round(dec, 2) if dec else None, "generated": n_gen}
        print(f"  speed  prompt {n_prompt:6d} tok | first token {r['ttft_s']:7.2f} s | prefill {r['prefill_tok_s']:7.1f} tok/s | decode {r['decode_tok_s']} tok/s", flush=True)
        res.append(r)
    return res


def num(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def task_gsm8k(c, n):
    items, ok, t0 = load("gsm8k.jsonl")[:n], 0, time.time()
    for i, it in enumerate(items):
        p = ("Solve the math problem. Think step by step briefly, then write the final answer on the last line as "
             "'Answer: <number>'.\n\nProblem: " + it["q"])
        # 1024: some models write long solutions; a lower cap scores verbosity, not math (Bonsai 2.5
        # averages ~310 tokens here and hit a 400 cap on most of its "wrong" answers)
        o = c.chat([{"role": "user", "content": p}], 1024)
        txt = strip_think(o["content"])
        m = re.findall(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", txt) or re.findall(r"-?[\d,]*\.?\d+", txt)
        got = num(m[-1]) if m else None
        good = got is not None and abs(got - float(it["a"])) < 1e-6
        ok += good
        print(f"  gsm8k {i + 1:3d}/{len(items)} {'ok ' if good else 'BAD'} want {it['a']} got {got}", flush=True)
    return {"n": len(items), "correct": ok, "acc": round(ok / len(items), 3), "seconds": round(time.time() - t0)}


def task_choice(c, n, file, letters, lang):
    items, ok, t0 = load(file)[:n], 0, time.time()
    for i, it in enumerate(items):
        opts = "\n".join(f"{letters[k]}. {ch}" for k, ch in enumerate(it["choices"]))
        if lang == "th":
            p = TH["mcq_prompt"].format(letters=", ".join(letters[:len(it["choices"])]), q=it["q"], opts=opts)
        else:
            p = f"Answer the multiple-choice question with only the letter of the correct option.\n\nQuestion: {it['q']}\n{opts}\nAnswer:"
        # the model sometimes works the problem out before answering: allow that, then take the
        # stated answer ("Answer: B", the Thai word for "answer" + letter, "**B**") or a bare letter
        # at the start or end
        o = c.chat([{"role": "user", "content": p}], 384)
        txt = strip_think(o["content"])
        L = "[" + letters + "]"
        pats = [r"\A\W*(" + L + r")\W*\Z",                                  # just the letter
                r"(?:answer|" + TH["answer_word"] + r")[^A-Za-z]{0,12}(" + L + r")\b",  # "Answer: B" (also Thai)
                r"\*\*\(?(" + L + r")\b",                                    # **B**
                r"\A\W*(" + L + r")[.):]",                                     # "B. ..." / "(c) ..."
                r"\b(" + L + r")\W*\Z"]                                       # ends with the letter
        flags = re.I if letters.islower() else 0

        def extract(t):
            for pat in pats:
                ms = re.findall(pat, t, flags=flags)
                if ms:
                    return ms[-1]
            return None
        got = extract(txt)
        if got is None:
            # it worked the problem out but never named a letter (or ran out of tokens): ask for it,
            # as a follow-up turn (same conversation, so a server's prefix cache is reused)
            ask = (TH["mcq_followup"] if lang == "th"
                   else "So which option is correct? Reply with only the letter.")
            o2 = c.chat([{"role": "user", "content": p}, {"role": "assistant", "content": txt},
                         {"role": "user", "content": ask}], 8)
            txt = txt[:30] + " ... -> " + strip_think(o2["content"])
            got = extract(strip_think(o2["content"]))
        good = got is not None and got.lower() == it["a"].lower()
        ok += good
        print(f"  {file.split('.')[0]:9s} {i + 1:3d}/{len(items)} {'ok ' if good else 'BAD'} want {it['a']} got {got!r}  {txt[:40]!r}", flush=True)
    return {"n": len(items), "correct": ok, "acc": round(ok / len(items), 3), "seconds": round(time.time() - t0)}


TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name in English"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Search the web",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["to", "subject", "body"]}}},
    {"type": "function", "function": {"name": "convert_currency", "description": "Convert an amount between currencies at today's rate",
     "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string", "description": "ISO code, e.g. USD"},
                    "to": {"type": "string", "description": "ISO code, e.g. EUR"}}, "required": ["amount", "from", "to"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Current local time in a time zone",
     "parameters": {"type": "object", "properties": {"timezone": {"type": "string", "description": "IANA name, e.g. Europe/Paris"}}, "required": ["timezone"]}}},
]
# [request, tool or None (must answer without one), argument, substring the argument must contain]
TOOL_CASES = json.load(open(os.path.join(HERE, "data", "tool_cases.json"), encoding="utf-8"))["cases"]


def task_tools(c):
    ok, t0 = 0, time.time()
    for i, (q, fn, key, want) in enumerate(TOOL_CASES):
        o = c.chat([{"role": "user", "content": q}], 200, tools=TOOLS, stream=False)
        calls = (o["msg"] or {}).get("tool_calls") or []
        good = fn is None and not calls  # a plain question: answering without a tool is right
        if calls and fn:
            f = calls[0].get("function", {})
            try:
                args = json.loads(f.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            good = f.get("name") == fn and want.lower() in str(args.get(key, "")).lower().replace(",", "")
        ok += good
        print(f"  tools {i + 1}/{len(TOOL_CASES)} {'ok ' if good else 'BAD'} {calls[0]['function'] if calls else o['content'][:80]!r}", flush=True)
    return {"n": len(TOOL_CASES), "correct": ok, "acc": round(ok / len(TOOL_CASES), 3), "seconds": round(time.time() - t0)}


def task_humaneval(c, n):
    """HumanEval (OpenAI, 164 problems), pass@1 with greedy decoding, instruction form as in EvalPlus:
    the model gets the signature and docstring and returns the whole function. Each answer is run with
    the problem's own tests in a separate python3 -I process (15 s limit) in a temporary directory.
    The program is: the problem prompt (so helper functions and imports it defines exist), then the
    model's code (redefines the function), then the tests. An answer cut off at 1024 tokens (no closing
    code fence) usually fails as a SyntaxError and counts as wrong."""
    import shutil, subprocess, tempfile
    items, ok, t0 = load("humaneval.jsonl")[:n], 0, time.time()
    work = tempfile.mkdtemp(prefix="humaneval-")
    for i, it in enumerate(items):
        p = ("Complete the following Python function. Reply with the complete function, including the "
             "signature and any imports it needs, in a single ```python code block.\n\n```python\n" + it["prompt"] + "```")
        o = c.chat([{"role": "user", "content": p}], 1024)
        txt = strip_think(o["content"])
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, re.S)
        code = max(blocks, key=len) if blocks else txt
        prog = it["prompt"] + "\n\n" + code + "\n\n" + it["test"] + f"\n\ncheck({it['entry']})\n"
        path = os.path.join(work, f"p{i}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=work, capture_output=True, text=True, timeout=15)
            good, why = r.returncode == 0, (r.stderr.strip().splitlines() or [""])[-1][:80]
        except subprocess.TimeoutExpired:
            good, why = False, "timeout"
        ok += good
        print(f"  humaneval {i + 1:3d}/{len(items)} {'ok ' if good else 'BAD'} {it['id']} {'' if good else why}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return {"n": len(items), "correct": ok, "acc": round(ok / len(items), 3), "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------ report

def ci95(r):
    """Half-width of the 95% Wilson interval, in percentage points."""
    n, k, z = r["n"], r["correct"], 1.96
    p = k / n
    return 100 * z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5 / (1 + z * z / n)


def report(paths):
    rs = [json.load(open(p)) for p in paths]
    rs.sort(key=lambda r: r["name"])
    print("| | " + " | ".join(r["name"] for r in rs) + " |")
    print("|---" * (len(rs) + 1) + "|")
    lens = sorted({s["prompt_tokens"] // 500 * 500 for r in rs for s in r.get("speed", [])})
    def cell(r, f):
        try:
            return f(r)
        except (KeyError, IndexError, TypeError, ZeroDivisionError):
            return "-"
    for i in range(max((len(r.get("speed", [])) for r in rs), default=0)):
        print(f"| prefill, prompt #{i + 1} (tok, first token s, tok/s) | " + " | ".join(
            cell(r, lambda r: f"{r['speed'][i]['prompt_tokens']} tok: {r['speed'][i]['ttft_s']} s, {r['speed'][i]['prefill_tok_s']}") for r in rs) + " |")
    print("| decode tok/s (shortest prompt) | " + " | ".join(cell(r, lambda r: str(r["speed"][0]["decode_tok_s"])) for r in rs) + " |")
    for t in ["gsm8k", "mmlu", "thai", "tools", "humaneval"]:
        print(f"| {t} accuracy (95% CI) | " + " | ".join(cell(r, lambda r: f"{r[t]['acc'] * 100:.0f}% ±{ci95(r[t]):.0f} ({r[t]['correct']}/{r[t]['n']}, {r[t]['seconds']} s)") for r in rs) + " |")
    print("| peak RAM | " + " | ".join(cell(r, lambda r: f"{r['ram_mb']} MB") for r in rs) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--name", default="server")
    ap.add_argument("--out")
    ap.add_argument("--tasks", default="speed,gsm8k,mmlu,thai,tools")
    ap.add_argument("--n-gsm8k", type=int, default=200)
    ap.add_argument("--n-mmlu", type=int, default=285)
    ap.add_argument("--n-thai", type=int, default=162)
    ap.add_argument("--n-humaneval", type=int, default=164)
    ap.add_argument("--lengths", default="16,64,256", help="speed prompts, in sections of ~31 tokens")
    ap.add_argument("--pid", type=int, help="server process: record its peak RSS")
    ap.add_argument("--mem", choices=["rss", "footprint"], default="rss",
                    help="what --pid records: RSS, or the macOS footprint (counts GPU buffers, e.g. for MLX)")
    ap.add_argument("--report", nargs="*")
    a = ap.parse_args()
    if a.report:
        return report(a.report)
    c = Client(a.url)
    res = {"name": a.name, "url": a.url, "model": c.model, "date": time.strftime("%Y-%m-%d %H:%M")}
    if a.out and os.path.exists(a.out):
        res.update({k: v for k, v in json.load(open(a.out)).items() if k not in res})
    tasks = a.tasks.split(",")
    # peak RSS over all tasks run for this backend; a new speed run (the longest prompts) starts over,
    # so a rerun on a quieter machine is not stuck with an older, higher peak
    peak = [0 if "speed" in tasks else res.get("ram_mb", 0)]
    if a.pid:
        import subprocess, threading
        def poll():
            while True:
                try:
                    if a.mem == "footprint":  # macOS: includes GPU (Metal) buffers, which RSS leaves out
                        out = subprocess.run(["footprint", "-p", str(a.pid)], capture_output=True, text=True).stdout
                        m = re.search(r"Footprint: ([\d.]+) (KB|MB|GB)", out)
                        mb = float(m.group(1)) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[m.group(2)] if m else 0
                    else:
                        mb = int(subprocess.run(["ps", "-o", "rss=", "-p", str(a.pid)], capture_output=True, text=True).stdout.strip() or 0) // 1024
                    peak[0] = max(peak[0], int(mb))
                except ValueError:
                    pass
                time.sleep(1)
        threading.Thread(target=poll, daemon=True).start()
    print(f"# {a.name} ({c.model}) at {a.url}: {', '.join(tasks)}", flush=True)
    # one short request first, not measured: pages the weights in from disk (a cold first prefill
    # would otherwise be timed as a read of the whole file)
    c.chat([{"role": "user", "content": "Hello"}], 8)
    for t in tasks:
        if t == "speed":
            res["speed"] = task_speed(c, [int(x) for x in a.lengths.split(",")])
        elif t == "gsm8k":
            res["gsm8k"] = task_gsm8k(c, a.n_gsm8k)
        elif t == "mmlu":
            res["mmlu"] = task_choice(c, a.n_mmlu, "mmlu.jsonl", "ABCD", "en")
        elif t == "thai":
            res["thai"] = task_choice(c, a.n_thai, "thai_onet.jsonl", "abcde", "th")
        elif t == "tools":
            res["tools"] = task_tools(c)
        elif t == "humaneval":
            res["humaneval"] = task_humaneval(c, a.n_humaneval)
        if t != "speed" and t in res:
            print(f"== {t}: {res[t]['acc'] * 100:.0f}% ({res[t]['correct']}/{res[t]['n']}) in {res[t]['seconds']} s", flush=True)
        if a.pid:
            res["ram_mb"] = peak[0]
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
