#!/usr/bin/env python3
"""Functional checks for cpurun27's OpenAI-compatible server (27B): multi-turn cache reuse,
thinking mode, tool calls, streaming and a long-context recall. Usage: test_server.py [port]"""
import json, os, sys, time, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8090
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
results = []


def post(body, stream=False):
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        if not stream:
            return json.load(r), time.time() - t
        chunks = []
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
        return chunks, time.time() - t


def check(name, ok, info=""):
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {info}")


def show(msg):
    print("   ", json.dumps(msg, ensure_ascii=False)[:600])


# 1. multi-turn: the second request should reuse the first one's tokens
msgs = [{"role": "user", "content": "My name is Somchai and I like Rust. Say hi in one short sentence."}]
r1, t1 = post({"messages": msgs, "max_tokens": 40, "temperature": 0})
show(r1["choices"][0]["message"])
msgs += [r1["choices"][0]["message"], {"role": "user", "content": "What is my name and which language do I like? One sentence."}]
r2, t2 = post({"messages": msgs, "max_tokens": 40, "temperature": 0})
show(r2["choices"][0]["message"])
u = r2["usage"]
cached = u["prompt_tokens_details"]["cached_tokens"]
check("multi-turn cache reuse", cached >= r1["usage"]["prompt_tokens"],
      f"turn2 prompt {u['prompt_tokens']} tok, {cached} cached ({t1:.1f}s / {t2:.1f}s)")
check("multi-turn answer remembers", "somchai" in r2["choices"][0]["message"]["content"].lower())

# 2. thinking mode: reasoning_content separate from content
r, t = post({"messages": [{"role": "user", "content": "Is 391 a prime number? Answer yes or no with the reason."}],
             "max_tokens": 700, "temperature": 0, "enable_thinking": True})
m = r["choices"][0]["message"]
show(m)
check("thinking: reasoning_content present", bool(m.get("reasoning_content")),
      f"{len(m.get('reasoning_content') or '')} chars reasoning, finish={r['choices'][0]['finish_reason']}, {t:.1f}s")
check("thinking: answer correct (391 = 17x23)", "no" in m["content"].lower() or "17" in m["content"])

# 3. tool call
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name in English"},
                         "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
# "what's the weather in Chiang Mai now?" in Thai
TH = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "data", "thai_prompts.json"), encoding="utf-8"))
msgs = [{"role": "user", "content": TH["weather"]}]
r, t = post({"messages": msgs, "tools": tools, "max_tokens": 150, "temperature": 0})
m = r["choices"][0]["message"]
show(m)
calls = m.get("tool_calls") or []
args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
check("tool call emitted", r["choices"][0]["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather",
      f"args={args} ({t:.1f}s)")
check("tool call args", "chiang" in str(args.get("city", "")).lower())
if calls:
    msgs += [m, {"role": "tool", "tool_call_id": calls[0]["id"], "content": json.dumps({"temp_c": 24, "sky": "cloudy"})}]
    r, t = post({"messages": msgs, "tools": tools, "max_tokens": 80, "temperature": 0})
    m = r["choices"][0]["message"]
    show(m)
    check("tool result used in answer", "24" in m["content"], f"cached {r['usage']['prompt_tokens_details']['cached_tokens']} ({t:.1f}s)")

# 4. streaming with thinking: reasoning deltas then content deltas
ch, t = post({"messages": [{"role": "user", "content": "2+2=? Reply with just the number."}],
              "max_tokens": 300, "temperature": 0, "enable_thinking": True, "stream": True}, stream=True)
rs = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in ch if c.get("choices"))
cs = "".join(c["choices"][0]["delta"].get("content", "") or "" for c in ch if c.get("choices"))
print("    reasoning:", rs[:200].replace("\n", " "), "| content:", cs[:100])
check("stream: reasoning and content split", bool(rs) and cs.strip() == "4" and not cs.startswith("\n") and "</think>" not in cs + rs)

# 5. long context: a fact buried in ~3000 tokens of filler
filler = ("The warehouse inventory report lists pallets, crates and boxes moved between shelves during the night shift. " * 8 + "\n")
doc = filler * 14 + "Note: the vault access code is 4719.\n" + filler * 14
r, t = post({"messages": [{"role": "user", "content": doc + "\nWhat is the vault access code? Reply with only the number."}],
             "max_tokens": 10, "temperature": 0})
m = r["choices"][0]["message"]
check("long context recall", "4719" in m["content"],
      f"prompt {r['usage']['prompt_tokens']} tok in {t:.0f}s, answer={m['content']!r}")

print(f"\n{sum(ok for _, ok in results)}/{len(results)} passed")
