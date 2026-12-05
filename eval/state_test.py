#!/usr/bin/env python3
"""Prompt-state store check (agent-style requests). Usage: state_test.py <port> <phase>
phase 1: a cold long prompt, a new conversation with the same system prompt, and a follow-up of
         the first conversation after the second one (in-memory state is gone by then)
phase 2: (after a server restart) the second conversation again: must come from disk"""
import json, sys, time, urllib.request

PORT, PHASE = int(sys.argv[1]), sys.argv[2]
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
TOOLS = [{"type": "function", "function": {"name": f"tool_{i}", "description": f"Tool number {i}: " + "does a careful, well documented operation on the project files and reports the result. " * 6,
          "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "file path"}, "mode": {"type": "string", "enum": ["read", "write", "append"]}}, "required": ["path"]}}}
         for i in range(14)]
SYSTEM = ("You are a careful coding agent working in a user's repository. Follow the rules below. " +
          " ".join(f"Rule {i}: keep changes small, explain them, run the tests, and never delete files without asking." for i in range(40)))
results = []


def ask(msgs, label):
    body = {"messages": msgs, "tools": TOOLS, "max_tokens": 40, "temperature": 0}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    dt = time.time() - t
    u = r["usage"]
    cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    print(f"{label:58s} prompt {u['prompt_tokens']:5d} tok | from cache {cached:5d} | {dt:6.1f} s", flush=True)
    return r["choices"][0]["message"], u["prompt_tokens"], cached, dt


sys_msg = {"role": "system", "content": SYSTEM}
if PHASE == "1":
    m1, n1, c1, t1 = ask([sys_msg, {"role": "user", "content": "List the files you would look at first to find the login bug."}],
                         "1. cold: system + tools + question A")
    m2, n2, c2, t2 = ask([sys_msg, {"role": "user", "content": "What does tool_3 do? One sentence."}],
                         "2. new conversation, same system + tools, question B")
    m3, n3, c3, t3 = ask([sys_msg, {"role": "user", "content": "List the files you would look at first to find the login bug."},
                          m1, {"role": "user", "content": "Thanks. Now which test would you run first?"}],
                         "3. follow-up of conversation A (after B ran)")
    print(f"\n[{'PASS' if c2 >= n1 * 0.8 else 'FAIL'}] new conversation reused the system prompt: {c2} of {n2} tokens, {t1 / max(t2, 1e-9):.1f}x faster than cold")
    print(f"[{'PASS' if c3 >= n1 * 0.9 else 'FAIL'}] follow-up reused conversation A: {c3} of {n3} tokens, {t1 / max(t3, 1e-9):.1f}x faster than cold")
else:
    m2, n2, c2, t2 = ask([sys_msg, {"role": "user", "content": "What does tool_3 do? One sentence."}],
                         "4. after restart: question B again")
    print(f"\n[{'PASS' if c2 >= n2 * 0.8 else 'FAIL'}] after a restart the state came from disk: {c2} of {n2} tokens")
