"""An agent's side request (e.g. a chat title) while the main request runs: answered meanwhile,
main request not slowed, same answer. Usage: python3 bench/agent_side.py <port>"""
import json, sys, time, threading, urllib.request
port = int(sys.argv[1]); url = f"http://127.0.0.1:{port}/v1/chat/completions"
def ask(q, n):
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": n, "temperature": 0}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r: j = json.load(r)
    return j["choices"][0]["message"]["content"], time.time() - t
main_q = "Write a Python function that parses a CSV file and returns the average of each numeric column, with comments."
a, ta = ask(main_q, 300)
res = {}
th = threading.Thread(target=lambda: res.__setitem__("m", ask(main_q, 300))); th.start()
time.sleep(2); s, ts = ask("Generate a short title for a chat about CSV parsing.", 20); th.join()
b, tb = res["m"]
print(f"main alone {ta:.1f} s | main with a side request {tb:.1f} s (side request answered in {ts:.1f} s) | same answer: {a == b}")
