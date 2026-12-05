#!/usr/bin/env python3
"""Rebuild the pinned eval question files in eval/data/ from the Hugging Face datasets server.

  python3 scripts/build_eval_data.py            # gsm8k 200, mmlu 5 x 57 subjects, thai O-NET (all 162)
  python3 scripts/build_eval_data.py humaneval  # only HumanEval (all 164)

Deterministic: the first N rows of each test split, so every run (and every backend) gets the same
questions. Standard library only.
"""
import json, os, time, urllib.parse, urllib.request

API = "https://datasets-server.huggingface.co"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval", "data")


def get(path, **q):
    url = f"{API}/{path}?" + urllib.parse.urlencode(q)
    for attempt in range(8):
        time.sleep(1.0)  # the public server rate-limits bursts
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:  # 429 or a timeout: back off and retry
            if attempt == 7:
                raise
            time.sleep(10 * (attempt + 1))


def rows(dataset, config, split, n):
    out = []
    while len(out) < n:
        j = get("rows", dataset=dataset, config=config, split=split, offset=len(out), length=min(100, n - len(out)))
        out += [r["row"] for r in j["rows"]]
        if len(out) >= j["num_rows_total"]:
            break
    return out[:n]


def write(name, items):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{name}: {len(items)} items")


def gsm8k(n=200):  # noqa: the test split, first n
    write("gsm8k.jsonl", [{"q": r["question"], "a": r["answer"].split("####")[-1].strip().replace(",", "")}
                          for r in rows("openai/gsm8k", "main", "test", n)])


def mmlu(per_subject=5):
    subjects = sorted({s["config"] for s in get("splits", dataset="cais/mmlu")["splits"]}
                      - {"all", "auxiliary_train"})
    items = []
    for s in subjects:  # the per-subject configs are not all served: filter the "all" config instead
        j = get("filter", dataset="cais/mmlu", config="all", split="test", where=f"\"subject\"='{s}'",
                offset=0, length=per_subject)
        for r in (x["row"] for x in j["rows"]):
            items.append({"subject": s, "q": r["question"], "choices": r["choices"], "a": "ABCD"[r["answer"]]})
    write("mmlu.jsonl", items)


def thai_onet(n=1000):
    items = []
    for r in rows("typhoon-ai/thai_exam", "onet", "test", n):
        choices = [r[k] for k in "abcde" if r.get(k) not in (None, "")]
        if r["answer"] not in "abcde"[:len(choices)]:
            continue
        items.append({"subject": r["subject"], "q": r["question"], "choices": choices, "a": r["answer"]})
    write("thai_onet.jsonl", items)


def humaneval():  # all 164 problems: prompt (signature + docstring), test (check function), entry point
    write("humaneval.jsonl", [{"id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry": r["entry_point"]}
                              for r in rows("openai/openai_humaneval", "openai_humaneval", "test", 164)])


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["humaneval"]:
        humaneval()
        sys.exit()
    if "--skip-gsm8k" not in sys.argv:
        gsm8k()
    mmlu()
    thai_onet()
    humaneval()
