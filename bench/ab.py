"""Neutral speed measurement of cpurun27: one version, or two versions against each other.

    python3 bench/ab.py HEAD                 # one version: medians for the README
    python3 bench/ab.py v0.2.0 HEAD          # A against B (git refs; "." = the working tree)
    python3 bench/ab.py HEAD HEAD            # A/A: how much this machine varies on its own

The rules are fixed here, before any result is seen, and are the same for both sides:
  - Prompts: built in a fixed order from the pinned public eval sets (HumanEval code, MMLU English,
    Thai O-NET), never picked by hand. Every version gets exactly the same text.
  - Both sides use the same model file, threads, temperature 0, and no speculation (CPURUN_MTP=0),
    so only the engine differs.
  - Each test starts with one warm-up run per side that is not counted (weights into the page cache).
  - Rounds alternate the order (A B, B A, A B, ...) so warm-up, heat and background work fall on both.
  - Every run is kept in the JSON. The report gives the median and the min-max, no run is dropped.
  - A/B verdict per test: the B/A ratio of each round (paired), and how many rounds went each way.
    "faster"/"slower" only when every round agrees (6 of 6: sign test p = 0.03); otherwise "no clear
    difference". With an A/A result on file, a median difference inside the A/A spread is also
    reported as no clear difference.
  - The machine state (swap, free memory, load, CPU speed limit) is recorded before and after.
  - Your own use of the computer is kept out: each run waits until nobody has touched the keyboard or
    mouse for IDLE seconds (120) and other programs use little CPU; a run during which the keyboard or
    mouse was used, or other programs used more than BUSY % CPU (50 = half a core), is discarded and
    run again. This rule looks only at the machine, never at the result; discarded runs are counted
    and kept in the JSON. The Mac is kept awake (caffeinate) until the end, so it can run overnight.

Environment: MODEL (default models/bonsai-2.5-27b-mtp.gguf), ROUNDS (6), TESTS (all:
pp512,pp2k,pp8k,tg128), COOL (seconds between runs, 3), STRICT=1 (stop if the machine is not idle),
IDLE (120), BUSY (50).
Results: bench/ab/<date>-<a>-vs-<b>.md and .json.
"""
import json, os, re, statistics, subprocess, sys, threading, time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
MODEL = os.path.abspath(os.environ.get("MODEL", "models/bonsai-2.5-27b-mtp.gguf"))
ROUNDS = int(os.environ.get("ROUNDS", "6"))
COOL = float(os.environ.get("COOL", "3"))
IDLE = float(os.environ.get("IDLE", "120"))
BUSY = float(os.environ.get("BUSY", "50"))
TESTS_ALL = {
    # name: (approximate prompt characters, tokens to generate)
    "pp512": (2000, 32),
    "pp2k": (8000, 32),
    "pp8k": (32000, 32),
    "tg128": (0, 128),
}
TESTS = [t for t in os.environ.get("TESTS", ",".join(TESTS_ALL)).split(",") if t]
OUT = os.path.join(ROOT, "bench", "ab")
LINE = re.compile(r"prompt (\d+) tok in ([\d.]+)s \(([\d.]+) tok/s\) \| generated (\d+) tok, decode ([\d.]+) tok/s \| peak RSS (\d+) MB")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)


# ---------------------------------------------------------------- prompts (fixed, from public sets)

def texts():
    """Round-robin over the pinned sets: HumanEval prompt, MMLU question, O-NET question, ..."""
    def load(name, key):
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "data", name), encoding="utf-8")]
        return [r[key] if isinstance(r[key], str) else json.dumps(r[key], ensure_ascii=False) for r in rows]
    he, mm, th = load("humaneval.jsonl", "prompt"), load("mmlu.jsonl", "q"), load("thai_onet.jsonl", "q")
    for i in range(max(len(he), len(mm), len(th))):
        for src in (he, mm, th):
            if i < len(src):
                yield src[i]


def prompt(chars):
    if chars == 0:
        return "Write a short story about a lighthouse keeper who finds a message in a bottle."
    parts, n = [], 0
    for t in texts():
        if n >= chars:
            break
        parts.append(t.strip())
        n += len(parts[-1]) + 2
    return "Here are some texts.\n\n" + "\n\n".join(parts) + "\n\nSummarize the texts above in three sentences."


# ---------------------------------------------------------------- builds

def build(ref):
    """Binary for a git ref ('.' = working tree). Each ref is built in its own worktree and target dir."""
    if ref == ".":
        r = sh(["cargo", "build", "--release", "-q"])
        if r.returncode:
            sys.exit(r.stderr)
        return os.path.join(ROOT, "target", "release", "cpurun27"), "working tree"
    sha = sh(["git", "rev-parse", "--short", ref + "^{commit}"]).stdout.strip()
    if not sha:
        sys.exit(f"unknown git ref {ref}")
    binp = os.path.join(ROOT, "target", "ab", f"bin-{sha}", "release", "cpurun27")
    if not os.path.exists(binp):
        src = os.path.join(ROOT, "target", "ab", f"src-{sha}")
        if not os.path.exists(src):
            r = sh(["git", "worktree", "add", "--detach", "-q", src, sha])
            if r.returncode:
                sys.exit(r.stderr)
        print(f"building {ref} ({sha}) ...", flush=True)
        r = sh(["cargo", "build", "--release", "-q"], cwd=src, env={**os.environ, "CARGO_TARGET_DIR": os.path.join(ROOT, "target", "ab", f"bin-{sha}")})
        sh(["git", "worktree", "remove", "--force", src])
        if r.returncode:
            sys.exit(r.stderr)
    return binp, sha


# ---------------------------------------------------------------- machine state

def machine():
    def num(pat, text, default=None):
        m = re.search(pat, text)
        return float(m.group(1)) if m else default
    swap = num(r"used = ([\d.]+)M", sh("sysctl vm.swapusage").stdout, 0.0)
    free = num(r"free percentage: (\d+)%", sh("memory_pressure").stdout)
    load = os.getloadavg()[0]
    limit = num(r"CPU_Speed_Limit\s*=\s*(\d+)", sh("pmset -g therm").stdout, 100.0)
    chip = sh("sysctl -n machdep.cpu.brand_string").stdout.strip()
    mem = num(r"(\d+)", sh("sysctl -n hw.memsize").stdout, 0) / 2**30
    return {"chip": chip, "ram_gb": round(mem), "swap_used_mb": swap, "mem_free_pct": free, "load_1m": round(load, 2), "cpu_speed_limit_pct": limit,
            "time": datetime.now().isoformat(timespec="seconds")}


def check_idle(m):
    issues = []
    if m["swap_used_mb"] > 512:
        issues.append(f"{m['swap_used_mb']:.0f} MB of swap in use (a restart clears it)")
    if m["load_1m"] > 2.0:
        issues.append(f"load {m['load_1m']} (other programs are busy)")
    if m["cpu_speed_limit_pct"] < 100:
        issues.append(f"CPU speed limited to {m['cpu_speed_limit_pct']:.0f}% (heat)")
    return issues


# ---------------------------------------------------------------- keeping your own use out

def user_idle_s():
    """Seconds since the last keyboard or mouse input (macOS HIDIdleTime)."""
    for line in sh("ioreg -c IOHIDSystem").stdout.splitlines():
        if "HIDIdleTime" in line:
            return int(line.split()[-1]) / 1e9
    return float("inf")


def others_cpu():
    """CPU % of every process except cpurun27 and this script (ps: recent average per process)."""
    me = os.getpid()
    tot = 0.0
    for line in sh(["ps", "-Ao", "pid=,pcpu=,comm="]).stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, cpu, comm = int(parts[0]), float(parts[1]), parts[2]
        if pid == me or "cpurun27" in comm:
            continue
        tot += cpu
    return tot


def wait_idle():
    shown = False
    while True:
        idle, busy = user_idle_s(), others_cpu()
        if idle >= IDLE and busy < BUSY:
            return
        if not shown:
            print(f"  waiting: keyboard/mouse idle {idle:.0f}/{IDLE:.0f} s, other programs {busy:.0f}% CPU (< {BUSY:.0f}%) ...", flush=True)
            shown = True
        time.sleep(10)


# ---------------------------------------------------------------- runs

def run(binp, test, guard=True):
    """One run; with guard, returns None if your use of the machine disturbed it."""
    chars, n = TESTS_ALL[test]
    env = {**os.environ, "CPURUN_MTP": "0"}
    if guard:
        wait_idle()
    peak = [0.0]
    stop = threading.Event()

    def watch():
        while not stop.wait(2):
            peak[0] = max(peak[0], others_cpu())
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    t0 = time.time()
    r = sh([binp, MODEL, "-m", "gen", "-t", "0", "-n", str(n), "-i", prompt(chars)], env=env, timeout=3600)
    took = time.time() - t0
    stop.set()
    w.join()
    touched = user_idle_s() < took
    if guard and (touched or peak[0] >= BUSY):
        why = "keyboard/mouse used" if touched else f"other programs {peak[0]:.0f}% CPU"
        print(f"  discarded ({why}), running again", flush=True)
        DISCARDED.append({"test": test, "bin": binp, "why": why, "time": datetime.now().isoformat(timespec="seconds")})
        return None
    m = LINE.search(r.stderr + r.stdout)
    if not m:
        sys.exit(f"{binp}: no result line\n{(r.stderr + r.stdout)[-2000:]}")
    ptok, psec, pps, gen, tgs, rss = m.groups()
    return {"prompt_tok": int(ptok), "prompt_s": float(psec), "pp_tok_s": float(pps), "gen_tok": int(gen), "tg_tok_s": float(tgs), "peak_rss_mb": int(rss)}


DISCARDED = []


def guarded(binp, test):
    for _ in range(20):
        res = run(binp, test)
        if res is not None:
            return res
    sys.exit("20 runs in a row were disturbed: stopping")


def metric(test):
    return "tg_tok_s" if test.startswith("tg") else "pp_tok_s"


def summary(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def main():
    refs = sys.argv[1:] or ["."]
    if len(refs) > 2:
        sys.exit(__doc__)
    if not os.path.exists(MODEL):
        sys.exit(f"no model {MODEL} (MODEL=...)")
    sides = []
    for ref in refs:
        binp, sha = build(ref)
        sides.append({"ref": ref, "commit": sha, "bin": binp})
    pair = len(sides) == 2
    subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # stay awake until this script ends
    if pair and sides[0]["bin"] == sides[1]["bin"]:
        print("A/A: the same build on both sides (measures the machine's own variation)")
    before = machine()
    issues = check_idle(before)
    for i in issues:
        print("warning:", i)
    if issues and os.environ.get("STRICT") == "1":
        sys.exit("STRICT=1: machine not idle, stopping")
    names = ["A", "B"] if pair else ["A"]
    runs = {t: {n: [] for n in names} for t in TESTS}
    t0 = time.time()
    for test in TESTS:
        for k, s in enumerate(sides):
            print(f"{test}: warm-up {names[k]}", flush=True)
            run(s["bin"], test, guard=False)
        for rnd in range(ROUNDS):
            order = list(range(len(sides))) if rnd % 2 == 0 else list(reversed(range(len(sides))))
            for k in order:
                time.sleep(COOL)
                res = guarded(sides[k]["bin"], test)
                res["round"] = rnd
                runs[test][names[k]].append(res)
                print(f"{test} round {rnd + 1}/{ROUNDS} {names[k]}: {res[metric(test)]:.2f} tok/s", flush=True)
    after = machine()

    # A/A spread on file (latest), for the verdict
    aa = None
    if pair:
        for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
            if f.endswith(".json") and "-aa-" in f:
                aa = json.load(open(os.path.join(OUT, f)))
    report = {"protocol": "bench/ab.py", "model": os.path.basename(MODEL), "rounds": ROUNDS, "sides": [{k: v for k, v in s.items() if k != "bin"} for s in sides],
              "machine_before": before, "machine_after": after, "discarded": DISCARDED, "minutes": round((time.time() - t0) / 60, 1), "tests": {}}
    lines = []
    title = f"{sides[0]['ref']} ({sides[0]['commit']})" + (f" vs {sides[1]['ref']} ({sides[1]['commit']})" if pair else "")
    lines.append(f"# cpurun27 speed: {title}\n")
    lines.append(f"{before['chip']}, {before['ram_gb']} GB, model `{report['model']}`, {ROUNDS} rounds per test, order alternating, "
                 f"warm-up run not counted, temperature 0, no speculation. {report['minutes']} min.\n")
    lines.append(f"Machine before: swap {before['swap_used_mb']:.0f} MB, free memory {before['mem_free_pct']}%, load {before['load_1m']}, "
                 f"CPU speed limit {before['cpu_speed_limit_pct']:.0f}%. After: swap {after['swap_used_mb']:.0f} MB, load {after['load_1m']}, "
                 f"limit {after['cpu_speed_limit_pct']:.0f}%. Runs discarded because the machine was in use: {len(DISCARDED)}." + (" **Not idle: " + "; ".join(issues) + ".**" if issues else "") + "\n")
    if pair:
        lines.append("| test | tokens | A median (min–max) | B median (min–max) | B/A median (rounds min–max) | rounds B faster | verdict | peak RAM A / B |")
        lines.append("|---|---|---|---|---|---|---|---|")
    else:
        lines.append("| test | prompt tokens | tok/s median (min–max) | peak RAM |")
        lines.append("|---|---|---|---|")
    for test in TESTS:
        mt = metric(test)
        what = "decode" if mt == "tg_tok_s" else "prompt"
        a = [r[mt] for r in runs[test]["A"]]
        entry = {"metric": mt, "A": {"runs": runs[test]["A"], **summary(a)}}
        tok = runs[test]["A"][0]["prompt_tok"] if mt == "pp_tok_s" else runs[test]["A"][0]["gen_tok"]
        if pair:
            b = [r[mt] for r in runs[test]["B"]]
            ratios = [rb[mt] / ra[mt] for ra, rb in zip(runs[test]["A"], runs[test]["B"])]
            up = sum(r > 1 for r in ratios)
            med = statistics.median(ratios)
            noise = None
            if aa and test in aa["tests"]:
                rr = aa["tests"][test]["ratios"]
                noise = max(abs(x - 1) for x in rr)
            if len(ratios) < 6:
                verdict = "too few rounds for a verdict (6+)"
            elif up == len(ratios) and (noise is None or med - 1 > noise):
                verdict = "B faster"
            elif up == 0 and (noise is None or 1 - med > noise):
                verdict = "B slower"
            else:
                verdict = "no clear difference"
            entry.update({"B": {"runs": runs[test]["B"], **summary(b)}, "ratios": ratios, "rounds_b_faster": up, "verdict": verdict, "aa_noise": noise})
            ram = f"{max(r['peak_rss_mb'] for r in runs[test]['A'])} / {max(r['peak_rss_mb'] for r in runs[test]['B'])} MB"
            lines.append(f"| {test} ({what}) | {tok} | {statistics.median(a):.2f} ({min(a):.2f}–{max(a):.2f}) | {statistics.median(b):.2f} ({min(b):.2f}–{max(b):.2f}) | "
                         f"{med:.3f} ({min(ratios):.3f}–{max(ratios):.3f}) | {up}/{len(ratios)} | {verdict} | {ram} |")
        else:
            lines.append(f"| {test} ({what}) | {tok} | {statistics.median(a):.2f} ({min(a):.2f}–{max(a):.2f}) | {max(r['peak_rss_mb'] for r in runs[test]['A'])} MB |")
        report["tests"][test] = entry
    if pair:
        lines.append("\nVerdict: \"faster\"/\"slower\" only when B beat (or lost to) A in every round" +
                     (" and by more than the A/A spread on file" if aa else " (no A/A run on file: run `python3 bench/ab.py HEAD HEAD` to measure the machine's own spread)") + ".")
    os.makedirs(OUT, exist_ok=True)
    tag = "aa" if pair and sides[0]["bin"] == sides[1]["bin"] else ("-vs-".join(s["commit"].replace(" ", "") for s in sides))
    stem = os.path.join(OUT, f"{datetime.now():%Y%m%d-%H%M}-{tag}-{report['model'].replace('.gguf', '')}")
    json.dump(report, open(stem + ".json", "w"), indent=1)
    open(stem + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {stem}.md / .json")


if __name__ == "__main__":
    main()
