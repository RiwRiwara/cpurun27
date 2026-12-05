#!/usr/bin/env python3
"""Draw the README charts (docs/img/*.svg) from the benchmark results. Standard library only.

  python3 scripts/make_charts.py

Reads bench/eval/*.json (bench/mac_eval.sh) and bench/compare/*.json (bench/mac_compare.sh).
The SVGs follow the viewer's light/dark setting and have every value written on its bar.
"""
import json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "docs", "img")
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
STYLE = """<style>
text{font-family:%s}
.t{fill:#1f2328}.s{fill:#59636e}.g{stroke:#d1d9e0}.b{stroke:#818b98}
.c1{fill:#257de0}.c2{fill:#f47230}.c3{fill:#00b894}.n{fill:#a8b1bb}
.pCPU{fill:#ddf4ff}.tCPU{fill:#0969da}.pGPU{fill:#fff1e5}.tGPU{fill:#bc4c00}
@media (prefers-color-scheme:dark){.t{fill:#f0f6fc}.s{fill:#9198a1}.g{stroke:#3d444d}.b{stroke:#656c76}
.c1{fill:#338ced}.c2{fill:#e76624}.c3{fill:#00a888}.n{fill:#545d68}
.pCPU{fill:#0c2d6b}.tCPU{fill:#79c0ff}.pGPU{fill:#3d1d00}.tGPU{fill:#ffa657}}
</style>""" % FONT


def load(path):
    with open(os.path.join(ROOT, path)) as f:
        return json.load(f)


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;")


def text(x, y, s, cls="t", size=13, anchor="start", weight=400):
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def hbar(x0, y, length, h, cls, r=4):  # square at the baseline, rounded data end
    if length <= 0:
        return ""
    r = min(r, length, h / 2)
    x1 = x0 + length
    return (f'<path class="{cls}" d="M{x0:.1f},{y:.1f}H{x1 - r:.1f}A{r},{r} 0 0 1 {x1:.1f},{y + r:.1f}'
            f'V{y + h - r:.1f}A{r},{r} 0 0 1 {x1 - r:.1f},{y + h:.1f}H{x0:.1f}Z"/>')


def vbar(x, base, height, w, cls, r=4):
    if height <= 0:
        return ""
    r = min(r, height, w / 2)
    top = base - height
    return (f'<path class="{cls}" d="M{x:.1f},{base:.1f}V{top + r:.1f}A{r},{r} 0 0 1 {x + r:.1f},{top:.1f}'
            f'H{x + w - r:.1f}A{r},{r} 0 0 1 {x + w:.1f},{top + r:.1f}V{base:.1f}Z"/>')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{esc(title)}"><title>{esc(title)}</title>{STYLE}{"".join(body)}</svg>\n')


def bar_table(title, subtitle, rows, cols, note, path):
    """rows: [(label, sublabel, cls)], cols: [(heading, values, fmt, hint)]: one bar column per metric,
    each on its own scale from zero (small multiples, not a shared axis)."""
    W, label_w, pad, row_h, bar_h = 820, 210, 24, 40, 20
    col_w = (W - label_w - pad) / len(cols)
    top = 74
    body = [text(0, 20, title, size=16, weight=600), text(0, 42, subtitle, "s", 13)]
    for c, (head, vals, fmt, hint) in enumerate(cols):
        x0 = label_w + c * col_w
        body.append(text(x0, top - 10, head, size=13, weight=600))
        if hint:
            body.append(text(x0 + col_w - 28, top - 10, hint, "s", 11, "end"))
        vmax = max(vals) * 1.0
        span = col_w - 76  # room for the value label at the tip
        body.append(f'<line class="b" x1="{x0:.1f}" x2="{x0:.1f}" y1="{top:.1f}" '
                    f'y2="{top + row_h * len(rows):.1f}" stroke-width="1"/>')
        for i, (v, (_, _, cls, *_)) in enumerate(zip(vals, rows)):
            y = top + i * row_h + (row_h - bar_h) / 2
            L = span * v / vmax
            body.append(hbar(x0, y, L, bar_h, cls))
            body.append(text(x0 + L + 6, y + bar_h / 2 + 4.5, fmt(v), size=13, weight=600))
    for i, (label, sub, cls, *hw) in enumerate(rows):
        y = top + i * row_h + row_h / 2
        x = 18
        body.append(f'<rect class="{cls}" x="0" y="{y - 5:.1f}" width="10" height="10" rx="2"/>')
        if hw:  # a CPU / GPU tag in front of the name
            body.append(f'<rect class="p{hw[0]}" x="{x}" y="{y - 16:.1f}" width="34" height="16" rx="4"/>')
            body.append(text(x + 17, y - 4, hw[0], f"t{hw[0]}", 10, "middle", 700))
            x += 42
        body.append(text(x, y - 2 if sub else y + 4.5, label, size=13, weight=600))
        if sub:
            body.append(text(18, y + 13, sub, "s", 11))
    H = top + row_h * len(rows) + 30
    body.append(text(0, H - 8, note, "s", 11))
    with open(path, "w") as f:
        f.write(svg(W, H, body, title))


def accuracy(models, path):
    tasks = [("gsm8k", "GSM8K", "math, 200"), ("mmlu", "MMLU", "57 subjects, 285"),
             ("thai", "Thai O-NET", "exam, 162"), ("tools", "Tool calls", "EN + TH, 24")]
    W, H, left, top, base = 820, 330, 44, 92, 270
    plot_h = base - top
    gw, bw, gap = (W - left) / len(tasks), 30, 2
    body = [text(0, 20, "Accuracy, same questions for all three", size=16, weight=600),
            text(0, 42, "Temperature 0, thinking off. Higher is better.", "s", 13)]
    lx = 0  # legend
    for name, _, cls, _ in models:
        body.append(f'<rect class="{cls}" x="{lx}" y="56" width="10" height="10" rx="2"/>')
        body.append(text(lx + 16, 65, name, size=12))
        lx += 16 + len(name) * 6.6 + 22
    for pct in (0, 25, 50, 75, 100):
        y = base - plot_h * pct / 100
        body.append(f'<line class="{"b" if pct == 0 else "g"}" x1="{left}" x2="{W}" y1="{y:.1f}" y2="{y:.1f}" '
                    f'stroke-width="1"/>')
        body.append(text(left - 8, y + 4, f"{pct}%", "s", 11, "end"))
    for t, (key, name, sub) in enumerate(tasks):
        gx = left + t * gw + (gw - (3 * bw + 2 * gap)) / 2
        for m, (_, res, cls, _) in enumerate(models):
            acc = res[key]["acc"] * 100
            x = gx + m * (bw + gap)
            hgt = plot_h * acc / 100
            body.append(vbar(x, base, hgt, bw, cls))
            body.append(text(x + bw / 2, base - hgt - 6, f"{acc:.0f}", size=12, anchor="middle", weight=600))
        cx = left + t * gw + gw / 2
        body.append(text(cx, base + 20, name, size=13, anchor="middle", weight=600))
        body.append(text(cx, base + 36, sub, "s", 11, anchor="middle"))
    body.append(text(0, H - 6, "95% intervals: about ±3 points (GSM8K), ±5 (MMLU), ±8 (Thai). "
                     "Differences smaller than that are noise.", "s", 11))
    with open(path, "w") as f:
        f.write(svg(W, H, body, "Accuracy, same questions for all three"))


def main():
    os.makedirs(OUT, exist_ok=True)
    b27, q9, b9 = (load(f"bench/eval/{n}.json") for n in
                   ("bonsai27-cpurun27", "qwen9-q4km-llamacpp", "bonsai9-cpurun27"))
    models = [("Bonsai 2.5 27B · cpurun27", b27, "c1", "ternary, MTP on"),
              ("Qwen3.5-9B Q4_K_M · llama.cpp CPU", q9, "c2", "4-bit"),
              ("Bonsai 2 9B · cpurun27", b9, "c3", "ternary")]
    accuracy(models, os.path.join(OUT, "accuracy.svg"))

    # RAM needed: cpurun27 serves the weights from the mapped file, so its peak RSS is what it needs.
    # llama.cpp on the CPU copies Q4_K weights into its own memory and the mapped file stays in RSS as
    # clean pages: footprint + file pages in use, measured with footprint/vmmap (5.8 GB, RSS 10.2 GB).
    ram_needed = {"c1": b27["ram_mb"] / 1000, "c2": 5.8, "c3": b9["ram_mb"] / 1000}
    rows = [("Bonsai 2.5 27B", "cpurun27 · ternary · MTP on", "c1"),
            ("Qwen3.5-9B Q4_K_M", "llama.cpp · CPU only", "c2"),
            ("Bonsai 2 9B", "cpurun27 · ternary", "c3")]
    sp = lambda r, i, k: r["speed"][i][k]
    bar_table("Speed and memory at the same budget, CPU only",
              "Apple M6, 24 GB, 12 threads. 2K-token prompt, 128 tokens generated.",
              rows,
              [("Decode", [sp(m[1], 1, "decode_tok_s") for m in models], lambda v: f"{v:.1f} tok/s", "higher is better"),
               ("Prompt processing", [sp(m[1], 1, "prefill_tok_s") for m in models], lambda v: f"{v:.0f} tok/s", ""),
               ("RAM needed", [ram_needed[c] for _, _, c in rows], lambda v: f"{v:.1f} GB", "lower is better")],
              "RAM needed: peak for cpurun27; for llama.cpp its own memory plus the model-file pages it reads "
              "(RSS shows 10.2 GB).",
              os.path.join(OUT, "speed.svg"))

    names = ("cpurun27-cpu", "llama.cpp-cpu", "llama.cpp-gpu", "mlx-gpu")
    runs = [load(f"bench/compare/{n}.json") for n in names]
    rows = [("cpurun27", "this project · CPU only", "c1", "CPU"),
            ("llama.cpp", "PrismML fork · CPU only", "n", "CPU"),
            ("llama.cpp", "PrismML fork · Metal GPU", "n", "GPU"),
            ("MLX", "PrismML MLX pack · Metal GPU", "n", "GPU")]
    bar_table("Same model, same Mac: CPU against CPU, and the GPU for reference",
              "Ternary Bonsai 2.5 27B: the GGUF file, and PrismML's MLX pack of the same weights. "
              "2K-token prompt, 128 tokens generated.",
              rows,
              [("Decode", [sp(m, 1, "decode_tok_s") for m in runs], lambda v: f"{v:.1f} tok/s", "higher is better"),
               ("Prompt processing", [sp(m, 1, "prefill_tok_s") for m in runs], lambda v: f"{v:.0f} tok/s", ""),
               ("Peak memory", [m["ram_mb"] / 1000 for m in runs], lambda v: f"{v:.1f} GB", "lower is better")],
              "Peak memory over the speed test (prompts up to 8K), 16K context; for MLX the macOS footprint, "
              "which counts GPU buffers. Apple M6, 24 GB.",
              os.path.join(OUT, "engine.svg"))
    print("wrote", ", ".join(sorted(os.listdir(OUT))))


if __name__ == "__main__":
    main()
