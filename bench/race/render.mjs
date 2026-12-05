// Replay recorded runs side by side and write docs/img/race.gif.
//   cd bench/race && npm i --no-save playwright && node render.mjs cpurun27.json llama-cpu.json llama-gpu.json mlx-gpu.json
// Real time until our engine is done (+2 s), then fast-forward so the slowest finishes within ~6 s.
// CPU-only thread race (docs/img/race-threads.gif), labels taken from the recordings:
//   RACE=threads node render.mjs threads/cpurun27-j12.json threads/cpurun27-j6.json ... llama-cpu.json
import { chromium } from "playwright";
import { readFileSync, mkdirSync, rmSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const FPS = 12, HOLD = 4;
const runs = process.argv.slice(2).map(f => JSON.parse(readFileSync(path.resolve(f), "utf8")));
const THREADS = process.env.RACE === "threads";
runs.forEach((r, i) => {
  if (THREADS) {  // every lane is on the CPU; the label says how many threads ("12 threads")
    r.ours = r.name === "cpurun27"; r.hw = "CPU";
    r.threads = parseInt(r.label, 10);
    return;
  }
  r.ours = i === 0;
  r.hw = /GPU/.test(r.label) ? "GPU" : "CPU";
  r.label = r.ours ? "this project · CPU only" : r.name === "MLX" ? "PrismML MLX pack · Metal GPU"
    : /GPU/.test(r.label) ? "PrismML fork · Metal GPU" : "PrismML fork · CPU only";
});
const race = {
  prompt: runs[0].prompt, runs,
  title: THREADS ? "CPU only, cpurun27 at 2 to 12 threads against llama.cpp" : "",
  model: THREADS ? "Ternary Bonsai 2.5 27B · the same GGUF file for every run"
    : "Ternary Bonsai 2.5 27B · the same weights for all: GGUF file, MLX pack for MLX",
  machine: THREADS ? "Apple M6 · 24 GB · CPU only, 2 to 12 threads" : "Apple M6 · 24 GB · 12 CPU threads",
  foot: THREADS ? "Each run alone on the same Mac, replayed together in real time"
    : "Temperature 0 · each engine ran alone, replayed together in real time",
};
const realEnd = runs[0].total_s + 2;
const last = Math.max(...runs.map(r => r.total_s));
const speed = last > realEnd ? Math.max(1, Math.ceil((last - realEnd) / 6)) : 1;
const times = [];
for (let t = 0; t <= Math.min(realEnd, last); t += 1 / FPS) times.push([t, ""]);
for (let t = realEnd; t <= last; t += speed / FPS) times.push([t, `▶▶ ${speed}× speed`]);
const text = r => r.events.map(e => e[1]).join("");
const same = runs.every(r => text(r) === text(runs[0]));
for (let i = 0; i < HOLD * FPS; i++) times.push([last + 0.001, same ? (THREADS ? "✓ same answer from all five" : `✓ all ${["", "one", "two", "three", "four", "five"][runs.length]} wrote the same answer, word for word`) : ""]);

const frames = path.join(here, "frames");
rmSync(frames, { recursive: true, force: true });
mkdirSync(frames);
const browser = await chromium.launch({ channel: "chrome" });  // the installed Google Chrome
const page = await browser.newPage({ viewport: { width: 1200, height: 675 } });
await page.addInitScript(r => { window.RACE = r; }, race);
await page.goto("file://" + path.join(here, THREADS ? "race-threads.html" : "race.html"));
for (let i = 0; i < times.length; i++) {
  await page.evaluate(([t, ff]) => window.render(t, ff), times[i]);
  await page.screenshot({ path: path.join(frames, `f${String(i).padStart(5, "0")}.png`) });
}
await browser.close();
const out = path.join(here, "..", "..", "docs", "img", THREADS ? "race-threads.gif" : "race.gif");
const vf = `fps=${FPS},scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];` +
           `[b][p]paletteuse=dither=none:diff_mode=rectangle`;
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-framerate", String(FPS), "-i", path.join(frames, "f%05d.png"),
  "-vf", vf, "-loop", "0", out]);
rmSync(frames, { recursive: true, force: true });
console.log(`wrote ${out}: ${times.length} frames, fast-forward ${speed}x`);
