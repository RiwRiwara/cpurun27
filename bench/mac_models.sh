#!/usr/bin/env bash
# Speed and resources only (no accuracy), CPU only, 12 threads: cpurun27 on the ternary Bonsai models, and
# stock llama.cpp / ik_llama.cpp on Bonsai 27B and on popular 4-bit models that fit an 8 GB Mac.
# Each run: ~500- and ~2000-token prompt, 128 tokens generated (eval/compare.py --tasks speed).
# Records peak RSS and the CPU time the server used (average busy cores). Results: bench/models/*.json
#   bash bench/mac_models.sh                 # everything below
#   ONLY="cpurun27-bonsai2-4b qwen3.5-4b" bash bench/mac_models.sh
# llama.cpp runs without mmap (stock: --load-mode none, ik_llama.cpp: --no-mmap), so its RSS is the memory it really holds (with mmap the file pages it
# mapped would count too). cpurun27 maps its .tl file: its RSS is the weights it reads plus its own memory.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=bench/models
mkdir -p "$OUT"
ENG="${ENG:-../engines}"                          # stock llama.cpp and ik_llama.cpp builds
UP="$ENG/llama-upstream/build/bin/llama-server"
IK="$ENG/ik_llama/build/bin/llama-server"
T=$(sysctl -n hw.ncpu)
M=models
cargo build --release -q 2>&1 | tail -3

#  name                    engine   model file
RUNS="
cpurun27-bonsai2.5-27b     cpurun   bonsai-2.5-27b-mtp.gguf
cpurun27-bonsai2-9b        cpurun   Ternary-Bonsai-2-9B-PTQ1_0.gguf
cpurun27-bonsai2-4b        cpurun   Ternary-Bonsai-2-4B-PTQ1_0.gguf
cpurun27-bonsai2-2b        cpurun   Ternary-Bonsai-2-2B-PTQ1_0.gguf
llamacpp-bonsai2.5-27b-q2  upstream Ternary-Bonsai-2.5-27B-Q2_0.gguf
cpurun27-bonsai27b-1bit    cpurun   Bonsai-27B-Q1_0.gguf
llamacpp-bonsai27b-1bit    upstream Bonsai-27B-Q1_0.gguf
iklcpp-bonsai2.5-27b       ik       bonsai-2.5-27b-mtp.gguf
qwen3.5-9b                 upstream Qwen3.5-9B-Q4_K_M.gguf
qwen3.5-4b                 upstream Qwen3.5-4B-Q4_K_M.gguf
llama3.1-8b                upstream Llama-3.1-8B-Instruct-Q4_K_M.gguf
gemma4-e4b                 upstream gemma-4-E4B-it-Q4_K_M.gguf
gemma4-12b                 upstream gemma-4-12b-it-Q4_K_M.gguf
"
echo "$RUNS" | while read -r name eng file; do
  [ -z "$name" ] && continue
  case " ${ONLY:-$name} " in *" $name "*) ;; *) continue ;; esac
  [ -f "$M/$file" ] || { echo "skip $name: $M/$file missing"; continue; }
  case $eng in
    cpurun)   cmd=(target/release/cpurun27 "$M/$file" -m serve -P 8110 -c 16384 -j "$T") ;;
    upstream) cmd=("$UP" -m "$M/$file" -ngl 0 -lm none -c 16384 -np 1 --cache-ram 0 --jinja --port 8110 -t "$T") ;;
    ik)       cmd=("$IK" -m "$M/$file" -ngl 0 --no-mmap -c 16384 -np 1 --jinja --port 8110 -t "$T") ;;
  esac
  "${cmd[@]}" > "$OUT/$name.server.log" 2>&1 &
  PID=$!
  up=0; for i in $(seq 300); do curl -sf localhost:8110/v1/models >/dev/null && { up=1; break; }; kill -0 $PID 2>/dev/null || break; sleep 1; done
  if [ $up = 0 ]; then echo "$name did not start (see $OUT/$name.server.log)"; kill $PID 2>/dev/null; wait $PID 2>/dev/null; continue; fi
  cpu0=$(ps -o time= -p $PID | awk -F'[:.]' '{print ($1*60+$2)}'); t0=$(date +%s)
  python3 -u eval/compare.py --url http://127.0.0.1:8110/v1 --name "$name" --out "$OUT/$name.json" --pid $PID \
    --tasks speed --lengths 16,64 2>&1 | tee "$OUT/$name.log"
  cpu1=$(ps -o time= -p $PID | awk -F'[:.]' '{print ($1*60+$2)}'); t1=$(date +%s)
  python3 - "$OUT/$name.json" "$eng" "$file" "$M/$file" $((cpu1 - cpu0)) $((t1 - t0)) <<'EOF'
import json, os, sys
p, eng, file, path, cpu, wall = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
d = json.load(open(p))
d.update(engine=eng, file=file, file_gb=round(os.path.getsize(path) / 1e9, 2),
         cpu_s=cpu, wall_s=wall, avg_cores=round(cpu / max(wall, 1), 1))
json.dump(d, open(p, "w"), indent=1)
print(f"  {d['name']}: peak RSS {d.get('ram_mb')} MB, file {d['file_gb']} GB, {d['avg_cores']} cores busy on average")
EOF
  kill $PID; wait $PID 2>/dev/null; sleep 3
done
