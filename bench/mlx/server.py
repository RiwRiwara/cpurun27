#!/usr/bin/env python3
"""A minimal OpenAI-compatible server around PrismML's MLX pack, so eval/compare.py and
bench/race/record.py can measure MLX on the Metal GPU the same way as the other engines.

  bash bench/mlx/run.sh            # sets up the venv and model, then measures

It uses the pack's own loader (runtime/vision_artifact.py, which applies the Hadamard transforms)
and mlx-vlm's stream_generate, as in the pack's README. Text only: the vision tower is dropped after
loading. Greedy (temperature 0), thinking off, one request at a time, no prompt cache.
"""
import argparse, json, re, sys, time, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def parse_tool_calls(text):
    """The template's XML calls (<tool_call><function=name><parameter=k>v</parameter>...) to OpenAI
    tool_calls (non-streamed replies only). A value that parses as JSON is kept as JSON."""
    calls = []
    for i, blk in enumerate(re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)):
        m = re.search(r"<function=([^>\s]+)>", blk)
        if not m:
            continue
        args = {}
        for k, v in re.findall(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", blk, re.S):
            try:
                args[k] = json.loads(v)
            except ValueError:
                args[k] = v
        calls.append({"id": f"call_{i}", "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(args, ensure_ascii=False)}})
    content = text.split("<tool_call>")[0].strip() if calls else text
    return content, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack", help="downloaded prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit folder")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--prefill-step", type=int, default=0,
                    help="process the prompt in chunks of this many tokens (less memory); 0 = all at once")
    ap.add_argument("--cpu", action="store_true", help="run on the CPU only (MLX's CPU backend), not the GPU")
    ap.add_argument("--keep-vision", action="store_true", help="keep the FP16 vision tower in memory")
    a = ap.parse_args()
    pack = Path(a.pack).resolve()
    sys.path.insert(0, str(pack / "runtime"))

    import mlx.core as mx
    if a.cpu:  # before mlx-vlm is imported: it creates its generation stream on the default device
        mx.set_default_device(mx.cpu)
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from mlx_vlm import stream_generate
    from vision_artifact import load_vl_model

    if a.cpu:  # mlx-vlm sets a Metal wired-memory limit, which has no meaning on the CPU
        import contextlib, importlib
        dispatch = importlib.import_module("mlx_vlm.generate.dispatch")
        dispatch.wired_limit = lambda *args, **kw: contextlib.nullcontext()
    t0 = time.time()
    model, processor, _ = load_vl_model(pack)
    if not a.keep_vision:
        model.vision_tower = None  # text only; frees ~0.9 GB of FP16 weights
        mx.clear_cache()
    print(f"loaded in {time.time() - t0:.1f} s, {mx.get_active_memory() / 1e9:.2f} GB on {"the CPU" if a.cpu else "the GPU"}", flush=True)
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
        (pack / "chat_template.jinja").read_text())
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                return self.send(200, {"object": "list", "data": [{"id": "bonsai-2.5-27b-mlx", "object": "model"}]})
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self.send(404, {"error": "not found"})
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            prompt = template.render(messages=req["messages"], tools=req.get("tools"),
                                     add_generation_prompt=True, enable_thinking=False)
            max_tokens = int(req.get("max_tokens") or 512)
            stream = bool(req.get("stream"))
            with lock:
                mx.reset_peak_memory()
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Connection", "close")
                    self.end_headers()

                def emit(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()

                text, last = "", None
                for r in stream_generate(model, processor, prompt, max_tokens=max_tokens, temperature=0.0,
                                         **({"prefill_step_size": a.prefill_step} if a.prefill_step else {})):
                    last = r
                    if r.text:
                        text += r.text
                        if stream:
                            emit({"object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {"content": r.text}}]})
                usage = {"prompt_tokens": last.prompt_tokens, "completion_tokens": last.generation_tokens,
                         "total_tokens": last.prompt_tokens + last.generation_tokens}
                print(f"prompt {last.prompt_tokens} tok at {last.prompt_tps:.1f} tok/s, "
                      f"{last.generation_tokens} tok at {last.generation_tps:.2f} tok/s, "
                      f"peak GPU memory {mx.get_peak_memory() / 1e9:.2f} GB", flush=True)
                if stream:
                    emit({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {},
                          "finish_reason": last.finish_reason or "stop"}], "usage": usage})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    content, calls = parse_tool_calls(text) if req.get("tools") else (text, [])
                    msg = {"role": "assistant", "content": content}
                    if calls:
                        msg["tool_calls"] = calls
                    self.send(200, {"object": "chat.completion", "usage": usage, "choices": [{"index": 0,
                              "message": msg, "finish_reason": "tool_calls" if calls else last.finish_reason or "stop"}]})

    print(f"serving on http://127.0.0.1:{a.port}/v1", flush=True)
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()  # one thread: MLX's default device is per thread


if __name__ == "__main__":
    main()
