//! OpenAI-compatible HTTP server (M3).
//!
//!   GET  /v1/models
//!   POST /v1/chat/completions   messages, max_tokens, temperature, top_p, seed, stream, enable_thinking
//!   POST /v1/completions        prompt, max_tokens, temperature, top_p, seed, stream
//!
//! One model, one KV cache: requests run one at a time (a mutex queues them).
//! Prefix cache: the tokens already in the KV cache are remembered, so a request that starts with
//! the same tokens (a growing chat, an agent loop re-sending a long system prompt) only prefills the new part.

use crate::model::Transformer;
use crate::qwen35::Qwen35;
use crate::sampler::Sampler;
use crate::text::Codec;
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// The two model families behind one interface.
pub enum Lm {
    Std(Transformer),
    /// Qwen3.5/3.8 hybrid from GGUF: recurrent (DeltaNet) layers cannot rewind, so the prefix cache
    /// only applies when the cached tokens are a strict prefix of the new prompt.
    Q35(Box<Qwen35>),
}

impl Lm {
    fn seq_len(&self) -> usize {
        match self {
            Lm::Std(t) => t.config.seq_len,
            Lm::Q35(m) => m.cfg.seq_len,
        }
    }
    fn prefill(&mut self, tokens: &[usize], start: usize) -> &mut [f32] {
        match self {
            Lm::Std(t) => t.prefill(tokens, start),
            Lm::Q35(m) => m.prefill(tokens, start),
        }
    }
    fn forward(&mut self, token: usize, pos: usize) -> &mut [f32] {
        match self {
            Lm::Std(t) => t.forward(token, pos),
            Lm::Q35(m) => m.forward(token, pos),
        }
    }
}

pub struct Engine {
    pub tf: Lm,
    pub codec: Codec,
    pub model_id: String,
    pub chat_template: bool, // Qwen-style <|im_start|> template (HF models)
    cached: Vec<usize>,      // tokens whose K/V currently sit in the cache, positions 0..len
    /// GGUF hybrid: recurrent state at the end of the last prompt (prompt tokens, state). A follow-up
    /// that starts with that prompt continues from there even if it re-renders the answer differently.
    snap: Option<(Vec<usize>, crate::qwen35::Snapshot)>,
    /// GGUF hybrid: prompt states saved on disk (several conversations / agent sessions)
    store: Option<StateStore>,
    /// prompt whose end state (self.snap) should be written to the store once the reply is out
    pending: Option<Vec<usize>>,
    im_start: Option<usize>,
    /// Sequence contexts for concurrent requests (GGUF hybrid): ctxs[live] is the one whose state,
    /// `cached`, `snap` and `pending` are in the model and in the fields above (its own entries are
    /// then empty placeholders); the others keep theirs. live == NONE: all parked (forward_multi).
    ctxs: Vec<Ctx>,
    live: usize,
    think_end: Option<usize>,
    clock: u64,
}

const NONE: usize = usize::MAX;

struct Ctx {
    st: crate::qwen35::SeqState,
    cached: Vec<usize>,
    snap: Option<(Vec<usize>, crate::qwen35::Snapshot)>,
    pending: Option<Vec<usize>>,
    busy: bool,
    used: u64,
}

impl Ctx {
    fn placeholder() -> Self {
        Ctx { st: crate::qwen35::SeqState::empty(), cached: Vec::new(), snap: None, pending: None, busy: false, used: 0 }
    }
}

/// Prompt states on disk, for prompts that are expensive to read again (agent sessions with long
/// system prompts and tool lists, several conversations). The recurrent (DeltaNet) layers cannot
/// rewind, so a state is only usable for a prompt that starts with exactly its tokens; states are
/// saved at the end of each long prompt and at two boundaries inside it (after the system message,
/// and before the last turn), so a new conversation with the same system prompt or a re-sent
/// prompt with a changed last message also continues from disk.
/// CPURUN_STATE=0 off, CPURUN_STATE_DIR (default ~/.cpurun27/state/<model>), CPURUN_STATE_SLOTS (8),
/// CPURUN_STATE_GB (8, disk), CPURUN_STATE_MIN (1024 tokens: shorter prompts are quick to read again).
struct StateStore {
    dir: std::path::PathBuf,
    slots: Vec<Slot>,
    max_slots: usize,
    max_bytes: u64,
    min_tokens: usize,
    clock: u64,
}

struct Slot {
    path: std::path::PathBuf,
    tokens: Vec<usize>,
    used: u64,
    bytes: u64,
}

fn env_num(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

impl StateStore {
    fn open(m: &Qwen35, model_id: &str) -> Option<Self> {
        if std::env::var("CPURUN_STATE").is_ok_and(|v| v == "0") {
            return None;
        }
        let dir = std::env::var("CPURUN_STATE_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| {
            std::path::PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".cpurun27/state").join(model_id)
        });
        std::fs::create_dir_all(&dir).ok()?;
        let mut slots = Vec::new();
        for e in std::fs::read_dir(&dir).ok()?.flatten() {
            let path = e.path();
            if path.extension().is_some_and(|x| x == "tmp") {
                let _ = std::fs::remove_file(&path); // a save cut short (server stopped mid-write)
                continue;
            }
            if path.extension().is_some_and(|x| x == "state") {
                match m.state_tokens(&path) {
                    Some(tokens) => {
                        let bytes = e.metadata().map(|m| m.len()).unwrap_or(0);
                        slots.push(Slot { path, tokens, used: 0, bytes });
                    }
                    None => {
                        let _ = std::fs::remove_file(&path); // other model build / settings
                    }
                }
            }
        }
        let st = StateStore {
            dir,
            slots,
            max_slots: env_num("CPURUN_STATE_SLOTS", 8).max(1) as usize,
            max_bytes: env_num("CPURUN_STATE_GB", 8) << 30,
            min_tokens: env_num("CPURUN_STATE_MIN", 1024) as usize,
            clock: 1,
        };
        eprintln!("prompt states: {} saved in {} (up to {}, {} GB; prompts of {}+ tokens)",
            st.slots.len(), st.dir.display(), st.max_slots, st.max_bytes >> 30, st.min_tokens);
        Some(st)
    }

    /// The longest saved state that `prompt` continues (strictly longer than the state).
    fn best(&self, prompt: &[usize]) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.tokens.len() < prompt.len() && prompt.starts_with(&s.tokens))
            .max_by_key(|(_, s)| s.tokens.len())
            .map(|(i, _)| i)
    }

    /// Longest prefix `prompt` shares with a saved state or with `live` (where it branches off).
    fn shared(&self, prompt: &[usize], live: &[usize]) -> usize {
        let common = |t: &[usize]| t.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        self.slots.iter().map(|s| common(&s.tokens)).chain(std::iter::once(common(live))).max().unwrap_or(0)
    }

    fn wants(&self, tokens: &[usize]) -> bool {
        tokens.len() >= self.min_tokens && !self.slots.iter().any(|s| s.tokens == tokens)
    }

    /// Write the state after `tokens` (live recurrent state, or the given snapshot) and drop the
    /// least recently used states over the limits.
    fn save(&mut self, m: &Qwen35, tokens: &[usize], snap: Option<&crate::qwen35::Snapshot>) {
        if !self.wants(tokens) {
            return;
        }
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        tokens.hash(&mut h);
        let path = self.dir.join(format!("{:016x}.state", h.finish()));
        let t = Instant::now();
        if let Err(e) = m.save_state(&path, tokens, snap) {
            eprintln!("prompt state: could not save ({e})");
            return;
        }
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        eprintln!("prompt state: saved {} tokens ({:.0} MB) in {:.2} s", tokens.len(), bytes as f64 / 1e6, t.elapsed().as_secs_f64());
        self.clock += 1;
        self.slots.push(Slot { path, tokens: tokens.to_vec(), used: self.clock, bytes });
        while self.slots.len() > 1
            && (self.slots.len() > self.max_slots || self.slots.iter().map(|s| s.bytes).sum::<u64>() > self.max_bytes)
        {
            let (i, _) = self.slots[..self.slots.len() - 1].iter().enumerate().min_by_key(|(_, s)| s.used).unwrap();
            let old = self.slots.remove(i);
            let _ = std::fs::remove_file(&old.path);
        }
    }
}

struct Params {
    max_tokens: usize,
    /// thinking on: after this many generated tokens without </think>, close the thought and make
    /// the model answer (Qwen's "thinking budget" recipe); None = no limit
    think_budget: Option<usize>,
    temperature: f32,
    top_p: f32,
    seed: u64,
}

struct Outcome {
    prompt_tokens: usize,
    reused: usize,
    completion_tokens: usize,
    finish_reason: &'static str,
    prefill_s: f64,
    decode_s: f64,
    /// speculative decoding: (accepted drafts, drafted, rounds)
    spec: Option<(usize, usize, usize, [usize; 5])>,
    /// measured RAM per part (qwen35 only)
    mem: Option<String>,
}

/// A prompt read by `Engine::begin`.
struct Begin {
    n: usize,
    reuse: usize,
    max_new: usize,
    prefill_s: f64,
    next: usize,
    spec: Option<crate::qwen35::SpecRun>,
    sampler: Sampler,
}

impl Engine {
    fn mem_report(&self) -> Option<String> {
        match &self.tf {
            Lm::Q35(m) => Some(m.mem_report()),
            _ => None,
        }
    }

    pub fn new(tf: Lm, codec: Codec, model_id: String, chat_template: bool) -> Self {
        let store = match &tf {
            Lm::Q35(m) => StateStore::open(m, &model_id),
            Lm::Std(_) => None,
        };
        let ims = codec.encode("<|im_start|>");
        let im_start = (ims.len() == 1).then(|| ims[0]);
        let te = codec.encode("</think>");
        let think_end = (te.len() == 1).then(|| te[0]);
        Self { tf, codec, model_id, chat_template, cached: Vec::new(), snap: None, store, pending: None, im_start, ctxs: vec![Ctx::placeholder()], live: 0, think_end, clock: 0 }
    }

    /// Write the end state of the last prompt to the disk store (call after the reply is sent).
    fn persist(&mut self) {
        let Some(tokens) = self.pending.take() else { return };
        // the K/V rows 0..n must still hold this prompt (nothing else ran in between)
        if !self.cached.starts_with(&tokens) {
            return;
        }
        if let (Some(store), Lm::Q35(m), Some((st, snap))) = (&mut self.store, &self.tf, &self.snap) {
            if *st == tokens {
                store.save(m, &tokens, Some(snap));
            }
        }
    }

    /// Read `prompt` into the live sequence (prefix cache, prompt states on disk, checkpoints) and
    /// get the first token: sampled, or (greedy, `allow_spec`, MTP head) a speculative run.
    fn begin(&mut self, prompt: &[usize], p: &Params, allow_spec: bool) -> Result<Begin, String> {
        let seq_len = self.tf.seq_len();
        let n = prompt.len();
        if n == 0 {
            return Err("empty prompt".into());
        }
        if n >= seq_len {
            return Err(format!("prompt is {n} tokens, context is {seq_len}"));
        }
        let max_new = p.max_tokens.min(seq_len - n);

        // prefix cache: reuse K/V for the longest common prefix (always recompute the last prompt token)
        let common = self.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let reuse = match &mut self.tf {
            Lm::Std(_) => common.min(n - 1),
            // recurrent state sits at the end of `cached`: continue from exactly there, or from the
            // snapshot taken at the end of the previous prompt, or start over
            Lm::Q35(m) => {
                let live = if common == self.cached.len() && common < n { common } else { 0 };
                let mem = match &self.snap {
                    Some((st, _)) if st.len() < n && prompt.starts_with(st) => st.len(),
                    _ => 0,
                };
                let disk = self.store.as_ref().and_then(|s| s.best(prompt).map(|i| (i, s.slots[i].tokens.len())));
                let mut reuse = live.max(mem);
                let mut from_disk = false;
                if let Some((i, dl)) = disk {
                    if dl > reuse {
                        let store = self.store.as_mut().unwrap();
                        let t = Instant::now();
                        match m.load_state(&store.slots[i].path) {
                            Ok(tokens) => {
                                eprintln!("prompt state: {} tokens read from disk in {:.2} s", tokens.len(), t.elapsed().as_secs_f64());
                                store.clock += 1;
                                store.slots[i].used = store.clock;
                                // the in-memory snapshot needs K/V rows that match its tokens
                                if self.snap.as_ref().is_some_and(|(st, _)| !tokens.starts_with(st)) {
                                    self.snap = None;
                                }
                                self.cached = tokens;
                                reuse = dl;
                                from_disk = true;
                            }
                            Err(e) => {
                                eprintln!("prompt state: could not read ({e})");
                                // the live cache may be half overwritten: start over
                                self.cached.clear();
                                self.snap = None;
                                m.reset();
                                reuse = 0;
                                from_disk = true;
                            }
                        }
                    }
                }
                if !from_disk && mem > live {
                    m.restore(&self.snap.as_ref().unwrap().1);
                }
                reuse
            }
        };
        let t0 = Instant::now();
        let mut sampler = Sampler::new(p.temperature, p.top_p, p.seed);
        // checkpoints inside a long prompt (GGUF hybrid with a state store): after the system
        // message, before the last turn, and where the prompt branches off a saved one (e.g. an
        // agent's system prompt with another working directory or date near its end: the shared
        // part is then read only once), written while reading the prompt
        let mut from = reuse;
        if let (Lm::Q35(m), Some(store), Some(ims)) = (&mut self.tf, &mut self.store, self.im_start) {
            let starts: Vec<usize> = prompt.iter().enumerate().filter(|(_, &t)| t == ims).map(|(i, _)| i).collect();
            let mut cps = Vec::new();
            let branch = store.shared(prompt, &self.cached);
            if branch >= from + 256 {
                cps.push(branch);
            }
            if starts.first() == Some(&0) && starts.len() >= 2 {
                cps.push(starts[1]); // end of the first (system) message
            }
            if starts.len() >= 2 {
                cps.push(starts[starts.len() - 2]); // start of the last user/tool turn
            }
            cps.sort_unstable();
            cps.dedup();
            for cp in cps {
                if cp > from && cp < n && store.wants(&prompt[..cp]) {
                    m.prefill(&prompt[from..cp], from);
                    self.cached.truncate(from);
                    self.cached.extend_from_slice(&prompt[from..cp]);
                    store.save(m, &prompt[..cp], None);
                    from = cp;
                }
            }
        }
        // speculative decoding with the MTP head: greedy requests only (temperature 0); output is
        // exactly the plain greedy output (CPURUN_SPEC=0 off)
        let spec_on = allow_spec
            && p.temperature == 0.0
            && !std::env::var("CPURUN_SPEC").is_ok_and(|v| v == "0")
            && matches!(&self.tf, Lm::Q35(m) if m.has_mtp());
        let mut spec = None;
        let next = if spec_on {
            let Lm::Q35(m) = &mut self.tf else { unreachable!() };
            spec = Some(m.spec_start(&prompt[from..], from, None, 512));
            0
        } else {
            sampler.sample(self.tf.prefill(&prompt[from..], from))
        };
        self.cached.truncate(reuse);
        self.cached.extend_from_slice(&prompt[reuse..]);
        if let Lm::Q35(m) = &self.tf {
            self.snap = Some((prompt.to_vec(), m.snapshot()));
            if self.store.as_ref().is_some_and(|s| s.wants(prompt)) {
                self.pending = Some(prompt.to_vec());
            }
        }
        let prefill_s = t0.elapsed().as_secs_f64();
        Ok(Begin { n, reuse, max_new, prefill_s, next, spec, sampler })
    }

    /// Qwen3.5/3.8 chat template (the one in the Bonsai GGUF), incl. tools, tool results, reasoning
    /// effort and past reasoning: re-implemented line by line from the Jinja source.
    pub fn chat_prompt_q35(messages: &[Value], thinking: bool, tools: &[Value], effort: &str) -> Result<String, String> {
        let text_of = |c: &Value| -> Result<String, String> {
            Ok(match c {
                Value::String(t) => t.clone(),
                Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
                Value::Null => String::new(),
                _ => return Err("unsupported message content".into()),
            }
            .trim()
            .to_string())
        };
        let ri = match (thinking, effort) {
            (true, "xhigh") => "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
            (true, "low") => "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
            _ => "", // medium: the template adds no instruction
        };
        let first_system = messages.first().filter(|m| m["role"] == "system").map(|m| text_of(&m["content"])).transpose()?;
        let mut s = String::new();
        if !tools.is_empty() {
            s += "<|im_start|>system\n";
            if !ri.is_empty() {
                s += ri;
                s += "\n\n";
            }
            s += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for t in tools {
                s += "\n";
                s += &py_json(t);
            }
            s += "\n</tools>";
            s += "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
            if let Some(c) = &first_system {
                if !c.is_empty() {
                    s += "\n\n";
                    s += c;
                }
            }
            s += "<|im_end|>\n";
        } else if let Some(c) = &first_system {
            if !c.is_empty() {
                s += &format!("<|im_start|>system\n{}{c}<|im_end|>\n", if ri.is_empty() { String::new() } else { format!("{ri}\n\n") });
            } else if !ri.is_empty() {
                s += &format!("<|im_start|>system\n{ri}<|im_end|>\n");
            }
        } else if !ri.is_empty() {
            s += &format!("<|im_start|>system\n{ri}<|im_end|>\n");
        }
        for (i, m) in messages.iter().enumerate() {
            let role = m["role"].as_str().ok_or("message without role")?;
            let content = text_of(&m["content"])?;
            match role {
                "system" => {
                    if i != 0 {
                        return Err("System message must be at the beginning.".into());
                    }
                }
                "user" => s += &format!("<|im_start|>user\n{content}<|im_end|>\n"),
                "assistant" => {
                    let reasoning = m["reasoning_content"].as_str().unwrap_or("").trim();
                    s += &format!("<|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{content}");
                    if let Some(calls) = m["tool_calls"].as_array() {
                        for (k, tc) in calls.iter().enumerate() {
                            let f = if tc["function"].is_object() { &tc["function"] } else { tc };
                            let name = f["name"].as_str().unwrap_or("");
                            s += &if k == 0 {
                                if content.is_empty() { format!("<tool_call>\n<function={name}>\n") } else { format!("\n\n<tool_call>\n<function={name}>\n") }
                            } else {
                                format!("\n<tool_call>\n<function={name}>\n")
                            };
                            // OpenAI sends arguments as a JSON string
                            let args: Value = match &f["arguments"] {
                                Value::String(t) => serde_json::from_str(t).unwrap_or(Value::Null),
                                v => v.clone(),
                            };
                            if let Some(obj) = args.as_object() {
                                for (an, av) in obj {
                                    let v = match av {
                                        Value::String(t) => t.clone(),
                                        v => v.to_string(),
                                    };
                                    s += &format!("<parameter={an}>\n{v}\n</parameter>\n");
                                }
                            }
                            s += "</function>\n</tool_call>";
                        }
                    }
                    s += "<|im_end|>\n";
                }
                "tool" => {
                    if i == 0 || messages[i - 1]["role"] != "tool" {
                        s += "<|im_start|>user";
                    }
                    s += &format!("\n<tool_response>\n{content}\n</tool_response>");
                    if i + 1 == messages.len() || messages[i + 1]["role"] != "tool" {
                        s += "<|im_end|>\n";
                    }
                }
                r => return Err(format!("Unexpected message role {r}.")),
            }
        }
        s += "<|im_start|>assistant\n";
        s += if thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" };
        Ok(s)
    }

    /// Qwen chat template. With thinking off, an empty think block is pre-filled, as Qwen3's own template does.
    fn chat_prompt(&self, messages: &[Value], thinking: bool) -> Result<String, String> {
        let mut s = String::new();
        for m in messages {
            let role = m["role"].as_str().ok_or("message without role")?;
            let content = match &m["content"] {
                Value::String(t) => t.clone(),
                // OpenAI content parts: keep the text parts
                Value::Array(parts) => parts.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join(""),
                Value::Null => String::new(),
                _ => return Err("unsupported message content".into()),
            };
            // past answers were generated after an empty think block: render them the same way, so a
            // follow-up prompt extends the cached tokens exactly
            let content = if role == "assistant" && !thinking && !content.contains("<think>") {
                format!("<think>\n\n</think>\n\n{content}")
            } else {
                content
            };
            s += &format!("<|im_start|>{role}\n{content}<|im_end|>\n");
        }
        s += "<|im_start|>assistant\n";
        if !thinking {
            s += "<think>\n\n</think>\n\n";
        }
        Ok(s)
    }
}

type Shared = Arc<Srv>;

// ---------------------------------------------------------------- concurrent requests

/// Requests served at once (CPURUN_PARALLEL, default 4; GGUF hybrid models only). While several run,
/// each step reads the weights once for all of them (Qwen35::forward_multi, exactly the logits of
/// each one alone): on the Mac M6, 27B gives ~29 tok/s in total for 4 requests instead of 14 for
/// one. A request running alone keeps speculative decoding. 1 = one at a time, queued.
fn parallel() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| (env_num("CPURUN_PARALLEL", 4) as usize).max(1))
}

enum Ev {
    Text(String),
    Done(Result<Outcome, String>),
}

struct NewJob {
    prompt: Vec<usize>,
    p: Params,
    tx: std::sync::mpsc::Sender<Ev>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

/// A request being answered.
struct Job {
    ctx: usize,
    tx: std::sync::mpsc::Sender<Ev>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    n: usize,
    reuse: usize,
    max_new: usize,
    prefill_s: f64,
    t1: Instant,
    /// token to emit next (and then feed at `pos`)
    next: usize,
    pos: usize,
    produced: usize,
    sampler: Sampler,
    det: crate::text::Detok,
    budget: Option<usize>,
    thinking: bool,
    forced: std::collections::VecDeque<usize>,
    spec: Option<crate::qwen35::SpecRun>,
    spec_stats: Option<(usize, usize, usize, [usize; 5])>,
    /// greedy with an MTP head: speculate whenever this request runs alone
    spec_ok: bool,
    finish: Option<&'static str>,
}

impl Engine {
    /// Make context `i` the live one (parking the live one first, if any).
    fn switch(&mut self, i: usize) {
        if i == self.live {
            return;
        }
        self.park();
        let Lm::Q35(m) = &mut self.tf else { return };
        let c = &mut self.ctxs[i];
        m.swap_state(&mut c.st);
        std::mem::swap(&mut self.cached, &mut c.cached);
        std::mem::swap(&mut self.snap, &mut c.snap);
        std::mem::swap(&mut self.pending, &mut c.pending);
        self.live = i;
    }

    /// Move the live context's state back into its entry: no sequence is live.
    fn park(&mut self) {
        if self.live == NONE {
            return;
        }
        let Lm::Q35(m) = &mut self.tf else { return };
        let c = &mut self.ctxs[self.live];
        m.swap_state(&mut c.st);
        std::mem::swap(&mut self.cached, &mut c.cached);
        std::mem::swap(&mut self.snap, &mut c.snap);
        std::mem::swap(&mut self.pending, &mut c.pending);
        self.live = NONE;
    }

    /// Context for a new prompt: an idle one it continues from, else a new one (up to
    /// `parallel()`), else the least recently used idle one.
    fn pick_ctx(&mut self, prompt: &[usize]) -> usize {
        let n = prompt.len();
        let score = |cached: &[usize], snap: &Option<(Vec<usize>, crate::qwen35::Snapshot)>| {
            let live = if cached.len() < n && prompt.starts_with(cached) { cached.len() } else { 0 };
            let mem = match snap {
                Some((st, _)) if st.len() < n && prompt.starts_with(st) => st.len(),
                _ => 0,
            };
            live.max(mem)
        };
        let mut best: Option<(usize, usize, u64)> = None; // (score, ctx, used)
        for (i, c) in self.ctxs.iter().enumerate() {
            if c.busy {
                continue;
            }
            let sc = if i == self.live { score(&self.cached, &self.snap) } else { score(&c.cached, &c.snap) };
            if best.is_none_or(|(bs, _, bu)| sc > bs || (sc == bs && c.used < bu)) {
                best = Some((sc, i, c.used));
            }
        }
        match best {
            Some((sc, i, _)) if sc > 0 => i,
            _ if self.ctxs.len() < parallel() && matches!(self.tf, Lm::Q35(_)) => {
                let Lm::Q35(m) = &self.tf else { unreachable!() };
                let mut c = Ctx::placeholder();
                c.st = m.new_state();
                self.ctxs.push(c);
                self.ctxs.len() - 1
            }
            Some((_, i, _)) => i,
            None => unreachable!("no idle context"),
        }
    }

    /// Read a new request's prompt; `alone`: nothing else running or waiting (speculation allowed).
    fn admit(&mut self, nj: NewJob, alone: bool) -> Option<Job> {
        let ctx = self.pick_ctx(&nj.prompt);
        self.switch(ctx);
        self.clock += 1;
        self.ctxs[ctx].used = self.clock;
        match self.begin(&nj.prompt, &nj.p, alone) {
            Err(e) => {
                let _ = nj.tx.send(Ev::Done(Err(e)));
                None
            }
            Ok(b) => {
                self.ctxs[ctx].busy = true;
                let spec_ok = nj.p.temperature == 0.0
                    && !std::env::var("CPURUN_SPEC").is_ok_and(|v| v == "0")
                    && matches!(&self.tf, Lm::Q35(m) if m.has_mtp());
                let budget = nj.p.think_budget;
                Some(Job {
                    ctx,
                    det: self.codec.detok(nj.prompt[b.n - 1]),
                    tx: nj.tx,
                    cancel: nj.cancel,
                    n: b.n,
                    reuse: b.reuse,
                    max_new: b.max_new,
                    prefill_s: b.prefill_s,
                    t1: Instant::now(),
                    next: b.next,
                    pos: b.n,
                    produced: 0,
                    sampler: b.sampler,
                    budget,
                    thinking: budget.is_some() && self.think_end.is_some(),
                    forced: Default::default(),
                    spec: b.spec,
                    spec_stats: None,
                    spec_ok,
                    finish: None,
                })
            }
        }
    }

    /// Hand one generated token to the client. false: the request is finished (`finish` set).
    fn emit_token(&self, j: &mut Job, t: usize) -> bool {
        if Some(t) == self.think_end {
            j.thinking = false;
        }
        if self.codec.is_stop(t) {
            j.finish = Some("stop");
            return false;
        }
        let piece = self.codec.piece(&mut j.det, t);
        j.produced += 1;
        if !piece.is_empty()
            && (j.cancel.load(std::sync::atomic::Ordering::Relaxed) || j.tx.send(Ev::Text(String::from_utf8_lossy(&piece).into_owned())).is_err())
        {
            j.finish = Some("cancelled");
            return false;
        }
        true
    }

    /// Emit `j.next` (after the thinking budget); true if it is then to be fed at `j.pos`.
    fn emit(&self, j: &mut Job) -> bool {
        if j.thinking && j.forced.is_empty() && j.produced >= j.budget.unwrap_or(usize::MAX) {
            j.forced = self.codec.encode("\n\nConsidering the limited time, I have to give the answer based on my thinking so far.\n</think>\n\n").into();
        }
        if let Some(t) = j.forced.pop_front() {
            j.next = t;
        }
        if !self.emit_token(j, j.next) {
            return false;
        }
        if j.produced == j.max_new || j.pos >= self.tf.seq_len() {
            j.finish = Some("length");
            return false;
        }
        true
    }

    /// Stop speculating (another request shares the model now): continue token by token.
    fn unspec(&mut self, j: &mut Job) {
        if let Some(r) = j.spec.take() {
            let (a, d, n, mut k) = j.spec_stats.unwrap_or_default();
            for (x, y) in k.iter_mut().zip(r.stats.by_k) {
                *x += y;
            }
            j.spec_stats = Some((a + r.stats.accepted, d + r.stats.drafted, n + r.stats.rounds, k));
            (j.next, j.pos) = r.next();
        }
    }

    /// One step of the only running request (live): a speculative round or one token.
    fn step_one(&mut self, j: &mut Job, others_waiting: bool) {
        self.switch(j.ctx);
        if j.spec.is_some() {
            let seq_len = self.tf.seq_len();
            let budget = j.budget.unwrap_or(usize::MAX);
            let r = j.spec.as_ref().unwrap();
            if others_waiting || (j.thinking && j.produced >= budget) || r.next().1 + 8 >= seq_len {
                self.unspec(j);
            } else {
                // while thinking, a round must not run past the budget
                let kmax = if j.thinking { budget - j.produced - 1 } else { usize::MAX };
                let Lm::Q35(m) = &mut self.tf else { unreachable!() };
                let toks = m.spec_round_max(j.spec.as_mut().unwrap(), kmax);
                self.cached.extend_from_slice(&toks);
                for t in toks {
                    if !self.emit_token(j, t) {
                        break;
                    }
                    if j.produced == j.max_new {
                        j.finish = Some("length");
                        break;
                    }
                }
                if j.finish.is_some() {
                    self.unspec(j);
                }
                return;
            }
        }
        if !self.emit(j) {
            return;
        }
        // alone again after running with others: speculate from here on (feeding j.next)
        if j.spec_ok && !others_waiting && !j.thinking && j.forced.is_empty() && j.pos + 8 < self.tf.seq_len() {
            let Lm::Q35(m) = &mut self.tf else { unreachable!() };
            j.spec = Some(m.spec_start(&[j.next], j.pos, None, 512));
            self.cached.push(j.next);
            j.pos += 1;
            return;
        }
        let logits = self.tf.forward(j.next, j.pos);
        let next = if j.forced.is_empty() { j.sampler.sample(logits) } else { 0 };
        self.cached.push(j.next);
        j.pos += 1;
        j.next = next;
    }

    /// One token for each running request, all in one pass over the weights.
    fn step_multi(&mut self, jobs: &mut [Job]) {
        let go: Vec<bool> = jobs.iter_mut().map(|j| self.emit(j)).collect();
        let mut idx: Vec<usize> = (0..jobs.len()).filter(|&k| go[k]).collect();
        if idx.is_empty() {
            return;
        }
        idx.sort_by_key(|&k| jobs[k].ctx);
        self.park();
        let tokens: Vec<usize> = idx.iter().map(|&k| jobs[k].next).collect();
        let pos: Vec<usize> = idx.iter().map(|&k| jobs[k].pos).collect();
        let want: Vec<usize> = idx.iter().map(|&k| jobs[k].ctx).collect();
        let Engine { tf, ctxs, .. } = self;
        let Lm::Q35(m) = tf else { unreachable!() };
        let mut states: Vec<&mut crate::qwen35::SeqState> =
            ctxs.iter_mut().enumerate().filter(|(i, _)| want.contains(i)).map(|(_, c)| &mut c.st).collect();
        m.forward_multi(&tokens, &pos, &mut states);
        let v = m.cfg.vocab;
        let logits = m.batch_logits();
        for (r, &k) in idx.iter().enumerate() {
            let j = &mut jobs[k];
            ctxs[j.ctx].cached.push(j.next);
            j.pos += 1;
            j.next = if j.forced.is_empty() {
                let mut row = logits[r * v..(r + 1) * v].to_vec();
                j.sampler.sample(&mut row)
            } else {
                0
            };
        }
    }

    /// Report a finished request, then save its prompt state (if wanted) and free its context.
    fn finish(&mut self, j: Job) {
        self.switch(j.ctx);
        let o = Outcome {
            prompt_tokens: j.n,
            reused: j.reuse,
            completion_tokens: j.produced,
            finish_reason: j.finish.unwrap_or("length"),
            prefill_s: j.prefill_s,
            decode_s: j.t1.elapsed().as_secs_f64(),
            spec: j.spec_stats,
            mem: self.mem_report(),
        };
        let _ = j.tx.send(Ev::Done(Ok(o)));
        self.persist();
        self.ctxs[j.ctx].busy = false;
    }
}

/// The model's thread: admits requests (reading each prompt), then steps all running ones together.
fn scheduler(eng: Arc<Mutex<Engine>>, rx: std::sync::mpsc::Receiver<NewJob>) {
    let maxp = if matches!(eng.lock().unwrap().tf, Lm::Q35(_)) { parallel() } else { 1 };
    let mut queue: std::collections::VecDeque<NewJob> = Default::default();
    let mut active: Vec<Job> = Vec::new();
    loop {
        if active.is_empty() && queue.is_empty() {
            match rx.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => return,
            }
        }
        while let Ok(j) = rx.try_recv() {
            queue.push_back(j);
        }
        // requests whose client left while queued
        queue.retain(|j| !j.cancel.load(std::sync::atomic::Ordering::Relaxed));
        let mut eng = eng.lock().unwrap();
        if active.len() < maxp {
            if let Some(nj) = queue.pop_front() {
                for j in active.iter_mut() {
                    eng.unspec(j);
                }
                let alone = active.is_empty() && queue.is_empty();
                if let Some(j) = eng.admit(nj, alone) {
                    active.push(j);
                }
            }
        }
        match active.len() {
            0 => {}
            1 => {
                let waiting = !queue.is_empty() && maxp > 1;
                eng.step_one(&mut active[0], waiting)
            }
            _ => eng.step_multi(&mut active),
        }
        let mut i = 0;
        while i < active.len() {
            if active[i].finish.is_some() {
                let j = active.swap_remove(i);
                eng.finish(j);
            } else {
                i += 1;
            }
        }
    }
}

/// What the HTTP handlers share: the engine (tokenizer, model id) and the scheduler's queue.
pub struct Srv {
    eng: Arc<Mutex<Engine>>,
    jobs: std::sync::mpsc::Sender<NewJob>,
}

impl Srv {
    /// Queue a request and pass its text to `on_text` as it comes (false: the client is gone).
    fn generate(&self, prompt: Vec<usize>, p: Params, mut on_text: impl FnMut(&str) -> bool) -> Result<Outcome, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.jobs.send(NewJob { prompt, p, tx, cancel: cancel.clone() }).map_err(|_| "server stopped".to_string())?;
        let mut gone = false;
        for ev in rx {
            match ev {
                Ev::Text(t) => {
                    if !gone && !on_text(&t) {
                        gone = true;
                        cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Ev::Done(r) => return r,
            }
        }
        Err("server stopped".into())
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({"error": {"message": msg.into(), "type": "invalid_request_error"}}))).into_response()
}

/// Template reasoning effort: xhigh | medium | low (OpenAI names high/minimal map onto them).
/// Default medium: the template's own default (xhigh) makes this 27B think for thousands of tokens,
/// which is minutes on a CPU.
fn effort(body: &Value) -> String {
    let e = body["reasoning_effort"].as_str().or(body["chat_template_kwargs"]["reasoning_effort"].as_str()).unwrap_or("medium");
    match e {
        "xhigh" | "high" => "xhigh",
        "low" | "minimal" => "low",
        _ => "medium",
    }
    .to_string()
}

fn params(body: &Value) -> Params {
    Params {
        think_budget: None,
        max_tokens: body["max_tokens"].as_u64().or(body["max_completion_tokens"].as_u64()).unwrap_or(512) as usize,
        temperature: body["temperature"].as_f64().unwrap_or(0.7) as f32,
        top_p: body["top_p"].as_f64().unwrap_or(0.9) as f32,
        seed: body["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64),
    }
}

pub async fn serve(engine: Engine, host: &str, port: u16) {
    let model_id = engine.model_id.clone();
    let eng = Arc::new(Mutex::new(engine));
    let (jobs, rx) = std::sync::mpsc::channel();
    {
        let eng = eng.clone();
        std::thread::spawn(move || scheduler(eng, rx));
    }
    let state: Shared = Arc::new(Srv { eng, jobs });
    let app = Router::new()
        .route("/", get(|| async { axum::response::Html(include_str!("chat.html")) }))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .with_state(state);
    let addr = format!("{host}:{port}");
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap_or_else(|e| {
        eprintln!("cannot listen on {addr}: {e}");
        std::process::exit(1)
    });
    eprintln!("serving {model_id} on http://{addr}/v1  (OpenAI-compatible; Ctrl-C to stop)");
    eprintln!("chat in the browser: http://{addr}/");
    axum::serve(listener, app).await.unwrap();
}

async fn models(State(st): State<Shared>) -> Json<Value> {
    let id = st.eng.lock().unwrap().model_id.clone();
    Json(json!({"object": "list", "data": [{"id": id, "object": "model", "created": now(), "owned_by": "cpurun27"}]}))
}

async fn chat(State(st): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(messages) = body["messages"].as_array().cloned() else {
        return error(StatusCode::BAD_REQUEST, "messages is required");
    };
    let thinking = body["enable_thinking"]
        .as_bool()
        .or(body["chat_template_kwargs"]["enable_thinking"].as_bool())
        .unwrap_or(false);
    let prompt = {
        let eng = st.eng.lock().unwrap();
        if !eng.chat_template {
            return error(StatusCode::BAD_REQUEST, "this model has no chat template; use /v1/completions");
        }
        let text = if matches!(eng.tf, Lm::Q35(_)) {
            Engine::chat_prompt_q35(&messages, thinking, body["tools"].as_array().map(|v| v.as_slice()).unwrap_or(&[]), &effort(&body))
        } else {
            eng.chat_prompt(&messages, thinking)
        };
        match text {
            Ok(text) => eng.codec.encode(&text),
            Err(e) => return error(StatusCode::BAD_REQUEST, e),
        }
    };
    let mode = Reply { thinking, tools: body["tools"].as_array().is_some_and(|t| !t.is_empty()) };
    let mut prm = params(&body);
    if thinking {
        // default 2048 thinking tokens (on CPU ~2.5 min); 0 = no limit
        let b = body["thinking_budget"].as_u64().or(body["chat_template_kwargs"]["thinking_budget"].as_u64()).unwrap_or(2048) as usize;
        prm.think_budget = (b > 0).then_some(b);
    }
    run(st, prompt, prm, body["stream"].as_bool().unwrap_or(false), true, mode).await
}

async fn completions(State(st): State<Shared>, Json(body): Json<Value>) -> Response {
    let Some(text) = body["prompt"].as_str().map(str::to_string) else {
        return error(StatusCode::BAD_REQUEST, "prompt (a string) is required");
    };
    let prompt = st.eng.lock().unwrap().codec.encode(&text);
    run(st, prompt, params(&body), body["stream"].as_bool().unwrap_or(false), false, Reply::default()).await
}

/// JSON as Python's json.dumps writes it (", " and ": " separators, key order kept), which is what
/// the Jinja `tojson` in HF templates produces; the model saw tools in this form in training.
fn py_json(v: &Value) -> String {
    match v {
        Value::Array(a) => format!("[{}]", a.iter().map(py_json).collect::<Vec<_>>().join(", ")),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter().map(|(k, v)| format!("{}: {}", Value::String(k.clone()), py_json(v))).collect::<Vec<_>>().join(", ")
        ),
        v => v.to_string(),
    }
}

/// How to shape a chat reply: split off the reasoning (thinking on: the prompt ends inside <think>),
/// and parse <tool_call> blocks into OpenAI tool_calls.
#[derive(Default, Clone, Copy)]
struct Reply {
    thinking: bool,
    tools: bool,
}

/// (reasoning, content, tool_calls) from the raw generated text.
fn split_reply(text: &str, r: Reply) -> (Option<String>, String, Vec<Value>) {
    let (reasoning, rest) = if r.thinking {
        match text.find("</think>") {
            Some(i) => (Some(text[..i].trim().to_string()), text[i + 8..].to_string()),
            None => (Some(text.trim().to_string()), String::new()), // ran out of tokens while thinking
        }
    } else {
        (None, text.to_string())
    };
    let mut calls = Vec::new();
    let mut content = rest.clone();
    if r.tools {
        if let Some(first) = rest.find("<tool_call>") {
            content = rest[..first].to_string();
            for (k, blk) in rest[first..].split("<tool_call>").skip(1).enumerate() {
                let blk = blk.split("</tool_call>").next().unwrap_or("");
                let Some(fs) = blk.find("<function=") else { continue };
                let name = blk[fs + 10..].split('>').next().unwrap_or("").trim().to_string();
                let mut args = serde_json::Map::new();
                for p in blk.split("<parameter=").skip(1) {
                    let (pn, pv) = p.split_once('>').unwrap_or((p, ""));
                    let pv = pv.split("</parameter>").next().unwrap_or("");
                    let pv = pv.strip_prefix('\n').unwrap_or(pv);
                    let pv = pv.strip_suffix('\n').unwrap_or(pv);
                    // numbers, booleans, objects come back as JSON; anything else is a string
                    let v = serde_json::from_str::<Value>(pv).ok().filter(|v| !v.is_string()).unwrap_or(Value::String(pv.to_string()));
                    args.insert(pn.trim().to_string(), v);
                }
                calls.push(json!({"id": format!("call_{k}_{:x}", now()), "type": "function",
                    "function": {"name": name, "arguments": Value::Object(args).to_string()}}));
            }
        }
    }
    (reasoning, content.trim().to_string(), calls)
}

/// Run one generation on a blocking thread; stream it as SSE or return one JSON body.
async fn run(st: Shared, prompt: Vec<usize>, p: Params, stream: bool, chat: bool, mode: Reply) -> Response {
    let id = format!("{}-{:x}", if chat { "chatcmpl" } else { "cmpl" }, SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos());
    let model = st.eng.lock().unwrap().model_id.clone();
    let created = now();
    let object = if chat { "chat.completion" } else { "text_completion" };

    // one JSON payload per piece of text; delta (stream) vs whole message (non-stream) differ only in shape
    let chunk = {
        let (id, model) = (id.clone(), model.clone());
        move |text: Option<&str>, finish: Option<&str>| -> Value {
            let choice = if chat {
                let mut delta = json!({});
                if let Some(t) = text {
                    delta = json!({"role": "assistant", "content": t});
                }
                json!({"index": 0, "delta": delta, "finish_reason": finish})
            } else {
                json!({"index": 0, "text": text.unwrap_or(""), "finish_reason": finish})
            };
            json!({"id": id, "object": if chat { "chat.completion.chunk" } else { "text_completion" },
                   "created": created, "model": model, "choices": [choice]})
        }
    };

    if stream {
        let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
        tokio::task::spawn_blocking(move || {
            let send = |v: Value| tx.blocking_send(format!("data: {v}\n\n")).is_ok();
            // thinking: reasoning goes out as delta.reasoning_content until </think>; with tools the
            // reply is buffered and sent at the end (tool calls need the whole text)
            let mut all = String::new();
            let mut sent = 0; // bytes of `all` already sent
            let mut in_think = chat && mode.thinking;
            let mut lead = in_think; // content not started yet after reasoning
            let res = st.generate(prompt, p, |t| {
                all.push_str(t);
                if mode.tools && chat {
                    return true;
                }
                if in_think {
                    if let Some(i) = all.find("</think>") {
                        let r = &all[sent..i];
                        let ok = r.is_empty() || send(reasoning_chunk(&chunk, r));
                        in_think = false;
                        sent = i + 8;
                        // skip the blank line after </think>
                        while all[sent..].starts_with('\n') {
                            sent += 1;
                        }
                        return ok;
                    }
                    // hold back a possible partial "</think>"
                    let mut safe = all.len().saturating_sub(8).max(sent);
                    while !all.is_char_boundary(safe) {
                        safe -= 1;
                    }
                    if safe > sent {
                        let ok = send(reasoning_chunk(&chunk, &all[sent..safe]));
                        sent = safe;
                        return ok;
                    }
                    return true;
                }
                if lead {
                    // the blank line after </think> may arrive in later tokens: drop it
                    while all[sent..].starts_with('\n') {
                        sent += 1;
                    }
                    lead = sent == all.len();
                }
                let piece = &all[sent..];
                if piece.is_empty() {
                    return true;
                }
                let ok = send(chunk(Some(piece), None));
                sent = all.len();
                ok
            });
            match res {
                Ok(o) => {
                    log(&o);
                    let mut finish = o.finish_reason;
                    if mode.tools && chat {
                        let (reasoning, content, calls) = split_reply(&all, mode);
                        if let Some(r) = reasoning.filter(|r| !r.is_empty()) {
                            send(reasoning_chunk(&chunk, &r));
                        }
                        if !content.is_empty() {
                            send(chunk(Some(&content), None));
                        }
                        if !calls.is_empty() {
                            let mut c = chunk(None, None);
                            let tc: Vec<Value> = calls.iter().enumerate().map(|(i, v)| { let mut v = v.clone(); v["index"] = json!(i); v }).collect();
                            c["choices"][0]["delta"] = json!({"role": "assistant", "tool_calls": tc});
                            send(c);
                            finish = "tool_calls";
                        }
                    }
                    let mut last = chunk(None, Some(finish));
                    last["usage"] = usage(&o);
                    send(last);
                }
                Err(e) => {
                    send(json!({"error": {"message": e}}));
                }
            }
            let _ = tx.blocking_send("data: [DONE]\n\n".to_string());
            drop(tx);
        });
        let body = Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok::<_, std::convert::Infallible>));
        return Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(body)
            .unwrap();
    }

    let res = tokio::task::spawn_blocking(move || {
        let mut text = String::new();
        st.generate(prompt, p, |t| {
            text.push_str(t);
            true
        })
        .map(|o| (o, text))
    })
    .await
    .unwrap();
    match res {
        Ok((o, text)) => {
            log(&o);
            let choice = if chat {
                let (reasoning, content, calls) = split_reply(&text, mode);
                let mut msg = json!({"role": "assistant", "content": content});
                if let Some(r) = reasoning {
                    msg["reasoning_content"] = json!(r);
                }
                let mut finish = o.finish_reason;
                if !calls.is_empty() {
                    msg["tool_calls"] = json!(calls);
                    finish = "tool_calls";
                }
                json!({"index": 0, "message": msg, "finish_reason": finish})
            } else {
                json!({"index": 0, "text": text, "finish_reason": o.finish_reason})
            };
            Json(json!({"id": id, "object": object, "created": created, "model": model,
                        "choices": [choice], "usage": usage(&o)}))
            .into_response()
        }
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

fn reasoning_chunk(chunk: &impl Fn(Option<&str>, Option<&str>) -> Value, r: &str) -> Value {
    let mut c = chunk(None, None);
    c["choices"][0]["delta"] = json!({"role": "assistant", "reasoning_content": r});
    c
}

fn usage(o: &Outcome) -> Value {
    json!({"prompt_tokens": o.prompt_tokens, "completion_tokens": o.completion_tokens,
           "total_tokens": o.prompt_tokens + o.completion_tokens,
           "prompt_tokens_details": {"cached_tokens": o.reused}})
}

fn log(o: &Outcome) {
    let new = o.prompt_tokens - o.reused;
    eprintln!(
        "request: prompt {} tok ({} reused from cache, {} prefilled at {:.0} tok/s) | {} generated at {:.1} tok/s | {}",
        o.prompt_tokens,
        o.reused,
        new,
        new as f64 / o.prefill_s.max(1e-9),
        o.completion_tokens,
        o.completion_tokens.saturating_sub(1) as f64 / o.decode_s.max(1e-9),
        o.finish_reason
    );
    if let Some((acc, dr, rounds, by_k)) = o.spec {
        eprintln!("         MTP speculation: {:.0}% of drafts accepted, {:.2} drafts and {:.2} tokens per round (rounds with k=1..4: {:?})",
            100.0 * acc as f64 / dr.max(1) as f64, dr as f64 / rounds.max(1) as f64, (acc + rounds) as f64 / rounds.max(1) as f64, &by_k[1..]);
    }
    if let Some(m) = &o.mem {
        eprintln!("         {m}");
    }
}

use tokio_stream::StreamExt as _;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_parsing() {
        let r = Reply { thinking: true, tools: true };
        let text = "The user wants weather.\n</think>\n\nLet me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nBangkok\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let (reason, content, calls) = split_reply(text, r);
        assert_eq!(reason.as_deref(), Some("The user wants weather."));
        assert_eq!(content, "Let me check.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        let args: Value = serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args, json!({"city": "Bangkok", "days": 3}));
        let (reason, content, calls) = split_reply("Hello there.", Reply::default());
        assert!(reason.is_none() && calls.is_empty());
        assert_eq!(content, "Hello there.");
    }
}
