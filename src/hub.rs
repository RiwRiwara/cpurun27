//! Model names for the short commands (`cpurun27 serve 27b`, `run`, `pull`, `models`): which
//! Bonsai GGUF each name is, where it is kept (~/.cpurun27/models or CPURUN_MODELS) and how to fetch
//! it from Hugging Face (curl or wget, resumable, checked against the sha256 Hugging Face publishes).

use std::path::PathBuf;
use std::process::Command;

pub struct Model {
    pub name: &'static str,
    pub repo: &'static str,
    pub file: &'static str,
    /// download size and RAM in use while serving (README "Models"), GB
    pub file_gb: f32,
    pub ram_gb: f32,
    pub about: &'static str,
}

pub const MODELS: &[Model] = &[
    Model { name: "27b", repo: "prism-ml/Ternary-Bonsai-2.5-27B-GGUF", file: "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", file_gb: 6.2, ram_gb: 7.5, about: "Ternary Bonsai 2.5 27B: best answers" },
    Model { name: "27b-1bit", repo: "prism-ml/Bonsai-27B-gguf", file: "Bonsai-27B-Q1_0.gguf", file_gb: 3.8, ram_gb: 4.3, about: "1-bit Bonsai 27B: 27B in the least RAM" },
    Model { name: "9b", repo: "prism-ml/Ternary-Bonsai-2-9B-gguf", file: "Ternary-Bonsai-2-9B-PTQ1_0.gguf", file_gb: 2.0, ram_gb: 2.5, about: "Ternary Bonsai 2 9B: fast" },
    Model { name: "4b", repo: "prism-ml/Ternary-Bonsai-2-4B-gguf", file: "Ternary-Bonsai-2-4B-PTQ1_0.gguf", file_gb: 0.95, ram_gb: 1.5, about: "Ternary Bonsai 2 4B" },
    Model { name: "2b", repo: "prism-ml/Ternary-Bonsai-2-2B-gguf", file: "Ternary-Bonsai-2-2B-PTQ1_0.gguf", file_gb: 0.43, ram_gb: 0.8, about: "Ternary Bonsai 2 2B: smallest, for a quick try" },
];

pub fn find(name: &str) -> Option<&'static Model> {
    let n = name.to_ascii_lowercase();
    let n = match n.as_str() {
        "bonsai" | "bonsai-27b" | "27b-ternary" | "bonsai-2.5-27b" => "27b",
        "1bit" | "27b-1" | "bonsai-27b-1bit" => "27b-1bit",
        "bonsai-9b" => "9b",
        "bonsai-4b" => "4b",
        "bonsai-2b" => "2b",
        n => n,
    };
    MODELS.iter().find(|m| m.name == n)
}

pub fn dir() -> PathBuf {
    if let Some(d) = std::env::var_os("CPURUN_MODELS") {
        return PathBuf::from(d);
    }
    PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into())).join(".cpurun27").join("models")
}

pub fn path(m: &Model) -> PathBuf {
    dir().join(m.file)
}

/// Physical memory in GiB, as machines are sold (0 if unknown).
pub fn ram_gb() -> f32 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(o) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if let Ok(b) = String::from_utf8_lossy(&o.stdout).trim().parse::<f64>() {
                return (b / 1073741824.0) as f32;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
            if let Some(kb) = s.lines().find(|l| l.starts_with("MemTotal:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()) {
                return (kb / 1048576.0) as f32;
            }
        }
    }
    0.0
}

/// The model to use when none is named: the best one that leaves room for the system and other apps.
pub fn recommended() -> &'static Model {
    let ram = ram_gb();
    let name = if ram == 0.0 || ram >= 15.0 {
        "27b"
    } else if ram >= 7.5 {
        "27b-1bit"
    } else if ram >= 4.0 {
        "9b"
    } else {
        "2b"
    };
    find(name).unwrap()
}

fn have(cmd: &str) -> bool {
    Command::new(cmd).arg("--version").output().is_ok()
}

/// sha256 Hugging Face publishes for the file (x-linked-etag of the LFS object), if it can be read.
fn published_sha256(url: &str) -> Option<String> {
    let o = Command::new("curl").args(["-fsIL", url]).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        if !k.eq_ignore_ascii_case("x-linked-etag") {
            return None;
        }
        let v = v.trim().trim_matches('"').to_string();
        (v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit())).then_some(v)
    })
}

fn sha256_of(p: &std::path::Path) -> Option<String> {
    for (cmd, args) in [("shasum", vec!["-a", "256"]), ("sha256sum", vec![])] {
        if let Ok(o) = Command::new(cmd).args(&args).arg(p).output() {
            if o.status.success() {
                return String::from_utf8_lossy(&o.stdout).split_whitespace().next().map(|s| s.to_string());
            }
        }
    }
    None
}

/// Path of the model's GGUF, downloading it first if it is not there.
pub fn ensure(m: &Model) -> Result<PathBuf, String> {
    let out = path(m);
    if out.exists() {
        return Ok(out);
    }
    std::fs::create_dir_all(dir()).map_err(|e| format!("{}: {e}", dir().display()))?;
    let url = format!("https://huggingface.co/{}/resolve/main/{}", m.repo, m.file);
    let part = out.with_extension("gguf.part");
    eprintln!("downloading {} ({:.1} GB) from {}\n  -> {}", m.about, m.file_gb, url, out.display());
    let ok = if have("curl") {
        Command::new("curl").args(["-fL", "--retry", "5", "-C", "-", "-o"]).arg(&part).arg(&url).status()
    } else if have("wget") {
        Command::new("wget").args(["-c", "-O"]).arg(&part).arg(&url).status()
    } else {
        return Err("needs curl or wget to download models".into());
    }
    .map_err(|e| e.to_string())?
    .success();
    if !ok {
        return Err(format!("download failed (run the same command again to resume): {url}"));
    }
    if let Some(want) = published_sha256(&url) {
        eprint!("checking sha256... ");
        match sha256_of(&part) {
            Some(got) if got == want => eprintln!("ok"),
            Some(got) => {
                let _ = std::fs::remove_file(&part);
                return Err(format!("sha256 mismatch for {} (got {got}, want {want}); removed, try again", m.file));
            }
            None => eprintln!("skipped (no shasum / sha256sum)"),
        }
    }
    std::fs::rename(&part, &out).map_err(|e| e.to_string())?;
    Ok(out)
}

pub fn list() {
    let ram = ram_gb();
    let rec = recommended().name;
    println!("models (in {}):", dir().display());
    for m in MODELS {
        let mark = if m.name == rec { "  <- recommended for this machine" } else { "" };
        let have = if path(m).exists() { "downloaded" } else { "" };
        println!("  {:<9} {:>5.1} GB file, ~{:>4.1} GB RAM  {:<48} {:<10}{mark}", m.name, m.file_gb, m.ram_gb, m.about, have);
    }
    if ram > 0.0 {
        println!("this machine: {ram:.0} GB of RAM");
    }
    println!("the first start of a model also writes <model>.tl next to it (repacked weights, about the size of the file)");
}

/// Model used when a command names none: the recommended one, or a smaller one already downloaded.
fn default_model() -> &'static Model {
    let rec = recommended();
    let from = MODELS.iter().position(|m| m.name == rec.name).unwrap_or(0);
    MODELS[from..].iter().find(|m| path(m).exists()).unwrap_or(rec)
}

pub const HELP: &str = "cpurun27: Bonsai language models on the CPU (Apple Silicon, Linux arm64 / x86-64)

  cpurun27 serve [model] [options]   chat page and OpenAI-compatible API on http://127.0.0.1:8080
  cpurun27 run [model] \"prompt\"      answer one prompt in the terminal
  cpurun27 pull [model]              download a model
  cpurun27 models                    list models (and the one recommended for this machine's RAM)

  model: 27b (best answers), 27b-1bit (least RAM for 27B), 9b, 4b, 2b, or a path to a .gguf file.
  Without a model: the one recommended for this machine (or a smaller one you already have).
  Models are kept in ~/.cpurun27/models (CPURUN_MODELS to change).

  options: -c <context> (32768)  -H <host> (127.0.0.1; 0.0.0.0 for other devices)  -P <port> (8080)
           -n <max tokens>  -j <threads>
  more (eval, benchmarks, environment variables): https://github.com/RiwRiwara/cpurun27";

fn die(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}

fn resolve(name: &str) -> String {
    if let Some(m) = find(name) {
        return ensure(m).unwrap_or_else(|e| die(&e)).to_string_lossy().into_owned();
    }
    if std::path::Path::new(name).exists() {
        return name.to_string();
    }
    die(&format!("unknown model '{name}' (try: cpurun27 models)"))
}

fn is_model_arg(a: &str) -> bool {
    find(a).is_some() || (a.ends_with(".gguf") && std::path::Path::new(a).exists())
}

/// The short commands. Returns the arguments in the long form (`<model> -m <mode> ...`), or None
/// when the first argument is not a command (a model path, the long form itself).
pub fn command(args: &[String]) -> Option<Vec<String>> {
    let cmd = args.get(1)?.as_str();
    let rest = &args[2..];
    let model_then = |rest: &[String]| -> (String, Vec<String>) {
        match rest.first() {
            Some(a) if is_model_arg(a) => (resolve(a), rest[1..].to_vec()),
            Some(a) if !a.starts_with('-') && cmd != "run" => die(&format!("unknown model '{a}' (try: cpurun27 models)")),
            _ => {
                let m = default_model();
                eprintln!("model: {} ({}){}", m.name, m.about, if path(m).exists() { "" } else { ", not downloaded yet" });
                (ensure(m).unwrap_or_else(|e| die(&e)).to_string_lossy().into_owned(), rest.to_vec())
            }
        }
    };
    let exe = args[0].clone();
    match cmd {
        "help" | "-h" | "--help" => {
            println!("{HELP}");
            std::process::exit(0)
        }
        "-V" | "--version" | "version" => {
            println!("cpurun27 {}", env!("CARGO_PKG_VERSION"));
            std::process::exit(0)
        }
        "models" | "list" => {
            list();
            std::process::exit(0)
        }
        "pull" => {
            let m = match rest.first() {
                Some(a) => find(a).unwrap_or_else(|| die(&format!("unknown model '{a}' (try: cpurun27 models)"))),
                None => recommended(),
            };
            let p = ensure(m).unwrap_or_else(|e| die(&e));
            println!("{}", p.display());
            std::process::exit(0)
        }
        "serve" => {
            let (model, opts) = model_then(rest);
            Some([vec![exe, model, "-m".into(), "serve".into()], opts].concat())
        }
        "run" => {
            let (model, opts) = model_then(rest);
            // the prompt: first argument that is not an option or an option's value
            let (mut prompt, mut flags, mut i) = (None, Vec::new(), 0);
            while i < opts.len() {
                if opts[i].starts_with('-') && i + 1 < opts.len() {
                    flags.extend_from_slice(&opts[i..i + 2]);
                    i += 2;
                } else {
                    prompt.get_or_insert_with(|| opts[i].clone());
                    i += 1;
                }
            }
            let prompt = prompt.unwrap_or_else(|| die("usage: cpurun27 run [model] \"prompt\""));
            Some([vec![exe, model, "-m".into(), "run".into(), "-i".into(), prompt], flags].concat())
        }
        _ => None,
    }
}
