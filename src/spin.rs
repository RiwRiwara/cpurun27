//! A small spinning worker pool for decode.
//!
//! Decoding one token runs ~450 short parallel steps (matmuls, attention heads, DeltaNet heads)
//! with a little serial work between them. Rayon puts idle threads to sleep, and waking 12 threads
//! after even 50 us of serial work costs ~38 us on the Mac (probe_decode): ~15 ms of a ~70 ms token.
//! Here workers spin on an epoch counter while work keeps coming, and only park after 2 ms idle.
//! Tasks are handed out one index at a time, so fast and slow cores (P/E) balance themselves.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

type Job = &'static (dyn Fn(usize) + Sync);

struct Shared {
    epoch: AtomicUsize,
    busy: AtomicBool,
    /// run (24 bits) | task count (20 bits) | next task index (20 bits), in one word so a worker
    /// always sees a consistent (run, count, index): one that wakes late for an old run can never
    /// take an index of the next run or pair it with the next run's job
    next: AtomicU64,
    n: AtomicUsize,
    done: AtomicUsize,
    job: UnsafeCell<Option<Job>>,
    sleeping: Vec<AtomicBool>,
    threads: OnceLock<Vec<std::thread::Thread>>,
}
// SAFETY: `job` is written by the caller before the Release store of `next`/`epoch` and only read
// by workers after an Acquire load of them; the caller does not return (or change `job`) before
// every task of the run has finished.
unsafe impl Sync for Shared {}

static POOL: OnceLock<&'static Shared> = OnceLock::new();

fn pool() -> &'static Shared {
    POOL.get_or_init(|| {
        let workers = rayon::current_num_threads().saturating_sub(1);
        let sh: &'static Shared = Box::leak(Box::new(Shared {
            epoch: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            next: AtomicU64::new(0),
            n: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            sleeping: (0..workers).map(|_| AtomicBool::new(false)).collect(),
            threads: OnceLock::new(),
        }));
        let hs: Vec<std::thread::Thread> = (0..workers)
            .map(|w| {
                std::thread::Builder::new()
                    .name(format!("spin-{w}"))
                    .spawn(move || worker(sh, w))
                    .unwrap()
                    .thread()
                    .clone()
            })
            .collect();
        let _ = sh.threads.set(hs);
        sh
    })
}

const IDX_BITS: u32 = 20;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;
const RUN_MASK: usize = (1 << 24) - 1;

fn work(sh: &Shared, run: usize) {
    loop {
        let cur = sh.next.load(Acquire);
        if (cur >> (2 * IDX_BITS)) as usize != run & RUN_MASK {
            return;
        }
        let i = (cur & IDX_MASK) as usize;
        let n = ((cur >> IDX_BITS) & IDX_MASK) as usize;
        if i >= n {
            return;
        }
        if sh.next.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire).is_err() {
            continue;
        }
        // SAFETY: see `unsafe impl Sync for Shared`; this run's job stays set until its tasks are done
        let f = unsafe { (*sh.job.get()).unwrap() };
        f(i);
        sh.done.fetch_add(1, Release);
    }
}

fn worker(sh: &'static Shared, w: usize) {
    let mut seen = sh.epoch.load(Acquire);
    let mut idle = Instant::now();
    loop {
        let e = sh.epoch.load(Acquire);
        if e != seen {
            seen = e;
            work(sh, e);
            idle = Instant::now();
            continue;
        }
        if idle.elapsed() < Duration::from_millis(2) {
            std::hint::spin_loop();
            continue;
        }
        sh.sleeping[w].store(true, SeqCst);
        if sh.epoch.load(SeqCst) == seen {
            std::thread::park_timeout(Duration::from_millis(50));
        }
        sh.sleeping[w].store(false, SeqCst);
        // `idle` is not reset here: a timeout with no new work goes straight back to park instead
        // of spinning another 2 ms every 50 ms (that kept an idle server at ~0.4 of a core).
    }
}

fn enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("CPURUN_SPIN").map_or(true, |v| v != "0"))
}

/// par_for for decode-sized work, rayon for big batches (prefill keeps the spinning workers out
/// of rayon's way).
pub fn par_for_if(small: bool, n: usize, f: impl Fn(usize) + Sync + Send) {
    if small {
        par_for(n, f)
    } else {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(f)
    }
}

/// Run f(0), f(1), ..., f(n-1) on the spinning pool (and this thread); returns when all are done.
/// CPURUN_SPIN=0: rayon instead.
pub fn par_for(n: usize, f: impl Fn(usize) + Sync + Send) {
    if n == 0 {
        return;
    }
    if !enabled() {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(f);
        return;
    }
    let sh = pool();
    if n == 1 || sh.sleeping.is_empty() || n as u64 > IDX_MASK {
        (0..n).for_each(f);
        return;
    }
    // one run at a time: a call from inside a task, or from another thread, uses rayon instead
    if sh.busy.compare_exchange(false, true, Acquire, Relaxed).is_err() {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(f);
        return;
    }
    let fr: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: the reference is only used until this function returns (all tasks done)
    let fr: Job = unsafe { std::mem::transmute(fr) };
    unsafe { *sh.job.get() = Some(fr) };
    let run = sh.epoch.load(Relaxed).wrapping_add(1);
    sh.n.store(n, Release);
    sh.done.store(0, Release);
    sh.next.store((((run & RUN_MASK) as u64) << (2 * IDX_BITS)) | ((n as u64) << IDX_BITS), Release);
    sh.epoch.store(run, SeqCst);
    if let Some(ts) = sh.threads.get() {
        for (w, t) in ts.iter().enumerate() {
            if sh.sleeping[w].load(SeqCst) {
                t.unpark();
            }
        }
    }
    work(sh, run);
    while sh.done.load(Acquire) < n {
        std::hint::spin_loop();
    }
    unsafe { *sh.job.get() = None };
    sh.busy.store(false, Release);
}

/// f(a_chunk, b_chunk) over matching chunks of two equal-length slices, in parallel when there is
/// more than one chunk: the spinning pool for small batches (decode, speculative verify), rayon for
/// big ones (prefill).
pub fn zip_chunks(big: bool, a: &mut [f32], b: &[f32], chunk: usize, f: impl Fn(&mut [f32], &[f32]) + Sync + Send) {
    let n = a.len().div_ceil(chunk);
    if n <= 1 {
        f(a, b);
        return;
    }
    let alen = a.len();
    let ap = SyncPtr(a.as_mut_ptr());
    par_for_if(!big, n, |i| {
        let (s, e) = (i * chunk, ((i + 1) * chunk).min(alen));
        // SAFETY: chunk i belongs to task i
        let ac = unsafe { std::slice::from_raw_parts_mut(ap.get().add(s), e - s) };
        f(ac, &b[s..e]);
    });
}

/// Pointer that may be shared across the pool's tasks (each task writes its own part).
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Sync for SyncPtr<T> {}
unsafe impl<T> Send for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    /// (a method, so closures capture the whole Sync wrapper, not the raw pointer field)
    #[inline(always)]
    pub fn get(self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_for_runs_every_index_once() {
        for n in [1usize, 2, 7, 100, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for _ in 0..50 {
                par_for(n, |i| {
                    hits[i].fetch_add(1, Relaxed);
                });
            }
            assert!(hits.iter().all(|h| h.load(Relaxed) == 50));
        }
        // after an idle pause (workers parked) it still works
        std::thread::sleep(Duration::from_millis(20));
        let s = AtomicUsize::new(0);
        par_for(64, |i| {
            s.fetch_add(i, Relaxed);
        });
        assert_eq!(s.load(Relaxed), 64 * 63 / 2);
    }

    #[test]
    fn par_for_back_to_back_runs_stay_separate() {
        // many short runs in a row with different sizes and different closures: a late worker must
        // never run an index of one run with another run's job
        for r in 0..20000usize {
            let n = 2 + (r * 7919) % 61;
            let tag = r * 1000;
            let out: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            par_for(n, |i| {
                out[i].fetch_add(tag + i + 1, Relaxed);
            });
            for (i, o) in out.iter().enumerate() {
                assert_eq!(o.load(Relaxed), tag + i + 1, "run {r} index {i}");
            }
        }
    }

    /// cargo test --release spin_speed -- --ignored --nocapture
    #[test]
    #[ignore]
    fn spin_speed() {
        use rayon::prelude::*;
        let n = rayon::current_num_threads();
        for _ in 0..2 {
            let reps = 2000;
            let t = Instant::now();
            for _ in 0..reps {
                let s = Instant::now();
                while s.elapsed().as_micros() < 50 {}
                par_for(n, |i| {
                    std::hint::black_box(i);
                });
            }
            let sp = t.elapsed().as_secs_f64() / reps as f64 - 50e-6;
            let t = Instant::now();
            for _ in 0..reps {
                let s = Instant::now();
                while s.elapsed().as_micros() < 50 {}
                (0..n).into_par_iter().for_each(|i| {
                    std::hint::black_box(i);
                });
            }
            let ry = t.elapsed().as_secs_f64() / reps as f64 - 50e-6;
            println!("fork-join after 50 us serial work ({n} threads): spin pool {:.1} us | rayon {:.1} us", sp * 1e6, ry * 1e6);
        }
    }
}
