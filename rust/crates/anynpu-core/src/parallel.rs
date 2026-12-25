//! Small persistent CPU worker pools used by the performance-critical kernels.
//!
//! Pools are std-only and process-global, keyed by worker thread count so a
//! job never wakes or competes with idle workers that are not part of it. A
//! four-thread workload therefore runs on exactly four OS threads (the caller
//! plus three workers), and an eight-thread workload on eight.
//!
//! Workers spin briefly between jobs (important for the many small
//! matrix-vector operations in LLM decode) and then park on a condition
//! variable so idle processes do not burn CPU.
//!
//! `parallel_for_range(threads, n, f)` splits `[0, n)` into contiguous ranges
//! and calls `f(start, end)` on the calling thread and up to
//! `min(threads, available_parallelism) - 1` workers. Calls are synchronous and
//! return only once every worker has finished its range. Nested calls from
//! inside a parallel closure fall back to a serial loop to avoid deadlock.
//! Panics in a closure are caught at the job boundary and re-raised on the
//! calling thread after all workers are released.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

const SPIN_ITERS: u32 = 500_000;

thread_local! {
    static IN_PARALLEL: Cell<bool> = const { Cell::new(false) };
}

/// Maximum worker count: the number of logical CPUs reported by the OS.
pub fn max_threads() -> usize {
    thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
}

/// Recommended worker count. On Apple Silicon macOS this defaults to three
/// threads: the benchmarked sweet spot for memory-bound 4-bit LLM decode on
/// M1 (four P-cores plus a main worker over-subscribes under background load,
/// measured lower tokens/s). Other platforms use all logical CPUs. Callers can
/// request more via `threads`.
pub fn default_threads() -> usize {
    let maximum = max_threads();
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        maximum.min(3)
    } else {
        maximum
    }
}

type JobCall = unsafe fn(usize, usize, usize);

struct Job {
    data: usize,
    call: JobCall,
    participants: usize,
    n: usize,
    active: AtomicUsize,
    panicked: AtomicBool,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    generation: AtomicU64,
    job: AtomicPtr<Job>,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    wake_mutex: Mutex<()>,
    wake_cv: Condvar,
}

struct Pool {
    shared: Arc<Shared>,
    dispatch: Mutex<()>,
    worker_count: usize,
}

fn partition(n: usize, parts: usize, index: usize) -> (usize, usize) {
    if parts == 0 || index >= parts {
        return (0, 0);
    }
    let base = n / parts;
    let remainder = n % parts;
    let start = index * base + index.min(remainder);
    let len = base + usize::from(index < remainder);
    (start, start + len)
}

fn pool_for(threads: usize) -> &'static Pool {
    static POOLS: OnceLock<Mutex<HashMap<usize, &'static Pool>>> = OnceLock::new();
    let cache = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = guard.get(&threads) {
        return pool;
    }
    let worker_count = threads.saturating_sub(1);
    let shared = Arc::new(Shared {
        generation: AtomicU64::new(0),
        job: AtomicPtr::new(std::ptr::null_mut()),
        sleeping: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
        wake_mutex: Mutex::new(()),
        wake_cv: Condvar::new(),
    });
    for slot in 0..worker_count {
        let worker_shared = Arc::clone(&shared);
        let _ = thread::Builder::new()
            .name(format!("anynpu-worker-{threads}-{slot}"))
            .spawn(move || worker_main(worker_shared, slot));
    }
    let pool = Box::leak(Box::new(Pool {
        shared,
        dispatch: Mutex::new(()),
        worker_count,
    }));
    guard.insert(threads, pool);
    pool
}

unsafe fn run_job(shared: &Shared, slot: usize) {
    let job_ptr = shared.job.load(Ordering::Acquire);
    if job_ptr.is_null() {
        return;
    }
    let job = &*job_ptr;
    let participant = slot + 1;
    let (start, end) = partition(job.n, job.participants, participant);
    if start < end {
        let result = catch_unwind(AssertUnwindSafe(|| {
            (job.call)(job.data, start, end);
        }));
        if result.is_err() {
            job.panicked.store(true, Ordering::Release);
        }
    }
    job.active.fetch_sub(1, Ordering::Release);
}

fn worker_main(shared: Arc<Shared>, slot: usize) {
    IN_PARALLEL.with(|flag| flag.set(true));
    let mut last_generation = 0u64;
    loop {
        let generation = shared.generation.load(Ordering::Acquire);
        if generation != last_generation {
            last_generation = generation;
            unsafe {
                run_job(&shared, slot);
            }
            continue;
        }
        let mut spun = 0u32;
        let mut changed = false;
        while spun < SPIN_ITERS {
            std::hint::spin_loop();
            spun += 1;
            if shared.generation.load(Ordering::Acquire) != last_generation {
                changed = true;
                break;
            }
        }
        if changed {
            continue;
        }
        // Park until the next generation. The dispatcher acquires `wake_mutex`
        // before notifying, so there is no lost-wakeup window between our
        // generation check and `wait`.
        let mut guard = shared
            .wake_mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        shared.sleeping.fetch_add(1, Ordering::SeqCst);
        loop {
            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            if shared.generation.load(Ordering::SeqCst) != last_generation {
                break;
            }
            let (next_guard, _timeout) = shared
                .wake_cv
                .wait_timeout(guard, Duration::from_millis(1))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next_guard;
        }
        shared.sleeping.fetch_sub(1, Ordering::SeqCst);
        drop(guard);
        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
    }
}

/// Split `[0, n)` into at most `threads` contiguous ranges and execute them in
/// parallel on the calling thread and the process-wide worker pool dedicated
/// to that thread count.
///
/// `threads == 0` means [`default_threads`]. If `threads <= 1`, `n <= 1`, the
/// machine reports a single CPU, or the call is nested inside another parallel
/// range, the closure runs serially as `f(0, n)`.
pub fn parallel_for_range<F>(threads: usize, n: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if n == 0 {
        return;
    }
    let maximum_threads = max_threads();
    let requested = if threads == 0 {
        default_threads()
    } else {
        threads.min(maximum_threads)
    };
    let participants = requested.min(n).max(1);
    if participants <= 1 || maximum_threads <= 1 || IN_PARALLEL.with(|flag| flag.get()) {
        f(0, n);
        return;
    }
    let pool = pool_for(participants);
    if pool.worker_count == 0 {
        f(0, n);
        return;
    }
    let dispatch = pool
        .dispatch
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());

    let data = &f as *const F as usize;
    unsafe fn call<F: Fn(usize, usize) + Sync>(data: usize, start: usize, end: usize) {
        let closure = unsafe { &*(data as *const F) };
        closure(start, end);
    }

    let job = Job {
        data,
        call: call::<F>,
        participants,
        n,
        active: AtomicUsize::new(pool.worker_count),
        panicked: AtomicBool::new(false),
    };
    pool.shared
        .job
        .store(&job as *const Job as *mut Job, Ordering::Release);
    pool.shared.generation.fetch_add(1, Ordering::SeqCst);
    if pool.shared.sleeping.load(Ordering::SeqCst) > 0 {
        let _guard = pool
            .shared
            .wake_mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.shared.wake_cv.notify_all();
    }

    IN_PARALLEL.with(|flag| flag.set(true));
    let (start, end) = partition(n, participants, 0);
    let main_result = catch_unwind(AssertUnwindSafe(|| f(start, end)));
    IN_PARALLEL.with(|flag| flag.set(false));
    if main_result.is_err() {
        job.panicked.store(true, Ordering::Release);
    }

    let mut spins = 0u32;
    while job.active.load(Ordering::Acquire) != 0 {
        std::hint::spin_loop();
        spins += 1;
        if spins % 100_000 == 0 {
            // Defensive wake in case a worker parked at a bad time.
            let _guard = pool
                .shared
                .wake_mutex
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            pool.shared.wake_cv.notify_all();
            thread::yield_now();
        }
    }
    pool.shared.job.store(std::ptr::null_mut(), Ordering::Release);
    drop(dispatch);

    if job.panicked.load(Ordering::Acquire) {
        match main_result {
            Ok(()) => panic!("parallel worker panicked"),
            Err(payload) => resume_unwind(payload),
        }
    }
    if let Err(payload) = main_result {
        resume_unwind(payload);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn partition_is_balanced_and_covers_everything() {
        for n in 0..40usize {
            for parts in 1..=8usize {
                if n == 0 {
                    continue;
                }
                let parts = parts.min(n);
                let mut covered = vec![0usize; n];
                for index in 0..parts {
                    let (start, end) = partition(n, parts, index);
                    assert!(start <= end && end <= n);
                    for slot in &mut covered[start..end] {
                        *slot += 1;
                    }
                }
                assert!(covered.iter().all(|count| *count == 1), "n={n} parts={parts}");
            }
        }
    }

    #[test]
    fn parallel_for_range_computes_each_index_once() {
        for &threads in &[0usize, 1, 2, 4, 8, 64] {
            for n in [1usize, 5, 64, 1000] {
                let values: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                parallel_for_range(threads, n, |start, end| {
                    for (index, slot) in values.iter().enumerate().take(end).skip(start) {
                        slot.fetch_add(index + 1, Ordering::Relaxed);
                    }
                });
                for (index, slot) in values.iter().enumerate() {
                    assert_eq!(slot.load(Ordering::Relaxed), index + 1, "n={n} idx={index}");
                }
            }
        }
    }

    #[test]
    fn nested_parallel_calls_fall_back_to_serial() {
        let sum = AtomicUsize::new(0);
        parallel_for_range(4, 16, |start, end| {
            for value in start..end {
                let mut inner_sum = 0usize;
                parallel_for_range(4, 8, |inner_start, inner_end| {
                    let _ = (inner_start, inner_end);
                });
                inner_sum += value;
                sum.fetch_add(inner_sum, Ordering::Relaxed);
            }
        });
        let expected: usize = (0..16).sum();
        assert_eq!(sum.load(Ordering::Relaxed), expected);
    }
}
