//! Lightweight persistent thread pool for `do_clustering` and `cluster_to`.
//!
//! Spawns `threads - 1` OS threads once (the calling thread acts as worker `0`) and
//! dispatches parallel waves via a generation counter with short spin-wait before
//! parking on a `Condvar`. This cuts wave dispatch latency from ~500 µs (`thread::scope`
//! OS thread spawn/join per block/batch) down to ~2 µs, making fine-grained speculative
//! mini-batch parallelisation of `cluster_one` profitable even on small blocks.
//!
//! Panic safety:
//! - Background workers run inside `catch_unwind` with a `Drop` completion guard so a
//!   worker panic never deadlocks the caller; the first worker panic is propagated via
//!   `resume_unwind` once all workers finish the wave.
//! - The caller waits inside a stack-scoped `WaveGuard` declared *after* the stack-pinned
//!   dispatch pair, so even if worker `0` panics on the calling thread, `WaveGuard::drop`
//!   blocks until every background worker has finished reading the wave context before
//!   unwinding continues (preventing dangling pointer UB).

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

type WaveFn = fn(worker_id: usize, ctx: *const ());

struct Shared {
    n_workers: usize, // excluding main thread (0)
    gen: AtomicU64,
    func: AtomicPtr<()>,
    ctx: AtomicPtr<()>,
    done: AtomicUsize,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
    panicked: AtomicBool,
    panic_payload: Mutex<Option<Box<dyn Any + Send + 'static>>>,
    mu: Mutex<u64>,
    cv: Condvar,
}

struct DoneGuard<'a>(&'a Shared);

impl Drop for DoneGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.done.fetch_add(1, Ordering::Release);
    }
}

struct WaveGuard<'a> {
    shared: &'a Shared,
    target: usize,
    armed: bool,
}

impl Drop for WaveGuard<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut spins = 0u32;
        while self.shared.done.load(Ordering::Acquire) < self.target {
            if spins < 2000 {
                core::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        self.shared
            .ctx
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        self.shared
            .func
            .store(core::ptr::null_mut(), Ordering::Relaxed);
        if std::thread::panicking() {
            // Caller is already unwinding; discard any secondary worker panic payload so
            // the pool stays clean if the caller catches the unwind.
            self.shared.panicked.store(false, Ordering::Relaxed);
            let mut slot = self
                .shared
                .panic_payload
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = None;
        }
    }
}

pub struct WorkerPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

impl WorkerPool {
    /// Create a pool with `total_threads` workers (worker `0` runs on the caller thread,
    /// workers `1..total_threads` run on persistent background threads).
    pub fn new(total_threads: usize) -> Self {
        let n_workers = total_threads.saturating_sub(1);
        let shared = Arc::new(Shared {
            n_workers,
            gen: AtomicU64::new(0),
            func: AtomicPtr::new(core::ptr::null_mut()),
            ctx: AtomicPtr::new(core::ptr::null_mut()),
            done: AtomicUsize::new(0),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            panic_payload: Mutex::new(None),
            mu: Mutex::new(0),
            cv: Condvar::new(),
        });

        let mut handles = Vec::with_capacity(n_workers);
        for wid in 1..=n_workers {
            let s = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut seen_gen = 0u64;
                loop {
                    // Brief spin-wait for low-latency consecutive waves (mini-batches).
                    let mut cur = s.gen.load(Ordering::Acquire);
                    if cur == seen_gen {
                        for _ in 0..4000 {
                            core::hint::spin_loop();
                            cur = s.gen.load(Ordering::Acquire);
                            if cur != seen_gen || s.shutdown.load(Ordering::Acquire) {
                                break;
                            }
                        }
                    }
                    if cur == seen_gen {
                        let mut g = s.mu.lock().unwrap_or_else(|e| e.into_inner());
                        s.sleeping.fetch_add(1, Ordering::SeqCst);
                        cur = s.gen.load(Ordering::SeqCst);
                        while cur == seen_gen && !s.shutdown.load(Ordering::Acquire) {
                            g = s.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            cur = s.gen.load(Ordering::Acquire);
                        }
                        s.sleeping.fetch_sub(1, Ordering::Relaxed);
                    }
                    if s.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    seen_gen = cur;
                    let f_ptr = s.func.load(Ordering::Relaxed);
                    let ctx = s.ctx.load(Ordering::Relaxed) as *const ();
                    {
                        let _done_guard = DoneGuard(&s);
                        if !f_ptr.is_null() {
                            let f: WaveFn = unsafe { core::mem::transmute(f_ptr) };
                            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| f(wid, ctx))) {
                                let mut slot =
                                    s.panic_payload.lock().unwrap_or_else(|e| e.into_inner());
                                if slot.is_none() {
                                    *slot = Some(payload);
                                }
                                s.panicked.store(true, Ordering::Release);
                            }
                        }
                    }
                }
            }));
        }

        WorkerPool { shared, handles }
    }

    /// Execute `f(worker_id, &ctx)` across all workers `0..total_threads` and wait for
    /// all of them to finish before returning.
    ///
    /// If worker `0` or any background worker panics, all background workers are still
    /// joined for the current wave before the panic unwinds out of `run`.
    pub fn run<T: Sync>(&self, ctx: &T, f: fn(worker_id: usize, ctx: &T)) {
        if self.shared.n_workers == 0 {
            f(0, ctx);
            return;
        }
        #[inline]
        fn trampoline<T>(wid: usize, raw: *const ()) {
            let pair = unsafe { &*(raw as *const (&T, fn(usize, &T))) };
            (pair.1)(wid, pair.0);
        }

        // `pair` MUST be declared before `guard` so that `guard` drops first on unwind,
        // blocking until all background workers finish dereferencing `&pair` and `ctx`.
        let pair: (&T, fn(usize, &T)) = (ctx, f);
        let mut guard = WaveGuard {
            shared: &self.shared,
            target: self.shared.n_workers,
            armed: false,
        };
        let f_erased: WaveFn = trampoline::<T>;

        self.shared.panicked.store(false, Ordering::Relaxed);
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared
            .func
            .store(f_erased as *mut (), Ordering::Relaxed);
        self.shared.ctx.store(
            (&pair as *const (&T, fn(usize, &T))) as *mut (),
            Ordering::Relaxed,
        );

        let next_gen = self.shared.gen.load(Ordering::Relaxed) + 1;
        guard.armed = true;
        self.shared.gen.store(next_gen, Ordering::SeqCst);
        if self.shared.sleeping.load(Ordering::SeqCst) > 0 {
            let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            *g = next_gen;
            self.shared.cv.notify_all();
        }

        // Run worker 0 on the calling thread.
        f(0, ctx);

        // Wait for all background workers before inspecting panic status or dropping `pair`.
        drop(guard);

        if self.shared.panicked.swap(false, Ordering::AcqRel) {
            let payload = self
                .shared
                .panic_payload
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(p) = payload {
                resume_unwind(p);
            }
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn worker_panic_propagates_without_deadlock_and_pool_recovers() {
        let pool = WorkerPool::new(4);
        let ran = AtomicUsize::new(0);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&ran, |wid, c| {
                c.fetch_add(1, Ordering::Relaxed);
                if wid == 2 {
                    panic!("synthetic worker panic");
                }
            });
        }));
        assert!(res.is_err(), "background worker panic must propagate");
        assert_eq!(ran.load(Ordering::Relaxed), 4);

        // Pool must remain usable after a caught worker panic.
        let sum = AtomicUsize::new(0);
        pool.run(&sum, |wid, s| {
            s.fetch_add(wid + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), 1 + 2 + 3 + 4);
    }

    #[test]
    fn main_thread_panic_waits_for_workers_before_dropping_ctx() {
        let pool = WorkerPool::new(4);
        struct Ctx {
            sentinel: Vec<u64>,
            finished: AtomicUsize,
        }
        let finished_check = Arc::new(AtomicUsize::new(0));
        let res = catch_unwind(AssertUnwindSafe(|| {
            let ctx = Ctx {
                sentinel: vec![0xDEAD_BEEF_CAFE_BABEu64; 1024],
                finished: AtomicUsize::new(0),
            };
            let fc = Arc::clone(&finished_check);
            let pair = (&ctx, &fc);
            pool.run(&pair, |wid, &(c, out)| {
                if wid == 0 {
                    panic!("synthetic main-thread panic");
                }
                // Deliberately outlive worker 0's panic so any missing WaveGuard would
                // trigger a use-after-free when reading `c.sentinel`.
                std::thread::sleep(std::time::Duration::from_millis(15));
                let acc = c
                    .sentinel
                    .iter()
                    .fold(0u64, |sum, value| sum.wrapping_add(*value));
                assert_eq!(acc, 0xDEAD_BEEF_CAFE_BABEu64.wrapping_mul(1024));
                c.finished.fetch_add(1, Ordering::SeqCst);
                out.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(res.is_err());
        assert_eq!(
            finished_check.load(Ordering::SeqCst),
            3,
            "all background workers must complete before run() unwinds"
        );
    }

    #[test]
    fn simultaneous_main_and_worker_panics_do_not_deadlock_or_abort() {
        let pool = WorkerPool::new(4);
        let counter = AtomicUsize::new(0);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&counter, |wid, c| {
                c.fetch_add(1, Ordering::Relaxed);
                if wid == 0 || wid == 1 || wid == 3 {
                    panic!("simultaneous panic on worker {wid}");
                }
            });
        }));
        assert!(res.is_err());
        assert_eq!(counter.load(Ordering::Relaxed), 4);
    }
}
