use crossbeam_deque::{Injector, Stealer, Worker};
use std::cell::RefCell;
use std::sync::atomic::{fence, AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::Duration;
use std::{iter, thread};

type Job = Box<dyn FnOnce() + Send + 'static>;

const BATCH: usize = 4;

struct Shared {
    injector: Injector<Job>,
    stealers: Vec<Stealer<Job>>,
    shutdown: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wakeup: Condvar,
}

thread_local! {
    static LOCAL: RefCell<Option<(usize, Worker<Job>)>> = const { RefCell::new(None) };
}

impl Shared {
    fn push(self: &Arc<Self>, job: Job) {
        let me = Arc::as_ptr(self) as usize;
        let job = LOCAL.with(|l| match &*l.borrow() {
            Some((pool, local)) if *pool == me => {
                local.push(job);
                None
            }
            _ => Some(job),
        });
        if let Some(job) = job {
            self.injector.push(job);
        }

        fence(Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.lock.lock().unwrap();
            self.wakeup.notify_one();
        }
    }

    fn has_work(&self) -> bool {
        !self.injector.is_empty() || self.stealers.iter().any(|s| !s.is_empty())
    }

    fn find_job(&self, local: &Worker<Job>) -> Option<Job> {
        local.pop().or_else(|| {
            iter::repeat_with(|| {
                self.injector
                    .steal_batch_with_limit_and_pop(local, BATCH)
                    .or_else(|| self.stealers.iter().map(|s| s.steal()).collect())
            })
                .find(|s| !s.is_retry())
                .and_then(|s| s.success())
        })
    }
}

fn run_worker(shared: Arc<Shared>, local: Worker<Job>) {
    LOCAL.with(|l| *l.borrow_mut() = Some((Arc::as_ptr(&shared) as usize, local)));
    let next = || LOCAL.with(|l| shared.find_job(&l.borrow().as_ref().unwrap().1));

    loop {
        if let Some(job) = next() {
            job();
            continue;
        }
        if shared.shutdown.load(Ordering::Acquire) {
            match next() {
                Some(job) => {
                    job();
                    continue;
                }
                None => break,
            }
        }

        let guard = shared.lock.lock().unwrap();
        shared.sleepers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if !shared.has_work() && !shared.shutdown.load(Ordering::Acquire) {
            let _ = shared
                .wakeup
                .wait_timeout(guard, Duration::from_millis(100));
        }
        shared.sleepers.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone)]
pub struct Handle(Arc<Shared>);

impl Handle {
    pub fn execute<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.0.push(Box::new(f));
    }

    pub fn submit<F, T>(&self, f: F) -> mpsc::Receiver<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        self.execute(move || {
            let _ = tx.send(f());
        });
        rx
    }
}

pub struct StealPool {
    shared: Arc<Shared>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl StealPool {
    pub fn new(size: usize) -> Self {
        assert!(size > 0);
        let locals: Vec<Worker<Job>> = (0..size).map(|_| Worker::new_lifo()).collect();
        let shared = Arc::new(Shared {
            injector: Injector::new(),
            stealers: locals.iter().map(|w| w.stealer()).collect(),
            shutdown: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            wakeup: Condvar::new(),
        });
        let workers = locals
            .into_iter()
            .map(|local| {
                let shared = Arc::clone(&shared);
                thread::spawn(move || run_worker(shared, local))
            })
            .collect();

        Self { shared, workers }
    }

    pub fn handle(&self) -> Handle {
        Handle(Arc::clone(&self.shared))
    }

    pub fn submit<F, T>(&self, f: F) -> mpsc::Receiver<T>
    where
        F: FnOnce() -> T + Send + 'static,
        T: Send + 'static,
    {
        self.handle().submit(f)
    }
}

impl Drop for StealPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.shared.lock.lock().unwrap();
            self.shared.wakeup.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}
