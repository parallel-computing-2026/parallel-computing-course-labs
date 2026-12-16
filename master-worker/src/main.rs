use nng::{Error, Message, Protocol, Socket};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

const TASKS: &str = "tcp://127.0.0.1:5557";
const RESULTS: &str = "tcp://127.0.0.1:5558";
const WINDOW: usize = 64;
const RETRY: Duration = Duration::from_secs(1);

struct Stats {
    elapsed: Duration,
    avg: Duration,
    p99: Duration,
    per_worker: HashMap<u32, usize>,
    checksum: u64,
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = env::args().collect();
    let arg = |i: usize, default: u64| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
    let (tasks, work) = (arg(2, 2000), arg(3, 20_000) as u32);
    match args.get(1).map(String::as_str) {
        Some("worker") => worker(),
        Some("master") => master(tasks, work),
        Some("bench") => bench(tasks, work),
        _ => {
            eprintln!("usage: master-worker worker | master [tasks] [work] | bench [tasks] [work]");
            Ok(())
        }
    }
}

fn compute(id: u64, work: u32) -> [u8; 32] {
    let mut hash: [u8; 32] = Sha256::digest(id.to_le_bytes()).into();
    for _ in 1..work {
        hash = Sha256::digest(hash).into();
    }
    hash
}

fn worker() -> Result<(), Error> {
    let tasks = Socket::new(Protocol::Pull0)?;
    tasks.dial_async(TASKS)?;
    let results = Socket::new(Protocol::Push0)?;
    results.dial_async(RESULTS)?;
    let pid = std::process::id();
    println!("worker {pid} ready");
    loop {
        let task = tasks.recv()?;
        let id = u64::from_le_bytes(task[0..8].try_into().unwrap());
        let work = u32::from_le_bytes(task[16..20].try_into().unwrap());
        let mut reply = Message::new();
        reply.push_back(&task[0..16]);
        reply.push_back(&pid.to_le_bytes());
        reply.push_back(&compute(id, work));
        results.send(reply).map_err(|(_, e)| e)?;
    }
}

fn bind() -> Result<(Socket, Socket), Error> {
    let tasks = Socket::new(Protocol::Push0)?;
    tasks.listen(TASKS)?;
    let results = Socket::new(Protocol::Pull0)?;
    results.listen(RESULTS)?;
    Ok((tasks, results))
}

fn run(tasks: &Socket, results: &Socket, n: u64, work: u32) -> Result<Stats, Error> {
    let start = Instant::now();
    let done: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
    let (credit_tx, credit_rx) = mpsc::channel();
    (0..WINDOW).for_each(|_| credit_tx.send(()).unwrap());

    let send = |id: u64| {
        let mut msg = Message::new();
        msg.push_back(&id.to_le_bytes());
        msg.push_back(&(start.elapsed().as_nanos() as u64).to_le_bytes());
        msg.push_back(&work.to_le_bytes());
        tasks.send(msg).map_err(|(_, e)| e)
    };

    let done = &done;
    thread::scope(|s| {
        s.spawn(move || -> Result<(), Error> {
            let mut next = 0;
            loop {
                match credit_rx.recv_timeout(RETRY) {
                    Ok(()) if next < n => {
                        send(next)?;
                        next += 1;
                    }
                    Ok(()) => {}
                    Err(RecvTimeoutError::Timeout) => {
                        for id in (0..next).filter(|&id| !done[id as usize].load(Relaxed)) {
                            send(id)?;
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => return Ok(()),
                }
            }
        });

        let mut latencies = Vec::with_capacity(n as usize);
        let mut per_worker = HashMap::new();
        let mut checksum = 0;
        while latencies.len() < n as usize {
            let msg = results.recv()?;
            let id = u64::from_le_bytes(msg[0..8].try_into().unwrap());
            if done[id as usize].swap(true, Relaxed) {
                continue;
            }
            let sent = Duration::from_nanos(u64::from_le_bytes(msg[8..16].try_into().unwrap()));
            let pid = u32::from_le_bytes(msg[16..20].try_into().unwrap());
            latencies.push(start.elapsed() - sent);
            *per_worker.entry(pid).or_insert(0) += 1;
            checksum ^= u64::from_le_bytes(msg[20..28].try_into().unwrap());
            credit_tx.send(()).unwrap();
        }
        let elapsed = start.elapsed();
        drop(credit_tx);

        latencies.sort();
        Ok(Stats {
            elapsed,
            avg: latencies.iter().sum::<Duration>() / n as u32,
            p99: latencies[(latencies.len() - 1) * 99 / 100],
            per_worker,
            checksum,
        })
    })
}

fn master(n: u64, work: u32) -> Result<(), Error> {
    let (tasks, results) = bind()?;
    println!("master: {n} tasks x {work} sha256, waiting for workers...");
    let stats = run(&tasks, &results, n, work)?;
    println!("time        {:?}", stats.elapsed);
    println!("throughput  {:.1} tasks/s", n as f64 / stats.elapsed.as_secs_f64());
    println!("latency     avg {:?}, p99 {:?}", stats.avg, stats.p99);
    println!("checksum    {:016x}", stats.checksum);
    for (pid, count) in &stats.per_worker {
        println!("worker {pid}: {count} tasks");
    }
    Ok(())
}

fn bench(n: u64, work: u32) -> Result<(), Error> {
    println!("| workers | time, s | throughput, tasks/s | avg latency, ms | p99 latency, ms | checksum |");
    println!("|---|---|---|---|---|---|");
    for count in [1, 2, 4, 8] {
        let (tasks, results) = bind()?;
        let mut workers: Vec<_> = (0..count)
            .map(|_| Command::new(env::current_exe().unwrap()).arg("worker").stdout(Stdio::null()).spawn().unwrap())
            .collect();
        thread::sleep(Duration::from_millis(500));
        let stats = run(&tasks, &results, n, work)?;
        for w in &mut workers {
            w.kill().ok();
            w.wait().ok();
        }
        println!(
            "| {count} | {:.2} | {:.1} | {:.2} | {:.2} | {:016x} |",
            stats.elapsed.as_secs_f64(),
            n as f64 / stats.elapsed.as_secs_f64(),
            stats.avg.as_secs_f64() * 1e3,
            stats.p99.as_secs_f64() * 1e3,
            stats.checksum
        );
    }
    Ok(())
}
