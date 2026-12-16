mod book;
mod hashes;
mod steal;

use rayon::prelude::*;
use std::time::{Duration, Instant};

const CHUNK: u64 = 500;

fn main() {
    let length = 6;
    let target = hashes::sha256(b"testtt");
    let total = hashes::word_count(length);
    let threads = std::thread::available_parallelism().map_or(12, |n| n.get());

    let start = Instant::now();
    let expected = hashes::search(0..total, length, target);
    println!("sequential: {expected:?} in {:?}\n", start.elapsed());

    let book = book::ThreadPool::new(threads);
    let steal = steal::StealPool::new(threads);
    let rayon = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();

    macro_rules! submit_all {
        ($pool:expr) => {{
            let tickets: Vec<_> = hashes::ranges(total, CHUNK)
                .into_iter()
                .map(|range| $pool.submit(move || hashes::search(range, length, target)))
                .collect();
            tickets.into_iter().filter_map(|t| t.recv().unwrap()).last()
        }};
    }

    let run_book = || submit_all!(book);
    let run_steal = || submit_all!(steal);
    let run_rayon = || {
        rayon.install(|| {
            hashes::ranges(total, CHUNK)
                .into_par_iter()
                .filter_map(|range| hashes::search(range, length, target))
                .collect::<Vec<_>>()
                .pop()
        })
    };

    let benches: [(&str, &dyn Fn() -> Option<String>); 3] = [
        ("book", &run_book),
        ("steal", &run_steal),
        ("rayon", &run_rayon),
    ];
    let mut times: [Vec<Duration>; 3] = Default::default();

    let rounds = 6;
    for round in 0..rounds {
        println!("round {}", round + 1);
        for k in 0..3 {
            let i = (round + k) % 3;
            let (name, run) = benches[i];
            let start = Instant::now();
            let found = run();
            let elapsed = start.elapsed();
            assert_eq!(found, expected);
            println!("  {name:<6} {elapsed:?}");
            times[i].push(elapsed);
        }
    }

    println!("\n{threads} threads, median of {rounds}:");
    for (i, (name, _)) in benches.iter().enumerate() {
        times[i].sort();
        let median = times[i][rounds / 2];
        let (min, max) = (times[i][0], times[i][rounds - 1]);
        println!("  {name:<6} {median:?}   (min {min:?}, max {max:?})");
    }
}