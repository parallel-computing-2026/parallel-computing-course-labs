use lock_free::Queue;
use std::hint::spin_loop;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::thread;

fn run(producers: usize, consumers: usize, per_producer: usize) {
    let q = Queue::new(64);
    let total = producers * per_producer;
    let taken = AtomicUsize::new(0);
    let received: Vec<Vec<usize>> = thread::scope(|s| {
        for p in 0..producers {
            let q = &q;
            s.spawn(move || {
                for i in 0..per_producer {
                    let mut v = p * per_producer + i;
                    while let Err(back) = q.push(v) {
                        v = back;
                        spin_loop();
                    }
                }
            });
        }
        let handles: Vec<_> = (0..consumers)
            .map(|_| {
                s.spawn(|| {
                    let mut got = Vec::new();
                    while taken.load(Relaxed) < total {
                        match q.pop() {
                            Some(v) => {
                                taken.fetch_add(1, Relaxed);
                                got.push(v);
                            }
                            None => spin_loop(),
                        }
                    }
                    got
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut seen = vec![false; total];
    for v in received.into_iter().flatten() {
        assert!(!seen[v], "duplicate {v}");
        seen[v] = true;
    }
    let lost = seen.iter().filter(|&&b| !b).count();
    assert_eq!(lost, 0, "lost {lost} values");
    println!("producers={producers} consumers={consumers} values={total}: no losses, no duplicates");
}

#[test]
fn one_to_one() {
    run(1, 1, 100_000);
}

#[test]
fn many_to_many() {
    run(4, 4, 50_000);
}

#[test]
fn more_producers() {
    run(8, 2, 25_000);
}

#[test]
fn more_consumers() {
    run(2, 8, 100_000);
}

#[test]
fn drop_frees_remaining() {
    let marker = Arc::new(());
    let q = Queue::new(8);
    for _ in 0..5 {
        q.push(marker.clone()).unwrap();
    }
    drop(q.pop());
    assert_eq!(Arc::strong_count(&marker), 5);
    drop(q);
    assert_eq!(Arc::strong_count(&marker), 1);
}

#[test]
fn full_and_empty() {
    let q = Queue::new(4);
    assert_eq!(q.pop(), None);
    for i in 0..4 {
        q.push(i).unwrap();
    }
    assert_eq!(q.push(99), Err(99));
    assert_eq!((0..4).map(|_| q.pop().unwrap()).collect::<Vec<_>>(), [0, 1, 2, 3]);
    assert_eq!(q.pop(), None);
}
