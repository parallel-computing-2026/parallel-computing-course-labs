import os
import sys
import time

import numpy as np
import ray

ROWS = 8_000_000
CATS = 10
HERE = os.path.dirname(os.path.abspath(__file__))
FLAG = os.path.join(HERE, "crashed.flag")


@ray.remote(max_retries=3)
def process_chunk(i, crash):
    rng = np.random.default_rng(i)
    cat = rng.integers(0, CATS, ROWS)
    val = rng.random(ROWS) * 100
    if crash and i == 0 and not os.path.exists(FLAG):
        open(FLAG, "w").close()
        print(f"worker {os.getpid()} crashed on chunk {i}")
        os._exit(1)
    keep = val > 50
    sums = np.bincount(cat[keep], weights=val[keep], minlength=CATS)
    counts = np.bincount(cat[keep], minlength=CATS)
    return sums, counts


@ray.remote
def warmup():
    time.sleep(1)


def main():
    workers = int(sys.argv[1])
    chunks = int(sys.argv[2])
    crash = "--crash" in sys.argv
    if os.path.exists(FLAG):
        os.remove(FLAG)

    ray.init(num_cpus=workers)
    ray.get([warmup.remote() for _ in range(workers)])

    start = time.perf_counter()
    futures = [process_chunk.remote(i, crash) for i in range(chunks)]
    results = ray.get(futures)
    elapsed = time.perf_counter() - start

    sums = sum(r[0] for r in results)
    counts = sum(r[1] for r in results)
    print(f"data: {chunks * ROWS * 16 / 1e9:.1f} GB, workers: {workers}")
    print("mean value > 50 per category:", np.round(sums / counts, 4))
    print(f"time: {elapsed:.2f} s")

    ray.timeline(filename=os.path.join(HERE, "timeline.json"))
    ray.shutdown()


if __name__ == "__main__":
    main()
