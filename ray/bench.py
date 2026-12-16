import os
import re
import subprocess
import sys

import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
chunks = sys.argv[1] if len(sys.argv) > 1 else "80"
workers = [1, 2, 4, 8]
times = []
for w in workers:
    out = subprocess.run([sys.executable, "main.py", str(w), chunks], cwd=HERE, capture_output=True, text=True, check=True).stdout
    times.append(float(re.search(r"time: ([\d.]+)", out).group(1)))
    print(f"workers={w} time={times[-1]:.2f}s speedup={times[0] / times[-1]:.2f}")

plt.plot(workers, [times[0] / t for t in times], "o-", label="measured")
plt.plot(workers, workers, "--", label="ideal")
plt.xlabel("workers")
plt.ylabel("speedup")
plt.legend()
plt.savefig(os.path.join(HERE, "speedup.png"))
