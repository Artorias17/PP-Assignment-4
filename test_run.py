import subprocess
import re
import os
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "8"

results = []

for i in range(10):
    out = subprocess.run(["./matmul", str(i)], capture_output=True, text=True).stdout
    print(out, end="\n")
    header = re.search(r"^Case (\d+) \((\d+x\d+x\d+)\)", out, re.MULTILINE)
    timings = {"Test Case": int(header.group(1)), "Dimensions (m x n x p)": header.group(2)}
    for m in re.finditer(r"^(\w+) (time|speedup): ([\d.e+-]+)", out, re.MULTILINE):
        label, kind, value = m.group(1), m.group(2), float(m.group(3))
        key = f"{label} Time (s)" if kind == "time" else f"{label} Speedup"
        timings[key] = value if kind == "time" else f"{value}x"
    results.append(timings)
    
df = pd.DataFrame(results).to_markdown("timing_results.md", index=False)