import csv, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from spice_engine import BOUNDS, NAMES, PENALTY, evaluate_circuit

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
OUT = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "feasible"]

rows = list(csv.DictReader(open("good_designs.csv")))
good = [r for r in rows if r["feasible"] == "1"] or rows[:10]
G = np.array([[float(r[k]) for k in NAMES] for r in good])
blo = np.array([BOUNDS[k][0] for k in NAMES]); bhi = np.array([BOUNDS[k][1] for k in NAMES])
lo = np.maximum(G.min(0) * 0.6, blo); hi = np.minimum(G.max(0) * 1.6, bhi)
print("focus box built from", len(good), "good designs:")
for k, a, b in zip(NAMES, lo, hi):
    print(f"  {k:9s} {a:8.3f} .. {b:8.3f}")

try:
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=8, seed=11).random(N)
except ImportError:
    rng = np.random.default_rng(11)
    u = np.stack([(rng.permutation(N) + rng.random(N)) / N for _ in range(8)], axis=1)
X = lo + u * (hi - lo)

with ThreadPoolExecutor(4) as ex:
    R = list(ex.map(lambda x: evaluate_circuit(x, count=False), X))
kept = [(x, r) for x, r in zip(X, R) if r != PENALTY]
with open("dataset_focus.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(NAMES + OUT)
    for x, r in kept:
        w.writerow([f"{v:.5g}" for v in x] + [r["gain_db"], r["gbw_mhz"], r["pm_deg"], r["power_mw"], int(r["feasible"])])
base = list(csv.reader(open("dataset.csv")))
foc = list(csv.reader(open("dataset_focus.csv")))[1:]
with open("dataset_all.csv", "w", newline="") as fh:
    csv.writer(fh).writerows(base + foc)
print(f"focus: {len(kept)} valid rows, {sum(r['feasible'] for _, r in kept)} feasible")
print(f"dataset_all.csv: {len(base) - 1 + len(foc)} rows total")
