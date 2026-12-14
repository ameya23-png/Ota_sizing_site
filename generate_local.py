import csv, numpy as np
from concurrent.futures import ThreadPoolExecutor
from spice_engine import BOUNDS, NAMES, PENALTY, evaluate_circuit

K = 30
OUT = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "feasible"]
rows = list(csv.DictReader(open("good_designs.csv")))
G = np.array([[float(r[k]) for k in NAMES] for r in rows])
lo = np.array([BOUNDS[k][0] for k in NAMES]); hi = np.array([BOUNDS[k][1] for k in NAMES])
rng = np.random.default_rng(21)
base = np.repeat(G, K, axis=0)
sigma = rng.uniform(0.03, 0.15, size=(len(base), 1))
X = np.clip(base * np.exp(rng.normal(0, 1, base.shape) * sigma), lo, hi)

with ThreadPoolExecutor(4) as ex:
    R = list(ex.map(lambda x: evaluate_circuit(x, count=False), X))
kept = [(x, r) for x, r in zip(X, R) if r != PENALTY]
with open("dataset_local.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(NAMES + OUT)
    for x, r in kept:
        w.writerow([f"{v:.5g}" for v in x] + [r["gain_db"], r["gbw_mhz"], r["pm_deg"], r["power_mw"], int(r["feasible"])])
allrows = list(csv.reader(open("dataset.csv")))
for f in ("dataset_focus.csv", "dataset_local.csv"):
    allrows += list(csv.reader(open(f)))[1:]
with open("dataset_all.csv", "w", newline="") as fh:
    csv.writer(fh).writerows(allrows)
print(f"local: {len(kept)} valid rows, {sum(r['feasible'] for _, r in kept)} feasible")
print(f"dataset_all.csv: {len(allrows) - 1} rows total")
