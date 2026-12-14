import csv, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from spice_engine import evaluate_circuit, NAMES, BOUNDS

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
rng = np.random.default_rng(7)
lo = np.array([BOUNDS[k][0] for k in NAMES]); hi = np.array([BOUNDS[k][1] for k in NAMES])

def score(r):
    return (max(0, (60 - r["gain_db"]) / 60) + max(0, (50 - r["gbw_mhz"]) / 50)
            + max(0, (60 - r["pm_deg"]) / 60) + max(0, (r["power_mw"] - 1.0) / 1.0))

def run(X):
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(lambda x: evaluate_circuit(x, count=False), X))

X = lo + rng.random((N, 8)) * (hi - lo)
R = run(X)
for rnd in range(8):
    sc = np.array([score(r) for r in R])
    best = X[np.argsort(sc)[:8]]
    sigma = 0.12 * (1 - rnd / 10)
    Y = np.clip(np.repeat(best, 10, axis=0) * np.exp(rng.normal(0, sigma, (80, 8))), lo, hi)
    X = np.vstack([X, Y]); R += run(Y)
    print(f"round {rnd + 1}: best score {sc.min():.4f}, feasible so far {sum(r['feasible'] for r in R)}", flush=True)
sc = np.array([score(r) for r in R])
order = np.argsort(sc)[:50]
with open("good_designs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(NAMES + ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "feasible"])
    for i in order:
        w.writerow([round(float(v), 4) for v in X[i]] + [R[i][k] for k in ("gain_db", "gbw_mhz", "pm_deg", "power_mw")] + [int(R[i]["feasible"])])
print(f"{len(R)} sims, {sum(r['feasible'] for r in R)} feasible. 3 best designs:")
for i in order[:3]:
    print([round(float(v), 3) for v in X[i]], R[i])
