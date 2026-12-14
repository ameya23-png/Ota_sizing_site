"""generate_dataset.py  (Teammate 2)

Runs N Latin-Hypercube samples through the SPICE engine and writes dataset.csv
(for the MLP surrogate). Columns match the project spec exactly:
    W_in, L_in, W_load, L_load, W_stage2, L_stage2, I_bias, C_c,
    gain_db, gbw_mhz, pm_deg, power_mw, feasible

Usage:  python generate_dataset.py 2000 dataset.csv
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from spice_engine import BOUNDS, NAMES, PENALTY, evaluate_circuit

OUT_COLS = ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "feasible"]


def lhs(n, seed=0):
    d = len(NAMES)
    try:
        from scipy.stats import qmc
        u = qmc.LatinHypercube(d=d, seed=seed).random(n)
    except ImportError:
        rng = np.random.default_rng(seed)
        u = np.stack([(rng.permutation(n) + rng.random(n)) / n for _ in range(d)], axis=1)
    lo = np.array([BOUNDS[k][0] for k in NAMES])
    hi = np.array([BOUNDS[k][1] for k in NAMES])
    return lo + u * (hi - lo)


def main(n=2000, path="dataset.csv", workers=4):
    X = lhs(n)
    t0 = time.time()
    kept = failed = 0
    with open(path, "w", newline="") as fh, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(fh)
        w.writerow(NAMES + OUT_COLS)
        for i, (x, r) in enumerate(zip(X, ex.map(lambda v: evaluate_circuit(v, count=False), X))):
            if r == PENALTY:          # SPICE crashed/did not converge: not valid data, skip
                failed += 1
            else:
                kept += 1
                w.writerow([f"{v:.5g}" for v in x] + [r["gain_db"], r["gbw_mhz"], r["pm_deg"],
                                                       r["power_mw"], int(r["feasible"])])
            if (i + 1) % 50 == 0:
                fh.flush()
                print(f"{i + 1}/{n}  kept={kept} failed={failed}  {time.time() - t0:.0f}s", flush=True)
    print(f"done -> {path}: {kept} valid rows, {failed} failed sims skipped")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000,
         sys.argv[2] if len(sys.argv) > 2 else "dataset.csv")
