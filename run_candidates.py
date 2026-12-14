"""run_candidates.py: run a CSV of candidate designs through REAL SPICE.
Usage:  python run_candidates.py candidates.csv results.csv
candidates.csv needs the header  W_in,L_in,W_load,L_load,W_stage2,L_stage2,I_bias,C_c  (one design per row).
results.csv gets the same 8 columns + gain_db,gbw_mhz,pm_deg,power_mw,feasible.
Every design counts as 1 SPICE call (the project budget is < 500)."""
import csv, sys
from concurrent.futures import ThreadPoolExecutor
from spice_engine import NAMES, evaluate_circuit, get_call_count

rows = list(csv.DictReader(open(sys.argv[1])))
X = [[float(r[k]) for k in NAMES] for r in rows]
with ThreadPoolExecutor(4) as ex:
    R = list(ex.map(evaluate_circuit, X))
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(NAMES + ["gain_db", "gbw_mhz", "pm_deg", "power_mw", "feasible"])
    for x, r in zip(X, R):
        w.writerow(x + [r["gain_db"], r["gbw_mhz"], r["pm_deg"], r["power_mw"], int(r["feasible"])])
print(f"{len(X)} designs run, SPICE calls used: {get_call_count()}, feasible: {sum(r['feasible'] for r in R)}")
