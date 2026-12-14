"""pvt_sweeper.py  (Teammate 2)

Test a final sizing vector across Process corners x Temperatures x Supply voltages.
Usage:
    python pvt_sweeper.py W_in L_in W_load L_load W_stage2 L_stage2 I_bias C_c
    python pvt_sweeper.py 20 0.5 10 0.5 40 0.5 10 1.0 --csv pvt_results.csv
"""
import argparse
import csv
import itertools
from concurrent.futures import ThreadPoolExecutor

from spice_engine import NAMES, PENALTY, VDD, evaluate_circuit

CORNERS = ("tt", "ss", "ff")
TEMPS = (-40, 27, 125)
VDD_SCALES = (0.9, 1.0, 1.1)   # 1.8 V +/- 10 %


def sweep_pvt(x, corners=CORNERS, temps=TEMPS, vdd_scales=VDD_SCALES,
              workers=4, csv_path=None):
    """Returns (rows, summary). PVT runs do NOT count toward the 500-call SPICE budget."""
    conds = list(itertools.product(corners, temps, vdd_scales))

    def run(c):
        corner, t, s = c
        r = evaluate_circuit(x, corner, t, VDD * s, count=False)
        return {"corner": corner, "temp_c": t, "vdd": round(VDD * s, 3), **r}

    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(run, conds))

    # failed simulations carry penalty numbers; keep them out of the worst-case figures
    good = [r for r in rows if any(r[k] != v for k, v in PENALTY.items())]

    def worst(fn, key):
        return fn((r[key] for r in good), default=None)

    summary = {
        "n_failed_sims": len(rows) - len(good),
        "n_conditions": len(rows),
        "n_pass": sum(r["feasible"] for r in rows),
        "all_pass": all(r["feasible"] for r in rows),
        "worst_gain_db": worst(min, "gain_db"),
        "worst_gbw_mhz": worst(min, "gbw_mhz"),
        "worst_pm_deg": worst(min, "pm_deg"),
        "worst_power_mw": worst(max, "power_mw"),
    }
    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows, summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("x", type=float, nargs=8, metavar=tuple(NAMES))
    ap.add_argument("--csv", default="pvt_results.csv")
    a = ap.parse_args()
    rows, summ = sweep_pvt(a.x, csv_path=a.csv)
    print(f"{'corner':6} {'T(C)':>5} {'VDD':>5} {'gain':>7} {'gbw':>8} {'pm':>7} {'pwr':>7}  ok")
    for r in rows:
        print(f"{r['corner']:6} {r['temp_c']:>5} {r['vdd']:>5} {r['gain_db']:>7.1f} "
              f"{r['gbw_mhz']:>8.1f} {r['pm_deg']:>7.1f} {r['power_mw']:>7.3f}  "
              f"{'PASS' if r['feasible'] else 'FAIL'}")
    print("\nSUMMARY:", summ)
