# benchmarks.py
import json
import os
import time
import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats.qmc import LatinHypercube, scale

# Swap to `from spice_engine import evaluate_circuit` once Teammate 2 is ready
from spice_engine import evaluate_circuit
from ai_engine import (
    BOUNDS,
    TARGET_GAIN_DB,
    TARGET_PM_DEG,
    TARGET_GBW_MHZ,
    run_acl_bo,
)

SEEDS = [10, 20, 30, 40, 50]
TOTAL_BUDGET = 200


# ---------------------------------------------------------
# 1. BASELINE 1: 200-RUN LATIN HYPERCUBE RANDOM SEARCH
# ---------------------------------------------------------
def run_random_search(bounds: list = BOUNDS, n_runs: int = TOTAL_BUDGET, seed: int = 42) -> dict:
    """Evaluates `n_runs` space-filling LHS samples with no active learning."""
    start_time = time.perf_counter()

    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    sampler = LatinHypercube(d=len(bounds), seed=seed)
    X_samples = scale(sampler.random(n=n_runs), lower_bounds, upper_bounds)

    history = []
    for step, x_vec in enumerate(X_samples, start=1):
        res = evaluate_circuit(x_vec.tolist())
        history.append({"run": step, "phase": "Random_LHS", "x": x_vec.tolist(), **res})

    elapsed_sec = time.perf_counter() - start_time
    feasible_runs = [h for h in history if h["feasible"]]
    best_design = min(feasible_runs, key=lambda h: h["power_mw"]) if feasible_runs else None

    return {
        "history": history,
        "best_design": best_design,
        "elapsed_sec": float(elapsed_sec),
    }


# ---------------------------------------------------------
# 2. BASELINE 2: DIFFERENTIAL EVOLUTION (GENETIC ALGORITHM)
# ---------------------------------------------------------
class _BudgetReached(Exception):
    """Internal signal to stop Differential Evolution cleanly at exact `max_runs`."""


def run_differential_evolution(
    bounds: list = BOUNDS, max_runs: int = TOTAL_BUDGET, seed: int = 42
) -> dict:
    """Wraps scipy.optimize.differential_evolution under a strict simulation budget."""
    start_time = time.perf_counter()
    history = []

    def penalized_objective(x_vec: np.ndarray) -> float:
        if len(history) >= max_runs:
            raise _BudgetReached()

        res = evaluate_circuit(x_vec.tolist())
        run_num = len(history) + 1
        history.append({"run": run_num, "phase": "Diff_Evolution", "x": x_vec.tolist(), **res})

        # Compute positive constraint violations (0 if satisfied)
        v_gain = max(0.0, (TARGET_GAIN_DB - res["gain_db"]) / TARGET_GAIN_DB)
        v_pm = max(0.0, (TARGET_PM_DEG - res["pm_deg"]) / TARGET_PM_DEG)
        v_gbw = max(0.0, (TARGET_GBW_MHZ - res["gbw_mhz"]) / TARGET_GBW_MHZ)
        v_power = max(0.0, (res["power_mw"] - 1.0) / 1.0)
        total_violation = v_gain + v_pm + v_gbw + v_power

        # Feasible designs score <= 1.0; infeasible designs get penalized > 10.0
        if res["feasible"] and total_violation == 0.0:
            return float(res["power_mw"])
        return float(10.0 + 100.0 * total_violation)

    try:
        differential_evolution(
            penalized_objective,
            bounds=bounds,
            maxiter=10,
            popsize=5,
            polish=False,
            seed=seed,
        )
    except _BudgetReached:
        pass

    elapsed_sec = time.perf_counter() - start_time
    feasible_runs = [h for h in history if h["feasible"]]
    best_design = min(feasible_runs, key=lambda h: h["power_mw"]) if feasible_runs else None

    return {
        "history": history,
        "best_design": best_design,
        "elapsed_sec": float(elapsed_sec),
    }


# ---------------------------------------------------------
# 3. METRIC CALCULATOR (M1, M2, M3, M4)
# ---------------------------------------------------------
def calculate_metrics(seed_outputs: list, budget: int = TOTAL_BUDGET) -> dict:
    """
    Computes M1, M2, M3, and M4 across multiple random seeds:
      - M1: Mean runs to first feasible design
      - M2: Mean lowest feasible power achieved within budget (mW)
      - M3: Feasibility yield across 5 seeds (seed success % & sample yield %)
      - M4: Mean execution time (seconds)
    """
    first_feasible_runs = []
    lowest_powers = []
    sample_yields = []
    times = []

    for out in seed_outputs:
        hist = out["history"][:budget]
        times.append(out["elapsed_sec"])

        feasible_entries = [h for h in hist if h["feasible"]]
        sample_yields.append(100.0 * len(feasible_entries) / len(hist))

        if feasible_entries:
            first_feasible_runs.append(feasible_entries[0]["run"])
            lowest_powers.append(min(h["power_mw"] for h in feasible_entries))

    n_seeds = len(seed_outputs)
    seed_success_rate = 100.0 * len(feasible_entries_per_seed := lowest_powers) / n_seeds

    return {
        "M1_runs_to_first_feasible": round(float(np.mean(first_feasible_runs)), 2)
        if first_feasible_runs
        else None,
        "M2_lowest_power_mw": round(float(np.mean(lowest_powers)), 4)
        if lowest_powers
        else None,
        "M2_best_single_power_mw": round(float(np.min(lowest_powers)), 4)
        if lowest_powers
        else None,
        "M3_seed_success_pct": round(float(seed_success_rate), 1),
        "M3_sample_yield_pct": round(float(np.mean(sample_yields)), 2),
        "M4_exec_time_sec": round(float(np.mean(times)), 3),
    }


# ---------------------------------------------------------
# 4. RUN ALL BENCHMARKS & SAVE RESULTS
# ---------------------------------------------------------
def run_all_benchmarks(seeds: list = SEEDS, budget: int = TOTAL_BUDGET) -> dict:
    results = {
        "simulator": "mock" if os.environ.get("SPICE_MOCK") == "1" else "ngspice",
        "seeds": seeds,
        "budget": budget,
        "algorithms": {
            "Random_Search": {"runs": [], "metrics": {}},
            "Differential_Evolution": {"runs": [], "metrics": {}},
            "ACL_BO": {"runs": [], "metrics": {}},
        },
    }

    print(f"Running 5-seed benchmark suite (Budget = {budget} simulations per run)...\n")

    for s in seeds:
        print(f"--- Seed {s} ---")

        rs_out = run_random_search(BOUNDS, n_runs=budget, seed=s)
        results["algorithms"]["Random_Search"]["runs"].append(rs_out)
        print(f"  Random Search          | Time: {rs_out['elapsed_sec']:.3f}s | "
              f"Best Power: {rs_out['best_design']['power_mw'] if rs_out['best_design'] else 'None'}")

        de_out = run_differential_evolution(BOUNDS, max_runs=budget, seed=s)
        results["algorithms"]["Differential_Evolution"]["runs"].append(de_out)
        print(f"  Differential Evolution | Time: {de_out['elapsed_sec']:.3f}s | "
              f"Best Power: {de_out['best_design']['power_mw'] if de_out['best_design'] else 'None'}")

        # ACL-BO: 20 initial LHS samples + 180 active-learning BO steps = 200 total runs
        bo_out = run_acl_bo(
            BOUNDS, n_init=20, n_iter=budget - 20, n_candidates= 1000, seed=s, verbose=False
        )
        results["algorithms"]["ACL_BO"]["runs"].append(bo_out)
        print(f"  ACL-BO (Ours)          | Time: {bo_out['elapsed_sec']:.3f}s | "
              f"Best Power: {bo_out['best_design']['power_mw'] if bo_out['best_design'] else 'None'}\n")

    # Compute M1-M4 summary table
    print("=" * 78)
    print(f"{'Algorithm':<24} | {'M1 (First)':<10} | {'M2 (Power)':<10} | {'M3 (Yield)':<14} | {'M4 (Time)':<9}")
    print("=" * 78)

    for name, data in results["algorithms"].items():
        metrics = calculate_metrics(data["runs"], budget=budget)
        data["metrics"] = metrics
        m1_str = f"{metrics['M1_runs_to_first_feasible']}" if metrics["M1_runs_to_first_feasible"] else "N/A"
        m2_str = f"{metrics['M2_lowest_power_mw']} mW" if metrics["M2_lowest_power_mw"] else "N/A"
        m3_str = f"{metrics['M3_seed_success_pct']}% ({metrics['M3_sample_yield_pct']}%)"
        m4_str = f"{metrics['M4_exec_time_sec']}s"
        print(f"{name:<24} | {m1_str:<10} | {m2_str:<10} | {m3_str:<14} | {m4_str:<9}")

    print("=" * 78)

    with open("benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved full run logs and metrics to 'benchmark_results.json'.")
    return results


if __name__ == "__main__":
    run_all_benchmarks()