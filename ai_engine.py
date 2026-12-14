# ai_engine.py
import csv
import os
import time
import warnings
import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import LatinHypercube, scale
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.exceptions import ConvergenceWarning

from spice_engine import (
    BOUNDS as SPICE_BOUNDS_DICT,
    NAMES,
    SPECS,
    evaluate_circuit,
    get_call_count,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------------------------------------------------
# 1. DESIGN BOUNDS & SPECS (Synced directly with spice_engine.py)
# Variable order: [W_in, L_in, W_load, L_load, W_stage2, L_stage2, I_bias, C_c]
# ---------------------------------------------------------
BOUNDS = [SPICE_BOUNDS_DICT[name] for name in NAMES]

TARGET_GAIN_DB = SPECS["gain_db"]
TARGET_PM_DEG = SPECS["pm_deg"]
TARGET_GBW_MHZ = SPECS["gbw_mhz"]
TARGET_POWER_MW = SPECS["power_mw"]


# ---------------------------------------------------------
# 2. NORMALIZATION & CONSTRAINT PENALTY FORMULATOR
# ---------------------------------------------------------
def normalize_X(X: np.ndarray, bounds: list) -> np.ndarray:
    """Scales design vectors from physical units into [0, 1]^d for GP stability."""
    low = np.array([b[0] for b in bounds], dtype=float)
    high = np.array([b[1] for b in bounds], dtype=float)
    return (X - low) / (high - low)


def compute_constraint_penalties(result: dict) -> np.ndarray:
    """
    Continuous normalized constraint penalty formulator across all 4 specs:
      c_i(x) <= 0 means the constraint is SATISFIED.
      c_i(x) >  0 means the constraint is VIOLATED.
    """
    c1_gain = (TARGET_GAIN_DB - result["gain_db"]) / TARGET_GAIN_DB
    c2_pm = (TARGET_PM_DEG - result["pm_deg"]) / TARGET_PM_DEG
    c3_gbw = (TARGET_GBW_MHZ - result["gbw_mhz"]) / TARGET_GBW_MHZ
    c4_power = (result["power_mw"] - TARGET_POWER_MW) / TARGET_POWER_MW
    return np.array([c1_gain, c2_pm, c3_gbw, c4_power], dtype=float)


# ---------------------------------------------------------
# 3. INITIALIZER & WARM-START LOADER
# ---------------------------------------------------------
def generate_initial_samples(bounds: list, n_samples: int = 20, seed: int | None = 42) -> np.ndarray:
    """Generates `n_samples` evenly spread starting vectors across `bounds`."""
    num_dims = len(bounds)
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]

    sampler = LatinHypercube(d=num_dims, seed=seed)
    unit_samples = sampler.random(n=n_samples)
    return scale(unit_samples, lower_bounds, upper_bounds)


def load_warm_start_data(
    csv_path: str, max_points: int = 200, seed: int = 42
) -> tuple[list, list, list, float | None]:
    """
    Selects up to `max_points` informative prior designs from Teammate 2's dataset
    so the GP surrogates learn the feasible boundary at zero live SPICE cost:
      - Up to 50% lowest-power feasible designs (maps the Pareto front)
      - Up to 25% smallest-violation infeasible designs (maps the pass/fail cliff)
      - Remaining 25% diverse global background points (prevents overconfidence)
    """
    rng = np.random.default_rng(seed)
    feas_rows, infeas_rows = [], []

    with open(csv_path, "r", newline="") as fh:
        for row in csv.DictReader(fh):
            x = np.array([float(row[k]) for k in NAMES], dtype=float)
            res = {
                "gain_db": float(row["gain_db"]),
                "pm_deg": float(row["pm_deg"]),
                "gbw_mhz": float(row["gbw_mhz"]),
                "power_mw": float(row["power_mw"]),
                "feasible": bool(int(float(row["feasible"]))),
            }
            pen = compute_constraint_penalties(res)
            viol = float(np.sum(np.maximum(0.0, pen)))
            item = (x, res["power_mw"], pen, viol)
            if res["feasible"]:
                feas_rows.append(item)
            else:
                infeas_rows.append(item)

    feas_rows.sort(key=lambda t: t[1])    # lowest power first
    infeas_rows.sort(key=lambda t: t[3])  # closest to feasibility boundary first

    n_feas = min(len(feas_rows), max_points // 2)
    rem = max_points - n_feas
    n_near = min(len(infeas_rows), rem // 2)
    n_bg = min(max(0, len(infeas_rows) - n_near), rem - n_near)

    selected = list(feas_rows[:n_feas]) + list(infeas_rows[:n_near])
    if n_bg > 0:
        bg_idx = rng.choice(len(infeas_rows) - n_near, size=n_bg, replace=False) + n_near
        selected += [infeas_rows[i] for i in bg_idx]

    X_prior = [t[0] for t in selected]
    y_prior = [t[1] for t in selected]
    C_prior = [t[2] for t in selected]
    best_prior_power = feas_rows[0][1] if feas_rows else None
    return X_prior, y_prior, C_prior, best_prior_power


# ---------------------------------------------------------
# 4. GAUSSIAN PROCESS SURROGATE & ACQUISITION FUNCTION (cEI)
# ---------------------------------------------------------
def build_gp_model(seed: int | None = 42) -> GaussianProcessRegressor:
    """Creates a Matern-5/2 Gaussian Process surrogate model."""
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
    return GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=1,
        normalize_y=True,
        random_state=seed,
    )


def constrained_expected_improvement(
    X_cand_norm: np.ndarray,
    gp_power: GaussianProcessRegressor,
    gp_constraints: list,
    best_feasible_power: float | None,
    xi: float = 0.01,
) -> np.ndarray:
    """
    Computes Constrained Expected Improvement (cEI) = EI(x) * PoF(x).
    - If no feasible circuit is known yet, maximizes Probability of Feasibility (PoF).
    """
    pof = np.ones(len(X_cand_norm), dtype=float)
    for gp_c in gp_constraints:
        mu_c, sigma_c = gp_c.predict(X_cand_norm, return_std=True)
        sigma_c = np.maximum(sigma_c, 1e-9)
        pof *= norm.cdf(-mu_c / sigma_c)

    if best_feasible_power is None:
        return pof

    mu_p, sigma_p = gp_power.predict(X_cand_norm, return_std=True)
    sigma_p = np.maximum(sigma_p, 1e-9)

    improvement = best_feasible_power - mu_p - xi
    Z = improvement / sigma_p
    ei = improvement * norm.cdf(Z) + sigma_p * norm.pdf(Z)
    ei = np.maximum(ei, 0.0)

    return ei * pof


# ---------------------------------------------------------
# 5. MAIN ACL-BO OPTIMIZATION LOOP
# ---------------------------------------------------------
def run_acl_bo(
    bounds: list = BOUNDS,
    n_init: int = 20,
    n_iter: int = 130,
    n_candidates: int = 5000,
    warm_start_csv: str | None = None,
    warm_start_points: int = 200,
    seed: int | None = 42,
    verbose: bool = True,
) -> dict:
    """
    Runs Active-Learning Constrained Bayesian Optimization.
    - Pass `warm_start_csv="dataset_all.csv"` (with `n_init=0`) to warm-start from
      Teammate 2's pre-simulated dataset and spend 100% of live calls on BO refinement.
    - Leave `warm_start_csv=None` for cold-start benchmarking.
    """
    start_time = time.perf_counter()
    if seed is None:
        seed = int(np.random.default_rng().integers(0, 1_000_000))
    rng = np.random.default_rng(seed)

    X_evaluated = []
    y_power = []
    C_penalties = []
    history = []
    prior_best_power = None

    # Optional Warm-Start from pre-simulated CSV (0 live SPICE calls)
    if warm_start_csv and os.path.exists(warm_start_csv):
        X_prior, y_prior, C_prior, prior_best_power = load_warm_start_data(
            warm_start_csv, max_points=warm_start_points, seed=seed
        )
        X_evaluated.extend(X_prior)
        y_power.extend(y_prior)
        C_penalties.extend(C_prior)
        if verbose:
            print(f"[Warm-Start] Loaded {len(X_prior)} prior designs from '{warm_start_csv}' "
                  f"(Best prior feasible power = {prior_best_power} mW)")

    # --- Phase A: Space-Filling Initial Samples (skipped if n_init=0) ---
    if n_init > 0:
        init_samples = generate_initial_samples(bounds, n_samples=n_init, seed=seed)
        for step, x_vec in enumerate(init_samples, start=1):
            res = evaluate_circuit(x_vec.tolist())
            penalties = compute_constraint_penalties(res)

            X_evaluated.append(x_vec)
            y_power.append(res["power_mw"])
            C_penalties.append(penalties)
            history.append({"run": step, "phase": "LHS_Init", "x": x_vec.tolist(), **res})

            if verbose:
                print(f"[Init {step:03d}/{n_init}] Gain={res['gain_db']:5.1f}dB | "
                      f"PM={res['pm_deg']:5.1f}° | GBW={res['gbw_mhz']:5.1f}MHz | "
                      f"Power={res['power_mw']:.4f}mW | Feasible={res['feasible']}")

    # --- Phase B: Active-Learning Bayesian Optimization Loop ---
    lower_bounds = [b[0] for b in bounds]
    upper_bounds = [b[1] for b in bounds]
    total_live_runs = n_init + n_iter

    for it in range(1, n_iter + 1):
        run_num = n_init + it
        X_arr = np.array(X_evaluated)
        X_norm = normalize_X(X_arr, bounds)
        y_arr = np.array(y_power)
        C_arr = np.array(C_penalties)

        # Best feasible power across both prior warm-start data and live evaluations
        live_feasible = [h["power_mw"] for h in history if h["feasible"]]
        candidates_best = list(live_feasible)
        if prior_best_power is not None:
            candidates_best.append(prior_best_power)
        best_feasible_power = float(min(candidates_best)) if candidates_best else None

        # Fit 1 GP for Power + 4 GPs for normalized constraints
        gp_power = build_gp_model(seed=seed + it)
        gp_power.fit(X_norm, y_arr)

        gp_constraints = []
        for c_idx in range(C_arr.shape[1]):
            gp_c = build_gp_model(seed=seed + it + (c_idx + 1) * 100)
            gp_c.fit(X_norm, C_arr[:, c_idx])
            gp_constraints.append(gp_c)

        # Mix global LHS candidates (70%) + local perturbations around best design (30%)
        n_global = int(n_candidates * 0.7)
        n_local = n_candidates - n_global
        cand_sampler = LatinHypercube(d=len(bounds), seed=int(rng.integers(0, 1_000_000)))
        X_cand_norm = cand_sampler.random(n=n_global)

        if best_feasible_power is not None and n_local > 0:
            best_idx = int(np.argmin(np.where(
                np.all(C_arr <= 0.0, axis=1), y_arr, np.inf
            )))
            best_x_norm = X_norm[best_idx]
            local_noise = rng.normal(0.0, 0.06, size=(n_local, len(bounds)))
            X_local_norm = np.clip(best_x_norm + local_noise, 0.0, 1.0)
            X_cand_norm = np.vstack([X_cand_norm, X_local_norm])

        acq_scores = constrained_expected_improvement(
            X_cand_norm, gp_power, gp_constraints, best_feasible_power
        )

        best_cand_norm = X_cand_norm[np.argmax(acq_scores)]
        next_x = scale(best_cand_norm.reshape(1, -1), lower_bounds, upper_bounds)[0]

        # Query simulator on the chosen point
        res = evaluate_circuit(next_x.tolist())
        penalties = compute_constraint_penalties(res)

        X_evaluated.append(next_x)
        y_power.append(res["power_mw"])
        C_penalties.append(penalties)
        history.append({"run": run_num, "phase": "ACL_BO", "x": next_x.tolist(), **res})

        if verbose:
            print(f"[BO   {run_num:03d}/{total_live_runs}] Gain={res['gain_db']:5.1f}dB | "
                  f"PM={res['pm_deg']:5.1f}° | GBW={res['gbw_mhz']:5.1f}MHz | "
                  f"Power={res['power_mw']:.4f}mW | Feasible={res['feasible']}")
        elif run_num % 30 == 0 or run_num == total_live_runs:
            print(f"    ... ACL-BO progress: {run_num}/{total_live_runs} runs")

    elapsed_sec = time.perf_counter() - start_time

    feasible_runs = [h for h in history if h["feasible"]]
    best_design = min(feasible_runs, key=lambda h: h["power_mw"]) if feasible_runs else None

    return {
        "history": history,
        "best_design": best_design,
        "elapsed_sec": elapsed_sec,
    }

if __name__ == "__main__":
    # To test without ngspice, set SPICE_MOCK=1 in the shell. Never force it here.

    is_mock = os.environ.get("SPICE_MOCK") == "1"
    use_warm_start = (not is_mock) and os.path.exists("dataset_all.csv")

    output = run_acl_bo(
        n_init=0 if use_warm_start else 20,
        n_iter=150 if use_warm_start else 130,
        n_candidates=5000,
        warm_start_csv="dataset_all.csv" if use_warm_start else None,
        seed=None,
        verbose=True,
    )

    print("\n--- Optimization Complete ---")
    print(f"Total Time: {output['elapsed_sec']:.2f} seconds | Live SPICE calls: {get_call_count()}")
    if output["best_design"]:
        bd = output["best_design"]
        print(f"Best Live Feasible Design (Run #{bd['run']}): "
              f"Power = {bd['power_mw']} mW | Gain = {bd['gain_db']} dB | "
              f"PM = {bd['pm_deg']}° | GBW = {bd['gbw_mhz']} MHz")
        print("Sizing vector [W_in, L_in, W_load, L_load, W_stage2, L_stage2, I_bias, C_c]:")
        print([round(v, 5) for v in bd["x"]])
    else:
        print("No feasible design found within live budget.")