# plotting.py
import json
import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_FILE = "benchmark_results.json"
PLOTS_DIR = "plots"

ALGO_STYLES = {
    "Random_Search": {"label": "Random Search (LHS)", "color": "#7f8c8d", "ls": "--"},
    "Differential_Evolution": {"label": "Differential Evolution (GA)", "color": "#e67e22", "ls": "-."},
    "ACL_BO": {"label": "ACL-BO (Ours)", "color": "#2980b9", "ls": "-"},
}


def load_results(filepath: str = RESULTS_FILE) -> dict:
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Could not find '{filepath}'. Run benchmarks.py first to generate it."
        )
    with open(filepath, "r") as f:
        return json.load(f)


def compute_best_so_far_matrix(runs: list, budget: int, ceiling: float = 1.0) -> np.ndarray:
    """
    Returns a (n_seeds, budget) matrix of the lowest feasible power found
    up to each run t. Seeds that have not yet found a feasible design are
    capped at the 1.0 mW spec ceiling so the mean curve is strictly non-increasing.
    """
    matrix = np.full((len(runs), budget), ceiling, dtype=float)
    for s_idx, run_data in enumerate(runs):
        best_power = ceiling
        for step_idx, entry in enumerate(run_data["history"][:budget]):
            if entry["feasible"] and entry["power_mw"] < best_power:
                best_power = entry["power_mw"]
            matrix[s_idx, step_idx] = best_power
    return matrix


def plot_convergence_curve(data: dict, out_dir: str) -> None:
    """Plot 1: Monotonic 5-seed mean ± 1 std power convergence curve."""
    budget = data["budget"]
    x_runs = np.arange(1, budget + 1)

    fig, ax = plt.subplots(figsize=(8.5, 5))

    for algo_key, style in ALGO_STYLES.items():
        runs = data["algorithms"][algo_key]["runs"]
        mat = compute_best_so_far_matrix(runs, budget, ceiling=1.0)

        mean_curve = np.mean(mat, axis=0)
        std_curve = np.std(mat, axis=0)

        ax.plot(
            x_runs, mean_curve,
            label=style["label"], color=style["color"],
            linestyle=style["ls"], linewidth=2.2
        )
        ax.fill_between(
            x_runs,
            np.maximum(0.55, mean_curve - std_curve),
            np.minimum(1.02, mean_curve + std_curve),
            color=style["color"], alpha=0.14
        )

    ax.axhline(1.0, color="#c0392b", linestyle=":", linewidth=1.1, label="Max Power Limit (1.0 mW)")
    ax.axvline(20, color="#34495e", linestyle=":", linewidth=1.3, label="End of LHS Init (Run 20)")
    ax.set_title("Power Minimization Convergence (5-Seed Mean ± 1 Std)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Circuit Simulation Run", fontsize=11)
    ax.set_ylabel("Best Feasible Power (mW) — Lower is Better", fontsize=11)
    ax.set_xlim(1, budget)
    ax.set_ylim(min(0.58, ax.dataLim.y0 - 0.02), 1.03)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "1_convergence_curve.png"), dpi=300)
    plt.close()


def _extract_seed_metric_arrays(runs: list, budget: int) -> tuple[list, list, list]:
    """Computes per-seed M1, M2, and M3 lists so we can plot ±1 Std error bars."""
    m1_list, m2_list, m3_list = [], [], []
    for out in runs:
        hist = out["history"][:budget]
        feas = [h for h in hist if h["feasible"]]
        m3_list.append(100.0 * len(feas) / len(hist))
        if feas:
            m1_list.append(feas[0]["run"])
            m2_list.append(min(h["power_mw"] for h in feas))
    return m1_list, m2_list, m3_list


def plot_metrics_comparison(data: dict, out_dir: str) -> None:
    """Plot 2: Bar charts with ±1 Std error bars for M1, M2, and M3."""
    budget = data["budget"]
    algo_keys = list(ALGO_STYLES.keys())
    labels = ["Random\nSearch", "Differential\nEvolution", "ACL-BO\n(Ours)"]
    colors = [ALGO_STYLES[k]["color"] for k in algo_keys]

    m1_means, m1_stds = [], []
    m2_means, m2_stds = [], []
    m3_means, m3_stds = [], []

    for k in algo_keys:
        m1_arr, m2_arr, m3_arr = _extract_seed_metric_arrays(data["algorithms"][k]["runs"], budget)
        m1_means.append(np.mean(m1_arr) if m1_arr else np.nan)
        m1_stds.append(np.std(m1_arr) if m1_arr else np.nan)
        m2_means.append(np.mean(m2_arr) if m2_arr else np.nan)
        m2_stds.append(np.std(m2_arr) if m2_arr else np.nan)
        m3_means.append(np.mean(m3_arr))
        m3_stds.append(np.std(m3_arr))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.5))

    panels = [
        (axes[0], m1_means, m1_stds, "M1: Runs to First Feasible\n(Lower is Better)", "Simulations", "{:.1f}"),
        (axes[1], m2_means, m2_stds, "M2: Mean Lowest Power\n(Lower is Better)", "Power (mW)", "{:.3f}"),
        (axes[2], m3_means, m3_stds, "M3: Feasibility Yield\n(Higher is Better)", "Feasible Samples (%)", "{:.1f}%"),
    ]

    for ax, means, stds, title, ylabel, fmt in panels:
        missing = [bool(np.isnan(m)) for m in means]
        means, stds = np.nan_to_num(means), np.nan_to_num(stds)
        bars = ax.bar(
            labels, means, yerr=stds, capsize=5,
            color=colors, width=0.55, edgecolor="#2c3e50", linewidth=0.8,
            error_kw={"elinewidth": 1.3, "ecolor": "#2c3e50"}
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        top_edge = max(m + s for m, s in zip(means, stds))
        top_edge = top_edge or 1.0
        ax.set_ylim(0, top_edge * 1.22)
        for bar, mean_v, std_v, none_found in zip(bars, means, stds, missing):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean_v + std_v + top_edge * 0.03,
                "N/A" if none_found else fmt.format(mean_v), ha="center", va="bottom", fontsize=9.5, fontweight="bold"
            )

    fig.suptitle("Benchmark Metric Scorecard (5-Seed Mean ± 1 Std, 200-Run Budget)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "2_metrics_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def plot_cumulative_feasible(data: dict, out_dir: str) -> None:
    """Plot 3: Auto-scaled cumulative feasible designs discovered vs. simulation run."""
    budget = data["budget"]
    x_runs = np.arange(1, budget + 1)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    max_y = 0.0

    for algo_key, style in ALGO_STYLES.items():
        runs = data["algorithms"][algo_key]["runs"]
        cum_matrix = np.zeros((len(runs), budget), dtype=float)

        for s_idx, run_data in enumerate(runs):
            flags = [1.0 if h["feasible"] else 0.0 for h in run_data["history"][:budget]]
            cum_matrix[s_idx, :] = np.cumsum(flags)

        mean_cum = np.mean(cum_matrix, axis=0)
        std_cum = np.std(cum_matrix, axis=0)
        max_y = max(max_y, float(np.max(mean_cum + std_cum)))

        ax.plot(
            x_runs, mean_cum,
            label=style["label"], color=style["color"],
            linestyle=style["ls"], linewidth=2.2
        )
        ax.fill_between(
            x_runs, np.maximum(0.0, mean_cum - std_cum), mean_cum + std_cum,
            color=style["color"], alpha=0.15
        )

    ax.axvline(20, color="#34495e", linestyle=":", linewidth=1.3, label="End of LHS Init (Run 20)")
    ax.set_title("Cumulative Feasible Circuits Discovered (5-Seed Mean ± 1 Std)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Circuit Simulation Run", fontsize=11)
    ax.set_ylabel("Total Feasible Designs Found — Higher is Better", fontsize=11)
    ax.set_xlim(1, budget)
    ax.set_ylim(0, max_y * 1.12)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True, fontsize=9.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "3_cumulative_feasible.png"), dpi=300)
    plt.close()


def plot_ota_tradeoffs(data: dict, out_dir: str) -> None:
    """Plot 4: ACL-BO design space exploration with shaded feasible regions."""
    bo_run = data["algorithms"]["ACL_BO"]["runs"][0]
    history = bo_run["history"]
    best = bo_run["best_design"]

    feas = [h for h in history if h["feasible"]]
    infeas = [h for h in history if not h["feasible"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # --- Panel A: Bandwidth vs. Phase Margin ---
    x1 = max([88.0] + [h["gbw_mhz"] * 1.05 for h in history])
    y1 = max([90.0] + [h["pm_deg"] + 3 for h in history])
    y0 = min([25.0] + [h["pm_deg"] - 3 for h in history])
    ax1.fill([50, x1, x1, 50], [60, 60, y1, y1], color="#27ae60", alpha=0.08, label="Feasible Spec Zone")
    ax1.scatter(
        [max(0.0, h["gbw_mhz"]) for h in infeas], [h["pm_deg"] for h in infeas],
        c="#bdc3c7", alpha=0.65, s=30, label="Infeasible"
    )
    ax1.scatter(
        [h["gbw_mhz"] for h in feas], [h["pm_deg"] for h in feas],
        c="#27ae60", alpha=0.85, s=42, edgecolors="#1e8449", linewidth=0.5, label="Feasible"
    )
    if best:
        ax1.scatter(
            [best["gbw_mhz"]], [best["pm_deg"]],
            c="#f1c40f", s=220, marker="*", edgecolors="#2c3e50", linewidth=1.0,
            zorder=5, label=f"Best ({best['power_mw']} mW)"
        )

    ax1.axvline(50.0, color="#c0392b", linestyle="--", linewidth=1.2, label="GBW ≥ 50 MHz")
    ax1.axhline(60.0, color="#8e44ad", linestyle="--", linewidth=1.2, label="PM ≥ 60°")
    ax1.set_xlim(-2, x1)
    ax1.set_ylim(y0, y1)
    ax1.set_title("Speed vs. Stability Trade-Off (ACL-BO)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Unity-Gain Bandwidth — GBW (MHz)", fontsize=10.5)
    ax1.set_ylabel("Phase Margin — PM (°)", fontsize=10.5)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8.2, loc="lower right")

    # --- Panel B: Power vs. DC Gain ---
    px1 = max([1.3] + [h["power_mw"] * 1.05 for h in history if h["power_mw"] < 5])
    g1 = max([93.0] + [h["gain_db"] + 3 for h in history])
    g0 = min([45.0] + [h["gain_db"] - 3 for h in history])
    ax2.fill([0, 1, 1, 0], [60, 60, g1, g1], color="#2980b9", alpha=0.08, label="Feasible Spec Zone")
    ax2.scatter(
        [h["power_mw"] for h in infeas], [h["gain_db"] for h in infeas],
        c="#bdc3c7", alpha=0.65, s=30, label="Infeasible"
    )
    ax2.scatter(
        [h["power_mw"] for h in feas], [h["gain_db"] for h in feas],
        c="#2980b9", alpha=0.85, s=42, edgecolors="#1b4f72", linewidth=0.5, label="Feasible"
    )
    if best:
        ax2.scatter(
            [best["power_mw"]], [best["gain_db"]],
            c="#f1c40f", s=220, marker="*", edgecolors="#2c3e50", linewidth=1.0,
            zorder=5, label=f"Best ({best['power_mw']} mW)"
        )

    ax2.axvline(1.0, color="#c0392b", linestyle="--", linewidth=1.2, label="Power ≤ 1.0 mW")
    ax2.axhline(60.0, color="#8e44ad", linestyle="--", linewidth=1.2, label="Gain ≥ 60 dB")
    ax2.set_xlim(0, px1)
    ax2.set_ylim(g0, g1)
    ax2.set_title("Power vs. DC Gain Trade-Off (ACL-BO)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Power Dissipation (mW)", fontsize=10.5)
    ax2.set_ylabel("DC Open-Loop Gain (dB)", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(f"ACL-BO Circuit Exploration (Seed {data['seeds'][0]})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "4_ota_tradeoffs.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    data = load_results(RESULTS_FILE)

    plot_convergence_curve(data, PLOTS_DIR)
    plot_metrics_comparison(data, PLOTS_DIR)
    plot_cumulative_feasible(data, PLOTS_DIR)
    plot_ota_tradeoffs(data, PLOTS_DIR)

    print(f"All 4 upgraded plots saved cleanly to '{PLOTS_DIR}/'.")


if __name__ == "__main__":
    main()