"""results/papers 의 json 으로 세 논문 비교의 그림을 docs/figures 에 그린다.

    python -m vsim.experiments.papers.figures
    python -m vsim.experiments.papers.figures --only zhang dallas
"""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vsim.experiments.figures import AQUA, BLUE, GRID, INK2, ORANGE, YELLOW, load, save  # noqa: E402

GREY, PURPLE = "#9aa0a6", "#7b61c9"
NOTE = "Assumed vehicle and soil values, simulation only."


def fig_zhang() -> None:
    d = load("papers", "zhang.json")
    col = dict(kin=GREY, nikitin=YELLOW, separate=AQUA, noslip=ORANGE, coupled=BLUE)
    lab = dict(kin="kinematic", nikitin="Nikitin (empirical)", separate="separate forces", noslip="shear, no long. slip",
               coupled="coupled shear")
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.2), gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.0]))
    st = [q for q in d["steady"] if abs(q["v"] * 3.6 - 10.0) < 1e-6]
    R = np.array([q["R"] for q in st])
    ax[0].plot(R, np.array([q["Mr"] for q in st]) / 1e3, "o-", color="#191919", lw=2.2, label="simulated vehicle")
    for k in ("coupled", "noslip", "nikitin"):
        ax[0].plot(R, np.array([q[f"Mr_{k}"] for q in st]) / 1e3, "-", color=col[k], lw=1.8, label=lab[k])
    ax[0].set(xlabel="turning radius [m]", ylabel="turning resistance moment [kN m]", title="Steady turn at 10 km/h")
    ax[0].grid(color=GRID)
    ax[0].legend(fontsize=9)
    cases = [("lane_change", 2.5), ("lane_change", 4.17), ("steady_turn", 2.5), ("steady_turn", 4.17)]
    models = ("kin", "nikitin", "separate", "noslip", "coupled")
    w = 0.16
    for j, m in enumerate(models):
        y = [next(r["ey_mae"] for r in d["runs"] if r["scenario"] == s and abs(r["v"] - v) < 1e-6 and r["model"] == m) for s, v in cases]
        ax[1].bar(np.arange(4) + (j - 2) * w, y, w, color=col[m], label=lab[m])
    ax[1].set_xticks(np.arange(4), [f"{s.replace('_', ' ')}\n{v:g} m/s" for s, v in cases])
    ax[1].set(ylabel="mean |lateral error| [m]", yscale="log", title="Path-tracking MPC by prediction model")
    ax[1].grid(axis="y", color=GRID)
    ax[1].legend(fontsize=9, ncol=2)
    t = d["mr_table"]
    x = np.arange(len(t))
    for j, k in enumerate(("coupled", "noslip", "nikitin")):
        ax[2].bar(x + (j - 1) * 0.26, [q[f"pct_{k}"] for q in t], 0.26, color=col[k], label=lab[k])
    ax[2].set_xticks(x, [f"{q['v_kmh']:g} km/h" for q in t])
    ax[2].set(ylabel="turning resistance moment error [%]", title="Moment error, radii 6 to 45 m")
    ax[2].grid(axis="y", color=GRID)
    ax[2].legend(fontsize=9)
    save(fig, "papers_zhang.png", NOTE + " The 'vehicle' is the coupled-shear plant with load transfer, 3 % track wear and "
         "speed-squared drag; model soil values are identified from noisy driving data.")


def fig_dallas() -> None:
    d = load("papers", "dallas.json")
    runs = [r for r in d["runs"] if r.get("arms") and all(r["arms"][a]["status"] == "completed" for a in r["arms"]) and len(r["arms"]) == 3]
    col = dict(ukf_ctrl=AQUA, ukf_plan=BLUE)
    lab = dict(ukf_ctrl="UKF to controller", ukf_plan="UKF to controller and planner")
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.3))
    for k, (key, name) in enumerate((("dev_int", "integrated |deviation from plan| [m s]"), ("lap_time", "lap time [s]"))):
        a = np.array([r["arms"]["ig"][key] for r in runs])
        lo, hi = 0.9 * a.min(), 1.05 * max(a.max(), max(r["arms"]["ukf_plan"][key] for r in runs))
        for arm in ("ukf_ctrl", "ukf_plan"):
            ax[k].scatter(a, [r["arms"][arm][key] for r in runs], s=34, color=col[arm], label=lab[arm], alpha=0.85)
        ax[k].plot([lo, hi], [lo, hi], color=INK2, lw=1, ls="--")
        ax[k].set(xlabel=f"initial guess kept: {name}", ylabel="with online estimation", xlim=(lo, hi), ylim=(lo, hi),
                  title=("Deviation from the plan" if k == 0 else "Lap time") + f" ({len(runs)} paired runs)")
        if k == 0:
            from matplotlib.ticker import NullFormatter
            ax[k].set(xscale="log", yscale="log", xlim=(1.5, 120.0), ylim=(1.5, 120.0))
            for axis in (ax[k].xaxis, ax[k].yaxis):
                axis.set_ticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
                axis.set_minor_formatter(NullFormatter())
            ax[k].plot([1.5, 120.0], [1.5, 120.0], color=INK2, lw=1, ls="--")
        ax[k].grid(color=GRID)
        ax[k].legend(fontsize=9, loc="upper left")
    ex = max(runs, key=lambda r: r["arms"]["ig"]["dev_int"] - r["arms"]["ukf_plan"]["dev_int"])
    H = np.array(ex["arms"]["ukf_plan"]["q_hist"])
    t = np.arange(len(H)) * 0.5
    qt = np.array(d["q_true"])
    for j, (n, c) in enumerate(zip(("F_max scale", "K", "mu_t", "f_r"), (BLUE, ORANGE, AQUA, YELLOW))):
        ax[2].plot(t, H[:, j] / qt[j], color=c, lw=1.8, label=n)
    ax[2].axhspan(0.9, 1.1, color="#000000", alpha=0.06)
    for tr in d["replan_at"]:
        ax[2].axvline(tr, color=INK2, lw=0.8, ls=":")
    ax[2].set(xlabel="time [s]", ylabel="estimate / value of the simulated soil", ylim=(0.3, 2.0),
              title=f"Estimates in one run ({100 * ex['grade']:.0f} % grade)")
    ax[2].grid(color=GRID)
    ax[2].legend(fontsize=9, ncol=2)
    save(fig, "papers_dallas.png", NOTE + " Points below the dashed line are better with estimation. Grey band: within 10 %. "
         "Dotted lines: replanning times.")


def fig_trivedi() -> None:
    d = load("papers", "trivedi.json")
    col = dict(uni=GREY, edd5=YELLOW, gp_mean=AQUA, gp_tight=PURPLE, gp_low=ORANGE, gp=BLUE)
    lab = dict(uni="unicycle", edd5="5-parameter kinematic", gp_mean="GP mean only", gp_tight="GP + tightening",
               gp_low="GP + tightening + variance cost x0.1", gp="GP + tightening + variance cost")
    terr = ("real", "sand", "theory")
    fig, ax = plt.subplots(1, 4, figsize=(18.5, 4.2))
    for k, task in enumerate(("circle", "square")):
        for j, m in enumerate(col):
            mean, sd = [], []
            for t in terr:
                v = [r["rmse"] for r in d["tracking"] if r["task"] == task and r["terrain"] == t and r["method"] == m]
                mean.append(np.mean(v))
                sd.append(np.std(v))
            ax[k].bar(np.arange(3) + (j - 2.5) * 0.14, mean, 0.14, yerr=sd, color=col[m], label=lab[m], error_kw=dict(lw=1, ecolor=INK2))
        ax[k].set_xticks(np.arange(3), terr)
        ax[k].set(ylabel="RMS distance to centreline [m]", title=f"{task.capitalize()} track, 100 m at 4 m/s target")
        ax[k].grid(axis="y", color=GRID)
    h, l_ = ax[1].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", ncol=6, fontsize=9.5, bbox_to_anchor=(0.5, 1.07))
    for j, m in enumerate(col):
        ax[2].bar(np.arange(3) + (j - 2.5) * 0.14, [d["avoid_table"][f"{t}:{m}"]["success"] for t in terr], 0.14, color=col[m])
    n = d["avoid_table"]["real:gp"]["n"]
    ax[2].set_xticks(np.arange(3), terr)
    ax[2].set(ylabel=f"successful runs out of {n}", title="Obstacle avoidance", ylim=(0, n + 1))
    ax[2].grid(axis="y", color=GRID)
    for j, m in enumerate(("gp_mean", "gp_tight", "gp_low", "gp")):
        mean = [np.mean([r["rmse"] for r in d["ood"] if r["terrain"] == t and r["method"] == m]) for t in terr]
        out = [np.mean([r["v_mean"] for r in d["ood"] if r["terrain"] == t and r["method"] == m]) for t in terr]
        ax[3].bar(np.arange(3) + (j - 1.5) * 0.2, mean, 0.2, color=col[m])
        for x, y, o in zip(np.arange(3) + (j - 1.5) * 0.2, mean, out):
            ax[3].text(x, y, f"{o:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax[3].set_xticks(np.arange(3), terr)
    ax[3].set(ylabel="RMS distance to centreline [m]", title="Circle at 4.5 m/s, GP trained up to 3 m/s")
    ax[3].grid(axis="y", color=GRID)
    save(fig, "papers_trivedi.png", NOTE + " Bars: mean of 3 runs, whiskers: standard deviation. Numbers on the right panel: "
         "mean speed driven [m/s].")


FIGS = dict(zhang=fig_zhang, dallas=fig_dallas, trivedi=fig_trivedi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    for k in ap.parse_args(argv).only:
        FIGS[k]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
