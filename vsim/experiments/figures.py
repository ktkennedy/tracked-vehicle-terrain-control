"""README 의 그림을 docs/figures 에 그린다.

    python -m vsim.experiments.figures                 모든 그림
    python -m vsim.experiments.figures --only model tracking

model, tracking 은 그 자리에서 계산하고, plan_control, energy, learning 은 results/ 의 json 을 읽는다.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vsim.tracked import model as M  # noqa: E402
from vsim.tracked.offroad import ROOT  # noqa: E402
from vsim.tracked.params import SOILS, tracked_medium  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#bbbbbb", "axes.titlelocation": "left", "axes.titlesize": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True, "legend.frameon": False})
OUT = os.path.join(ROOT, "docs", "figures")


def save(fig, name: str, note: str, y: float = -0.04) -> None:
    fig.text(0.125, y, note, fontsize=9.5, color=INK2, va="top")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)


def load(*parts):
    with open(os.path.join(ROOT, "results", *parts), encoding="utf-8") as f:
        return json.load(f)


def steady_command(v: float, R: float, soil):
    """평지에서 전진 속도 v, 반지름 R 로 정상 선회하는 (uL, uR). 미지수 (uL, uR, vy), 조건 가속도 = 0."""
    from scipy.optimize import fsolve
    p, r = tracked_medium(), v / R
    z, _, ok, msg = fsolve(lambda q: np.multiply(M.body_accel(v, q[2], r, q[0], q[1], p, soil), (1, 1, 5)),
                           [*(np.array(M.track_speeds_for(v, r, p.B)) * (0.98, 1.05)), 0.0], full_output=True)
    if ok != 1:
        raise RuntimeError(msg)
    return z[0], z[1]


def fig_model() -> None:
    p = tracked_medium()
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw=dict(wspace=0.25))
    i = np.linspace(0.0, 0.3, 300)
    R = np.linspace(10.0, 60.0, 60)
    for name, label, col in (("theory", "assumed soil (theory)", ORANGE), ("real", "plant soil (real)", BLUE)):
        so = SOILS[name]
        a.plot(100 * i, 1e-3 * M.track_thrust(i, p.W_track, p, so), color=col, lw=2, label=label)
        d = np.array([np.diff(steady_command(4.0, q, so))[0] for q in R])
        b.plot(R, d, color=col, lw=2, label=label)
        uL, uR = steady_command(4.0, 16.0, so)
        print(f"{name}: R 16 m, 4 m/s -> uL {uL:.2f}, uR {uR:.2f}, 차이 {uR - uL:.2f} m/s, 최대 추진력 "
              f"{1e-3 * (p.A * so.c + p.W_track * np.tan(so.phi)):.1f} kN")
    b.plot(R, 4.0 * p.B / R, color=INK2, lw=1.5, ls="--", label="no slip")
    a.set(title="Thrust of one track", xlabel="slip ratio [%]", ylabel="thrust [kN]", xlim=(0, 30), ylim=(0, None))
    b.set(title="Track speed difference for a steady turn at 4 m/s", xlabel="turn radius [m]", ylabel="$u_R - u_L$ [m/s]", ylim=(0, None))
    for q in (a, b):
        q.grid(axis="y", color=GRID, lw=0.8)
        q.legend()
    save(fig, "model.png", "Assumed 15 t vehicle and soils, flat ground.")


def fig_tracking(grade: float = 0.12) -> None:
    from vsim.experiments.tracked_plan_control import NOMINAL, collect, learn, scene_with_grade
    from vsim.plan.tracked_mintime import TrackedPlanLimits, plan_tracked, to_reference
    from vsim.tracked.offroad import drive, make_controller
    sc, learned = scene_with_grade(grade), learn(collect(), 0)
    fig, axs = plt.subplots(1, 3, figsize=(15, 3.2), gridspec_kw=dict(wspace=0.05))
    left, right = sc.track.boundaries()
    th = np.asarray(sc.grade(sc.track.s))
    for ax, (pm, cm, title) in zip(axs, ((NOMINAL, NOMINAL, "Nominal plan, nominal MPC"), (NOMINAL, learned, "Nominal plan, learned MPC"),
                                         (learned, learned, "Learned plan, learned MPC"))):
        pl = plan_tracked(sc, pm, TrackedPlanLimits())
        ref = to_reference(sc, pl)
        r = drive(sc, ref, make_controller(sc, cm))
        for w in (left, right):
            ax.plot(*np.vstack([w, w[:1]]).T, color="#999999", lw=1)
        xy = sc.track.xy(sc.track.s)
        for m, col, lab in ((th > 0.02, "#f3d9c9", "climb"), (th < -0.02, "#d5e6d9", "descent")):
            ax.scatter(*xy[m].T, s=90, color=col, lw=0, label=lab, zorder=0)
        P = np.array([sc.track.frenet_to_global(s, e)[:2] for s, e in zip(pl.s, pl.col("ey"))])
        ax.plot(*np.vstack([P, P[:1]]).T, color=INK2, lw=1.3, ls="--", label="plan")
        ax.plot(r.log["X"], r.log["Y"], color=BLUE, lw=2.2, label="driven")
        m = r.metrics
        done = m["status"] == "completed"
        if not done:
            ax.plot(r.log["X"][-1], r.log["Y"][-1], "x", color=INK, ms=11, mew=2.5, label="left the road")
        res = f"lap {m['lap_time']:.1f} s" if done else f"left the road at {r.log['t'][-1]:.1f} s"
        ax.set_title(f"{title}\n{res}, max deviation {m['dev_max']:.2f} m")
        print(title, m)
        ax.set_aspect("equal")
        ax.axis("off")
    h = {}
    for ax in axs:
        h.update({b: a for a, b in zip(*ax.get_legend_handles_labels())})
    fig.legend(h.values(), h.keys(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03))
    save(fig, "tracking.png", f"{100 * grade:.0f} % climb and descent, noise seed 0. Assumed vehicle and soil.")


CASES = [(("nominal", "nominal"), "neither", YELLOW, "s"), (("nominal", "learned"), "controller only", ORANGE, "^"),
         (("learned", "nominal"), "planner only", AQUA, "D"), (("learned", "learned"), "planner and controller", BLUE, "o")]


def fig_plan_control() -> None:
    G, S = load("plan_control", "grade.json"), load("plan_control", "speed.json")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.8, 4.8), gridspec_kw=dict(wspace=0.22))
    x = sorted({r["grade"] for r in G})
    for key, name, col, mk in CASES:
        rows = [[r for r in G if (r["grade"], r["plan"], r["control"]) == (g, *key)] for g in x]
        y = [max(r["dev_max"] for r in q) for q in rows]
        ax.plot([100 * g for g in x], y, color=col, lw=2, marker=mk, ms=8, label=name)
        ax.scatter([100 * g for g in x], y, s=64, marker=mk, edgecolors=col, linewidths=1.8, zorder=3,
                   facecolors=[col if all(r["success"] for r in q) else "white" for q in rows])
    ax.set(title="Where the learned model is used", xlabel="grade [%]", ylabel="max deviation from plan [m]", xticks=[100 * g for g in x], ylim=(0, None))
    ax.legend(loc="upper left")
    for key, name, col, mk in ((("nominal", "nominal"), "nominal, speed cap 3.0 to 5.5 m/s", YELLOW, "s"),
                               (("nominal", "learned"), "learned controller only, same speed caps", ORANGE, "^"),
                               (("learned", "learned"), "learned both, thrust budget 70 to 95 %", BLUE, "o")):
        rs = [r for r in S if (r["plan"], r["control"]) == key and r["success"]]
        bx.scatter([r["lap_time"] for r in rs], [r["dev_max"] for r in rs], s=64, marker=mk, color=col, label=f"{name} ({len(rs)}/6 succeed)")
    bx.set(title="Slowing down instead of fixing the plan (9 % grade)", xlabel="lap time [s]", ylabel="max deviation from plan [m]")
    bx.set_ylim(0, 1.55 * bx.get_ylim()[1])
    bx.legend(loc="upper left")
    for q in (ax, bx):
        q.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "plan_control.png", "Left: worst of 3 noise seeds (1 run for 'neither'); hollow markers mean at least one run left the road. "
         "Right: one run per setting, failed runs not drawn.")


def fig_energy() -> None:
    from vsim.experiments.tracked_energy import GRADES, LAMBDAS
    rows = load("energy", "energy.json")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(wspace=0.25))
    for ax, g in zip(axs, GRADES):
        for tk, ek, col, mk, name in (("plan_time", "plan_energy", "#9a9a9a", "s", "planned"), ("lap_time", "loss", BLUE, "o", "driven")):
            pts = []
            for lam in LAMBDAS:
                al = [r for r in rows if r["grade"] == g and r["lam"] == lam]
                ok = [r for r in al if r["success"]]
                if ok:
                    pts.append((np.mean([r[tk] for r in ok]), np.mean([r[ek] for r in ok]), lam, len(ok) == len(al)))
            ax.plot([q[0] for q in pts], [q[1] for q in pts], color=col, lw=2, label=name)
            ax.scatter([q[0] for q in pts], [q[1] for q in pts], s=60, marker=mk, edgecolors=col, linewidths=1.8, zorder=3,
                       facecolors=[col if q[3] else "white" for q in pts])
            for q in pts if ek == "loss" else ():
                if q[2] in (0.0, 3.0, 100.0):
                    ax.annotate(f"λ={q[2]:.0f}", q[:2], xytext=(7, 6), textcoords="offset points", fontsize=9.5, color=INK2)
        ax.set(title=f"grade {100 * g:.0f} %", xlabel="lap time [s]")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.margins(x=0.14, y=0.14)
    axs[0].set_ylabel("energy lost to the ground per lap [MJ]")
    axs[0].legend(loc="upper right")
    save(fig, "energy.png", "Mean of the successful runs among 3 noise seeds; hollow markers mean at least one run failed. λ in s/MJ.")


def fig_learning() -> None:
    rows = load("learning", "learning.json")
    fig, axs = plt.subplots(2, 2, figsize=(12.8, 8.2), gridspec_kw=dict(wspace=0.2, hspace=0.38))
    styles = {"plain": (ORANGE, "s", "minimum-time plan, thrust budget searched lap by lap"), "bo": (BLUE, "o", "plan chosen by Bayesian optimisation")}
    for ax, (road, title) in zip(axs.flat, (("tracked_hill6", "6 % course"), ("tracked_hill12", "12 % course"), ("offroad_loop", "Off-road loop, up to 15 %"))):
        q = [r for r in rows if r["road"] == road]
        t = [w["lap_time"] for r in q for w in r["laps"] if w["completed"]]
        lo, hi = min(t), max(t)
        top = {"plain": hi + 0.16 * (hi - lo), "bo": hi + 0.28 * (hi - lo)}
        for r in q:
            col, mk, name = styles[r["method"]]
            x = [k + 0.08 * (r["seed"] - 0.5) for k in range(len(r["laps"]))]
            ax.plot(x, [w["lap_time"] if w["completed"] else np.nan for w in r["laps"]], color=col, lw=2, ls="-" if r["seed"] == 0 else ":",
                    label=f"{name}, seed {r['seed']}")
            for a, w in zip(x, r["laps"]):
                if w["completed"]:
                    ax.scatter(a, w["lap_time"], s=60, marker=mk, edgecolors=col, linewidths=1.8, zorder=3, facecolors=col if w["success"] else "white")
                else:
                    ax.plot(a, top[r["method"]], "x", color=col, ms=8, mew=2.2)
            k = r.get("best")                                        # learn_road.py 가 최종 계획으로 남긴 바퀴
            if k is not None:
                ax.scatter(x[k], r["laps"][k]["lap_time"], s=230, marker="o", facecolors="none", edgecolors=INK, linewidths=1.3, zorder=4)
        ax.set(title=title, xlabel="number of learning updates", ylabel="lap time [s]", xticks=range(6), xlim=(-0.3, 5.3),
               ylim=(lo - 0.12 * (hi - lo), hi + 0.4 * (hi - lo)))
    ax = axs[1, 1]
    r = next(r for r in rows if (r["road"], r["method"], r["seed"]) == ("tracked_hill12", "bo", 0))
    runs = [(k, w["bo"]) for k, w in enumerate(r["laps"]) if "bo" in w]
    lo = min(o["best"] for _, o in runs)
    for k, o in runs:
        y = np.minimum.accumulate(o["y"])
        ax.step(np.arange(1, len(y) + 1), y, where="post", lw=2, color=plt.cm.Blues(0.35 + 0.13 * k), label=f"after {k}")
    ax.axvline(runs[0][1]["n_init"] + 0.5, color=INK2, lw=1, ls=":")
    ax.set(title="Search progress, 12 % course, seed 0", xlabel="virtual laps driven", ylabel="best score so far [s]", ylim=(0.98 * lo, 1.3 * lo))
    ax.legend(title="learning update", ncol=2, loc="upper right")
    for q in axs.flat:
        q.grid(axis="y", color=GRID, lw=0.8)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.985))
    laps = [w for r in rows for w in r["laps"]]
    marks = ("" if all(w["completed"] for w in laps) else " Crosses: the vehicle left the road.") + \
            ("" if all(w["success"] or not w["completed"] for w in laps) else " Hollow markers: completed, but the body crossed the road edge.")
    save(fig, "learning.png", "One lap per point. Ringed: the fastest lap that stayed on the road, which is kept as the final plan." + marks + "\n"
         "Lower right: the first 20 virtual laps are spread evenly (dotted line), the next 50 are chosen by the optimiser. Scores above the axis are cut off.", y=0.03)


FIGS = dict(model=fig_model, tracking=fig_tracking, plan_control=fig_plan_control, energy=fig_energy, learning=fig_learning)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    for n in ap.parse_args().only:
        FIGS[n]()
