"""계획 비용의 에너지 가중치 lambda 를 바꿔 가며 시간과 에너지의 교환을 본다 (궤도 차량).

    python -m vsim.experiments.tracked_energy [--jobs 4] [--out results/energy]
    python -m vsim.experiments.tracked_energy --edge      제어기가 그 자리의 도로 폭을 알 때 (energy_edge.json)
    python -m vsim.experiments.figures     저장한 결과로 그림

비용      J = 랩 시간 [s] + lambda [s/MJ] x 손실 에너지 [MJ] + 작은 입력 변화 벌점
제약      추진력 예산 eta, 코스 폭 여유, 구동계 변화율 (비용에 넣지 않는다)
평가      계획이 아니라 **달린 결과**로 한다: 랩 시간, 플랜트가 실제로 잃은 에너지, 계획에서 벗어난 거리.
          점수 = 랩 + lambda x 손실 + w_dev x max(0, 최대 이탈 - e_req).  실패한 주행은 inf
학습과 주행 절차는 tracked_plan_control 과 같다 (계획과 제어에 같은 추정 모델). --edge 의 뜻도 같다: 계획과 모델은 그대로이고
주행하는 제어기의 도로 한계만 바뀐다. 모든 값은 가정값이다.
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence

import numpy as np

from vsim.experiments.tracked_plan_control import EDGE_BUFFER, SEEDS, collect, learn, scene_with_grade
from vsim.plan.tracked_mintime import TrackedPlan, TrackedPlanLimits, ground_losses, plan_tracked, to_reference
from vsim.tracked.offroad import drive, driven_energy, make_controller

LAMBDAS = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)
GRADES = (0.06, 0.09, 0.12)
E_REQ = 0.4          # 요구 정밀도 [m] = 계획이 가장자리까지 남기는 여유 (TrackedPlanLimits.margin)
W_DEV = 20.0         # 요구 정밀도를 넘은 1 m 의 벌점 [s/m] (가정값)


def closed_loop_score(row: Dict, lam: float, e_req: float = E_REQ, w_dev: float = W_DEV) -> float:
    """달린 결과의 점수 [s]. 작을수록 좋다. 실패는 inf."""
    if not row["success"]:
        return float("inf")
    return row["lap_time"] + lam * row["loss"] + w_dev * max(0.0, row["dev_max"] - e_req)


def exchange_rate(lap: Sequence[float], energy: Sequence[float]) -> np.ndarray:
    """이웃한 두 계획 사이에서 1 MJ 를 줄이는 데 든 시간 [s/MJ] = -dT/dE."""
    return -np.diff(np.asarray(lap, float)) / np.diff(np.asarray(energy, float))


def choose_plan(rows: Sequence[Dict], slack: float = 0.01, e_req: float = E_REQ):
    """빠른 기동 우선, 에너지는 보조: 성공하고 이탈이 e_req 이하인 줄 가운데 가장 빠른 랩의 (1 + slack) 배 안에서
    손실이 가장 작은 줄. 후보가 없으면 None."""
    ok = [r for r in rows if r["success"] and r["dev_max"] <= e_req]
    if not ok:
        return None
    t = min(r["lap_time"] for r in ok) * (1.0 + slack)
    return min((r for r in ok if r["lap_time"] <= t), key=lambda r: r["loss"])


def sweep_plans(scene, mdl, lambdas: Sequence[float] = LAMBDAS, loss_fn=ground_losses, **limits) -> List[TrackedPlan]:
    """lambda 마다 계획. 문제가 볼록하지 않아 서로 다른 국소해에 멈출 수 있으므로, 이웃 lambda 의 해에서도 다시 풀어
    비용 (랩 + lambda x 에너지) 이 작은 쪽을 남긴다 (앞으로 한 번, 뒤로 한 번)."""
    solve = lambda lam, W0=None: plan_tracked(scene, mdl, TrackedPlanLimits(w_energy=lam, **limits), W0=W0, loss_fn=loss_fn)  # noqa: E731
    cost = lambda pl, lam: pl.lap_time + lam * pl.energy if pl.ok else float("inf")  # noqa: E731
    out = [solve(lam) for lam in lambdas]
    n = len(out)
    for i, j in [(k, k - 1) for k in range(1, n)] + [(k, k + 1) for k in range(n - 2, -1, -1)]:
        if out[j].ok:
            alt = solve(lambdas[i], out[j].W)
            if cost(alt, lambdas[i]) < cost(out[i], lambdas[i]) - 1e-6:
                out[i] = alt
    return out


def drive_row(scene, plan: TrackedPlan, ctrl_model, edge: bool = False) -> Dict:
    """계획 하나를 달린 결과 한 줄. edge=True 면 제어기가 예측 단계마다 그 자리의 도로 폭을 안다."""
    row = dict(lam=plan.limits.w_energy, plan_time=plan.lap_time, plan_energy=plan.energy)
    if not plan.ok:
        return dict(row, status=f"plan: {plan.status}", success=False)
    r = drive(scene, to_reference(scene, plan), make_controller(scene, ctrl_model, local_width=edge),
              edge_buffer=EDGE_BUFFER if edge else None)
    m = {k: (v if isinstance(v, str) else float(v)) for k, v in r.metrics.items()}
    return dict(row, **m, **driven_energy(scene, r.log), success=bool(m["status"] == "completed" and m["edge_margin_min"] >= 0.0))


def _job(a) -> List[Dict]:
    grade, seed, mdl, edge = a
    sc = scene_with_grade(grade)
    return [dict(grade=grade, seed=seed, **drive_row(sc, pl, mdl, edge)) for pl in sweep_plans(sc, mdl)]


def run(jobs: int = 4, edge: bool = False) -> List[Dict]:
    st = collect()
    with ProcessPoolExecutor(jobs) as ex:
        L = list(ex.map(learn, [st] * len(SEEDS), SEEDS))
        return [r for rs in ex.map(_job, [(g, s, L[s], edge) for g in GRADES for s in SEEDS]) for r in rs]


def summarize(rows: List[Dict]) -> None:
    print(f"{'경사':>4s}{'lambda':>8s}{'성공':>6s}{'계획 랩':>9s}{'계획 손실':>9s}{'주행 랩 [s]':>11s}{'주행 손실 [MJ]':>12s}{'구동 [MJ]':>9s}{'이탈 최대 [m]':>12s}")
    for g in GRADES:
        for lam in LAMBDAS:
            rs = [r for r in rows if r["grade"] == g and r["lam"] == lam]
            ok = [r for r in rs if r["success"]]
            f = lambda k, q: float(np.mean([r[k] for r in q])) if q else float("nan")  # noqa: E731
            print(f"{100 * g:4.0f}%{lam:8.0f}{len(ok):5d}/{len(rs)}{f('plan_time', rs):10.2f}{f('plan_energy', rs):11.3f}{f('lap_time', ok):12.2f}"
                  f"{f('loss', ok):14.3f}{f('drive', ok):11.3f}{max([r.get('dev_max', float('nan')) for r in rs]):13.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="시간과 에너지의 교환 (궤도 차량)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/energy")
    ap.add_argument("--edge", action="store_true",
                    help="제어기가 그 자리의 도로 폭을 안다 (drive_road.py, learn_road.py 의 제어기). 결과는 energy_edge.json 에 쓴다")
    a = ap.parse_args(argv)
    path = os.path.join(a.out, "energy_edge.json" if a.edge else "energy.json")
    rows = run(a.jobs, a.edge)
    os.makedirs(a.out, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    summarize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
