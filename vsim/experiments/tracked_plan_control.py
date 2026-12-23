"""학습한 모델을 계획에만, 제어에만, 둘 다에 넣었을 때의 비교 (궤도 차량).

    python -m vsim.experiments.tracked_plan_control --part grade  [--jobs 4] [--out results/plan_control]
    python -m vsim.experiments.tracked_plan_control --part speed
    python -m vsim.experiments.tracked_plan_control --part gp
    python -m vsim.experiments.tracked_plan_control --part ident
    python -m vsim.experiments.tracked_plan_control --part grade --part speed --part gp --edge
                                                             제어기가 그 자리의 도로 폭을 알 때 (<부분>_edge.json)

절차 (모든 부분 공통)
  1. 자료: 이론 토양 모델로 만든 느린 계획(v_max 4 m/s, 경사 6 %)을 이론 모델 MPC 로 한 바퀴. 속도 칸에 측정 잡음을 넣는다
  2. 학습: 토양 5 개 + 좌우 편차 추정 (gp 부분은 외란 GP 도). 잡음 시드마다 따로 배운다
  3. 평가: 계획의 모델과 제어의 모델을 따로 골라 한 바퀴. 'nominal' = 이론 토양, 'learned' = 2 의 모델
부분
  grade  경사 3, 6, 9, 12 % x (계획, 제어) 네 조합
  speed  경사 9 % 에서 이론 계획의 최고 속도를 낮춰 가며 (계획 모델 대신 속도 조정으로 해결되는지)
  gp     외란 GP 를 계획/제어 어느 쪽에 넣는지 (좌우 편차를 모델에 넣지 않은 경우)
  ident  2 에서 추정한 값 자체 (처음 가정, 잡음 시드별 추정, 플랜트의 값). 주행은 하지 않는다
성공 = 완주하고 차체 옆면이 가장자리를 넘지 않음 (edge_margin_min >= 0). 차량·토양·경사·잡음은 모두 가정값이다.

제어기의 도로 한계 (--edge)
  기본     차 중심이 가장 좁은 반폭의 80 % 를 넘지 않게 한다. 이 코스에서는 차체가 이미 도로 밖에 있는 값이라 작동하지 않는다.
           즉 차는 계획을 따라가는 것만으로 도로 안에 남는다 (README 의 첫 표)
  --edge   예측 단계마다 그 자리의 반폭에서 차 반폭과 EDGE_BUFFER 를 뺀 값이 한계다. drive_road.py, learn_road.py 의 제어기와 같다.
           3 단계의 주행만 바뀐다. 1 단계의 자료와 2 단계의 모델은 기본과 같아서, 두 결과의 차이는 제어기의 도로 한계뿐이다.
           ident 는 주행을 하지 않으므로 --edge 와 상관없다
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):       # 주행마다 한 스레드 (병렬은 --jobs 로)
    os.environ.setdefault(_k, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np

from vsim.plan.tracked_mintime import TrackedPlanLimits, plan_tracked, to_reference
from vsim.tracked.offroad import (Hidden, LearnedModel, Steps, drive, fit_gated_gp, identify, make_controller, make_scene)
from vsim.tracked.params import SOILS

GRADES = (0.03, 0.06, 0.09, 0.12)
SEEDS = (0, 1, 2)
TRAIN_GRADE, TRAIN_VMAX = 0.06, 4.0
CASES = (("nominal", "nominal"), ("nominal", "learned"), ("learned", "nominal"), ("learned", "learned"))
NOMINAL = LearnedModel(SOILS["theory"], name="nominal")
EDGE_BUFFER = 0.1          # --edge 에서 제어기가 차체 옆면과 가장자리 사이에 남기려는 거리 [m]. drive_road.EDGE_BUFFER 와 같은 값


def scene_with_grade(g: float):
    return make_scene(zones=((52.0, 108.0, g), (162.0, 218.0, -g)))


@lru_cache(maxsize=1)
def collect() -> Steps:
    """1 단계의 (잡음 없는) 자료."""
    sc = scene_with_grade(TRAIN_GRADE)
    pl = plan_tracked(sc, NOMINAL, TrackedPlanLimits(v_max=TRAIN_VMAX))
    return drive(sc, to_reference(sc, pl), make_controller(sc, NOMINAL)).steps


def learn(steps: Steps, seed: int, with_wear: bool = True, gp: bool = False) -> LearnedModel:
    """2 단계."""
    p = make_scene().params
    st = steps.noisy(seed=seed)
    soil, wear = identify(st, p, SOILS["theory"], with_wear=with_wear)
    g = fit_gated_gp(st, p, soil, wear)[0] if gp else None
    return LearnedModel(soil, g, "learned", wear)


def soil_values(soil, wear: float, **tag) -> Dict:
    """추정값 표의 한 줄. F_max = 평지에서 궤도 하나의 최대 추진력 A c + W_t tan(phi) [kN]."""
    p = make_scene().params
    return dict(tag, F_max=1e-3 * float(p.A * soil.c + p.W_track * np.tan(soil.phi)), c=float(soil.c), phi=float(soil.phi),
                K=float(soil.K), mu_t=float(soil.mu_t), f_r=float(soil.f_r), wear=float(wear))


def ident_rows(steps: Steps, ex) -> List[Dict]:
    L = ex.map(learn, [steps] * len(SEEDS), SEEDS)
    return [soil_values(SOILS["theory"], 0.0, name="first guess")] + \
           [soil_values(m.soil, m.wear, name="identified", seed=s) for s, m in zip(SEEDS, L)] + \
           [soil_values(SOILS["real"], Hidden().wear_R, name="plant")]


def evaluate(grade: float, plan_model: LearnedModel, ctrl_model: LearnedModel, edge: bool = False, **limits) -> Dict:
    """3 단계: 한 줄 (계획이 안 풀리면 status 에 그 까닭). edge=True 면 제어기가 예측 단계마다 그 자리의 도로 폭을 안다."""
    sc = scene_with_grade(grade)
    pl = plan_tracked(sc, plan_model, TrackedPlanLimits(**limits))
    row = dict(grade=grade, plan_time=pl.lap_time, **limits)
    if not pl.ok:
        return dict(row, status=f"plan: {pl.status}", success=False)
    m = drive(sc, to_reference(sc, pl), make_controller(sc, ctrl_model, local_width=edge),
              edge_buffer=EDGE_BUFFER if edge else None).metrics
    row.update({k: (float(v) if not isinstance(v, str) else v) for k, v in m.items()})
    return dict(row, success=bool(m["status"] == "completed" and m["edge_margin_min"] >= 0.0))


def _job(a) -> Dict:
    tag, grade, pm, cm, limits, edge = a
    return dict(tag, **evaluate(grade, pm, cm, edge=edge, **limits))


def jobs_for(part: str, steps: Steps, ex) -> List:
    if part in ("grade", "speed"):
        L = dict(zip(SEEDS, ex.map(learn, [steps] * len(SEEDS), SEEDS)))
    if part == "grade":
        out = []
        for g in GRADES:
            for a, b in CASES:
                for s in (SEEDS[:1] if (a, b) == ("nominal", "nominal") else SEEDS):
                    pick = dict(nominal=NOMINAL, learned=L[s])
                    out.append((dict(plan=a, control=b, seed=s), g, pick[a], pick[b], {}))
        return out
    if part == "speed":
        return [(dict(plan="nominal", control=c, seed=0), 0.09, NOMINAL, m, dict(v_max=v))
                for c, m in (("nominal", NOMINAL), ("learned", L[0])) for v in (3.0, 3.5, 4.0, 4.5, 5.0, 5.5)] + \
               [(dict(plan="learned", control="learned", seed=0), 0.09, L[0], L[0], dict(eta=e))
                for e in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95)]
    n = len(SEEDS)
    G = list(ex.map(learn, [steps] * n, SEEDS, [False] * n, [True] * n))
    out = []
    for s, mg in zip(SEEDS, G):
        m0 = LearnedModel(mg.soil, None, "ident")
        for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
            out.append((dict(plan="ident+gp" if a else "ident", control="ident+gp" if b else "ident", seed=s,
                             keep=[] if mg.gp is None else [bool(k) for k in mg.gp.keep]), 0.06, (m0, mg)[a], (m0, mg)[b], {}))
    return out


def summarize(rows: List[Dict], keys) -> None:
    seen = []
    for r in rows:
        k = tuple(r.get(i) for i in keys)
        if k not in seen:
            seen.append(k)
    print("  ".join(f"{k:>9s}" for k in keys) + f"{'성공':>7s}{'랩 [s]':>9s}{'이탈 최대 [m]':>12s}{'가장자리 여유':>10s}")
    for k in seen:
        rs = [r for r in rows if tuple(r.get(i) for i in keys) == k]
        f = lambda n, op: op([r[n] for r in rs if r.get(n) is not None] or [float("nan")])  # noqa: E731
        print("  ".join(f"{str(i):>9s}" for i in k) + f"{sum(r['success'] for r in rs):5d}/{len(rs)}"
              f"{f('lap_time', np.mean):9.1f}{f('dev_max', max):12.2f}{f('edge_margin_min', min):12.2f}")


def run(part: str, jobs: int = 4, out: Optional[str] = None, edge: bool = False) -> List[Dict]:
    steps = collect()
    with ProcessPoolExecutor(jobs) as ex:
        rows = ident_rows(steps, ex) if part == "ident" else list(ex.map(_job, [j + (edge,) for j in jobs_for(part, steps, ex)]))
    if out:
        os.makedirs(out, exist_ok=True)
        name = part + ("_edge" if edge and part != "ident" else "")
        with open(os.path.join(out, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    return rows


KEYS = dict(grade=("grade", "plan", "control"), speed=("plan", "control", "v_max", "eta"), gp=("plan", "control"), ident=())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="계획과 제어의 모델 비교 (궤도 차량)")
    ap.add_argument("--part", choices=sorted(KEYS), action="append")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="results/plan_control")
    ap.add_argument("--edge", action="store_true",
                    help="제어기가 그 자리의 도로 폭을 안다 (drive_road.py, learn_road.py 의 제어기). 결과는 <부분>_edge.json 에 쓴다")
    a = ap.parse_args(argv)
    for part in a.part or ["grade"]:
        print(f"[{part}]" + (" 제어기가 도로 폭을 앎 (--edge)" if a.edge and part != "ident" else ""))
        rows = run(part, a.jobs, a.out, a.edge)
        if part == "ident":
            for r in rows:
                print(f"{r['name']:>12s} {str(r.get('seed', '')):>2s}  최대 추진력 {r['F_max']:.1f} kN, mu_t {r['mu_t']:.3f}, f_r {r['f_r']:.4f}, "
                      f"K {1e3 * r['K']:.0f} mm, 마모 {100 * r['wear']:.1f} %")
        else:
            summarize(rows, KEYS[part])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
