"""Zhang 외 2024 (IEEE T-IV, "Shear Stress-Based Dynamic Model for Tracked Vehicles ...") 의 비교를 이 저장소의 궤도 차량으로 옮긴 실험.

    python -m vsim.experiments.papers.zhang            약 10분 (4코어)

논문이 한 일      (1) 정상 선회 실차 자료로 선회 저항 모멘트 M_r 을 검증: 종 미끄럼을 넣은 모델, 뺀 모델, Nikitin 경험식
                  (2) 차선 변경과 반지름 10 m 정상 선회의 경로 추종 MPC 를 다물체 시뮬레이션에서 비교: 경험식, 운동학, 제안 모델
여기서 한 일      같은 두 비교를 가정값 시뮬레이션으로. '실차' 자리에는 결합 전단 플랜트(vsim.tracked.coupled.CoupledPlant)를 둔다.
                  플랜트에는 모델에 없는 하중 이동, 오른쪽 궤도 마모 3 %, 속도 제곱 저항이 있고, 모델의 흙 값은 잡음 있는
                  주행 자료에서 추정한다.
논문과 다른 점    - 논문의 MPC 입력은 선회 구동 모멘트 하나이고 종 속도는 따로 PID 로 맞춘다. 여기서는 모든 MPC 가 좌우 궤도
                    속도를 내고 종·횡을 함께 푼다 (이 저장소의 TrackedMPC, N = 15, 0.1 초).
                  - 논문은 로드휠마다 힘 하나로 줄인다. 여기서는 궤도를 길이 방향 6 조각으로 나눈다.
                  - 논문에 없는 모델 하나를 더 넣었다: 이 저장소가 지금까지 쓴 '종과 횡을 따로 계산하는' 동역학 모델.
모델 다섯        kin       미끄럼 없는 운동학
                  nikitin   종 추진력은 Janosi-Hanamoto, 선회 저항은 Nikitin 식 mu = mu_max / (a + (1 - a)(R + B/2)/B), 옆 속도 없음
                  separate  종 추진력과 횡 마찰(Coulomb mu_t)을 따로 (vsim.tracked.model), 흙 값 추정
                  noslip    결합 전단 모델에서 횡 힘을 구할 때 종 미끄럼을 0 으로 (논문의 'without slip')
                  coupled   결합 전단 모델 (논문의 제안 모델에 해당)
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import casadi as ca
import numpy as np

from vsim.track.reference import Reference
from vsim.track.track import Track
from vsim.tracked import model as M
from vsim.tracked.coupled import CoupledPlant, coupled_forces, coupled_step
from vsim.tracked.mpc import TrackedMPC
from vsim.tracked.offroad import ROOT, GradeProfile, Scene, Steps, drive, effective_input, identify, soil_from_vector
from vsim.tracked.params import SOILS, tracked_medium

OUT = Path(ROOT) / "results" / "papers" / "zhang.json"
SPEEDS_KMH = (3.0, 10.0, 15.0)            # 논문의 정상 선회 시험 속도
V_TEST = (2.5, 4.17)                      # MPC 비교 속도 [m/s]: 논문 그림의 약 2.5 m/s 와 15 km/h
V_TRAIN = (1.5, 3.3)                      # 흙 값을 추정할 자료를 모으는 속도 (시험 속도와 다르게)
MODELS = ("kin", "nikitin", "separate", "noslip", "coupled")
HALF_WIDTH = 4.5
NOISE = (0.02, 0.02, 0.01)


# ---------------------------------------------------------------------------- 코스
def circle_track(R: float = 10.0) -> Track:
    a = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    return Track(np.column_stack([R * np.sin(a), R * (1.0 - np.cos(a))]), half_width=HALF_WIDTH, ds=0.1, name="circle10")


def lane_change_track(offset: float = 3.5, length: float = 25.0, x0: float = 25.0) -> Track:
    """직선에서 옆으로 offset 만큼 옮기는 차선 변경(코사인 꼴) 하나를 넣은 닫힌 코스. 평가는 차선 변경 구간에서만 한다."""
    xs = np.arange(0.0, 110.0, 0.25)
    y = 0.5 * offset * (1.0 - np.cos(np.pi * np.clip((xs - x0) / length, 0.0, 1.0)))
    R1 = 20.0
    a = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 120)[1:]
    right = np.column_stack([110.0 + R1 * np.cos(a), offset + R1 + R1 * np.sin(a)])
    top = np.column_stack([np.arange(110.0, 0.0, -0.25)[1:], np.full(439, offset + 2 * R1)])
    R2 = 0.5 * (offset + 2 * R1)
    b = np.linspace(0.5 * np.pi, 1.5 * np.pi, 130)[:-1]
    left = np.column_stack([R2 * np.cos(b), R2 + R2 * np.sin(b)])
    xy = np.vstack([np.column_stack([xs, y]), right, top, left])
    return Track(xy, half_width=HALF_WIDTH, ds=0.1, smooth=0.0, name="lane_change")


SCENARIOS = {"lane_change": dict(make=lane_change_track, window=(20.0, 60.0), t_max=lambda v: 75.0 / v),
             "steady_turn": dict(make=circle_track, window=(10.0, 62.0), t_max=lambda v: 70.0 / v)}


def scene_for(track: Track, soil=SOILS["real"]) -> Scene:
    p = tracked_medium()
    return Scene(track, p, GradeProfile((), track.length), CoupledPlant(p, soil))


# ---------------------------------------------------------------------------- 모델
def nikitin_mu(R, mu_max, a, B):
    return mu_max / (a + (1.0 - a) * (R + 0.5 * B) / B)


def nikitin_deriv(x, u, kappa, p, soil, mu_max, a, op=M.CA):
    vx, r = x[3], x[5]
    hb = 0.5 * p.B
    vL, vR = vx - r * hb, vx + r * hb
    FL = M.track_thrust(M.slip_ratio(u[0], vL, p.v_eps, op), p.W_track, p, soil, op)
    FR = M.track_thrust(M.slip_ratio(u[1], vR, p.v_eps, op), p.W_track, p, soil, op)
    RL = soil.f_r * p.W_track * op.tanh(vL / p.v_lat)
    RR = soil.f_r * p.W_track * op.tanh(vR / p.v_lat)
    R = op.sqrt(vx * vx + 1e-4) / op.sqrt(r * r + 1e-6)
    Mr = 0.25 * p.W * p.L * nikitin_mu(R, mu_max, a, p.B) * op.tanh(r / 0.02)
    sd, eyd, ed = M.frenet_kinematics((x[0], x[1], x[2], vx, 0.0, r), kappa, op)
    return op.stack([sd, eyd, ed, (FL + FR - RL - RR) / p.m, 0.0 * vx, (hb * (FR - FL) + hb * (RL - RR) - Mr) / p.Iz])


def make_step_fn(model: str, p, fit: dict, dt: float, substeps: int) -> ca.Function:
    """(x, u, kappa, soil) -> x_next. 'soil' 입력은 쓰지 않는다 (평지)."""
    x, u, k, sf = ca.SX.sym("x", 6), ca.SX.sym("u", 2), ca.SX.sym("kappa"), ca.SX.sym("soil")
    if model == "kin":
        xn = M.frenet_step_kin(x, u, k, p.B, dt, substeps, M.CA)
    elif model == "nikitin":
        ue = effective_input(u, fit["sep_wear"], M.CA)
        z = ca.vertcat(x[0], x[1], x[2], x[3], 0.0, x[5])
        h = dt / substeps
        for _ in range(substeps):
            z = M._rk4(lambda q: nikitin_deriv(q, ue, k, p, fit["sep_soil"], fit["nik_mu"], fit["nik_a"]), z, h)
        xn = z
    elif model == "separate":
        xn = M.frenet_step_dyn(x, effective_input(u, fit["sep_wear"], M.CA), k, p, fit["sep_soil"], dt, substeps, M.CA)
    elif model in ("noslip", "coupled"):
        xn = coupled_step(x, effective_input(u, fit["cpl_wear"], M.CA), k, p, fit["cpl_soil"], dt, substeps, M.CA,
                          couple=model == "coupled")
    else:
        raise ValueError(model)
    return ca.Function(f"step_{model}", [x, u, k, sf], [xn], ["x", "u", "kappa", "soil"], ["x_next"])


def controller(model: str, p, fit: dict) -> TrackedMPC:
    build = lambda kind, params, soil, dt, sub: make_step_fn(model, p, fit, dt, sub)  # noqa: E731
    return TrackedMPC(p, None, HALF_WIDTH, N=15, dt=0.1, substeps=5, funcs=dict(make_step=build))


# ---------------------------------------------------------------------------- 추정
def identify_coupled(st: Steps, p, soil0, stride: int = 2):
    """결합 전단 모델의 흙 값: 최대 전단 응력의 배율 kF (c 와 tan(phi) 에 함께), K, f_r, 오른쪽 궤도 편차."""
    from scipy.optimize import least_squares
    s = st.select(slice(None, None, stride))
    scale = np.array([1.0, 0.03, 0.05, 0.05])

    def soil_of(z):
        return soil0.with_(c=soil0.c * z[0], K=z[1] * scale[1], f_r=z[2] * scale[2], name="coupled_id"), np.tan(soil0.phi) * z[0]

    def res(z):
        so, tp = soil_of(z)
        pred = coupled_step(s.x, effective_input(s.u, z[3] * scale[3]), s.kappa, p, so, s.dt, 10, tan_phi=tp)
        return ((pred[:, 3:] - s.x_next[:, 3:]) / np.array([0.03, 0.03, 0.05])).ravel()

    z0 = np.array([1.0, soil0.K / scale[1], soil0.f_r / scale[2], 0.0])
    o = least_squares(res, z0, bounds=([0.2, 0.2, 0.05, -3.0], [3.0, 4.0, 4.0, 3.0]), loss="soft_l1")
    so, tp = soil_of(o.x)
    return so.with_(phi=float(np.arctan(tp))), float(o.x[3] * scale[3])


def steady_turns(plant: CoupledPlant, speeds, radii, T: float = 12.0):
    """플랜트를 좌우 궤도 속도 명령으로 정상 선회시킨다. 명령은 원하는 (v, R) 이 나오게 고정점 반복으로 맞춘다."""
    p = plant.params
    rows = []
    for v in speeds:
        for R in radii:
            r_t = v / R
            u = np.array(M.track_speeds_for(v, r_t, p.B))
            x = np.array([0.0, 0.0, 0.0, v, 0.0, r_t])
            for _ in range(14):
                for _ in range(int(T / 0.1) // 4):
                    x = plant.step(x, u, 0.1)
                u = u + 0.8 * np.array([(v - x[3]) - 0.5 * p.B * (r_t - x[5]), (v - x[3]) + 0.5 * p.B * (r_t - x[5])])
            ue = u * np.array([1.0, 1.0 - plant.wear_R])
            dW = np.clip(plant.h_cg * p.m * x[3] * x[5] / p.B, -0.45 * p.W, 0.45 * p.W)
            Mr = coupled_forces(x[3], x[4], x[5], ue[0], ue[1], p, plant.soil, WL=p.W_track - dW, WR=p.W_track + dW)[3]
            rows.append(dict(v=float(v), R_cmd=float(R), vx=float(x[3]), vy=float(x[4]), r=float(x[5]), uL=float(u[0]),
                             uR=float(u[1]), R=float(x[3] / max(abs(x[5]), 1e-9)), Mr=float(-Mr),
                             ay=float(x[3] * x[5])))
    return rows


def fit_nikitin(rows, p):
    from scipy.optimize import curve_fit
    R = np.array([q["R"] for q in rows])
    Mr = np.array([q["Mr"] for q in rows])
    f = lambda R_, mu, a: 0.25 * p.W * p.L * nikitin_mu(R_, mu, a, p.B)  # noqa: E731
    (mu, a), _ = curve_fit(f, R, Mr, p0=[0.6, 0.85], bounds=([0.05, 0.3], [2.0, 0.999]))
    return float(mu), float(a)


def model_mr(rows, p, fit):
    """측정한 (vx, vy, r, uL, uR) 에서 모델마다 계산한 선회 저항 모멘트 [N m] (양수가 선회를 막는 방향)."""
    g = lambda k: np.array([q[k] for q in rows])  # noqa: E731
    vx, vy, r, uL, uR = g("vx"), g("vy"), g("r"), g("uL"), g("uR")
    out = {}
    for name, couple in (("coupled", True), ("noslip", False)):
        ue = uR * (1.0 - fit["cpl_wear"])
        out[name] = -coupled_forces(vx, vy, r, uL, ue, p, fit["cpl_soil"], couple=couple)[3]
    out["separate"] = -M.lateral_forces(vy, r, p, fit["sep_soil"])[1]
    out["nikitin"] = 0.25 * p.W * p.L * nikitin_mu(g("R"), fit["nik_mu"], fit["nik_a"], p.B)
    return {k: np.asarray(v, float) for k, v in out.items()}


# ---------------------------------------------------------------------------- 실행
def collect(seed: int = 0) -> Steps:
    """흙 값을 추정할 자료: 두 코스를 운동학 MPC 로 두 속도에서 달린 기록 (속도 측정에 잡음)."""
    p = tracked_medium()
    parts = []
    for name, sc in SCENARIOS.items():
        tr = sc["make"]()
        for v in V_TRAIN:
            r = drive(scene_for(tr), Reference.centerline(tr, v_const=v), controller("kin", p, {}), t_max=sc["t_max"](v))
            parts.append(r.steps)
    return Steps.concat(parts).noisy(NOISE, seed)


def fit_models(seed: int = 0) -> dict:
    p = tracked_medium()
    st = collect(seed)
    sep_soil, sep_wear = identify(st, p, SOILS["theory"])
    cpl_soil, cpl_wear = identify_coupled(st, p, SOILS["theory"])
    plant = CoupledPlant(p, SOILS["real"])
    train = steady_turns(plant, [v / 3.6 for v in SPEEDS_KMH], (8.0, 12.0, 18.0, 30.0))
    mu, a = fit_nikitin(train, p)
    return dict(sep_soil=sep_soil, sep_wear=sep_wear, cpl_soil=cpl_soil, cpl_wear=cpl_wear, nik_mu=mu, nik_a=a,
                n_steps=len(st))


def run_case(args):
    scenario, v, model, fit = args
    sc = SCENARIOS[scenario]
    tr = sc["make"]()
    p = tracked_medium()
    r = drive(scene_for(tr), Reference.centerline(tr, v_const=v), controller(model, p, fit), t_max=sc["t_max"](v))
    lg = r.log
    m = (lg["s"] >= sc["window"][0]) & (lg["s"] <= sc["window"][1]) & (np.arange(len(lg["s"])) < np.argmax(lg["s"]) + 1)
    out = dict(scenario=scenario, v=v, model=model, status=r.metrics["status"], n=int(m.sum()),
               ey_mae=float(np.mean(np.abs(lg["ey"][m]))), ey_max=float(np.max(np.abs(lg["ey"][m]))),
               epsi_mae=float(np.mean(np.abs(lg["epsi"][m]))), v_mae=float(np.mean(np.abs(lg["vx"][m] - v))),
               solve_ms=float(np.mean(lg["solve_ms"])), fallbacks=int(np.sum(lg["fallback"])),
               trace={k: np.round(lg[k][::2], 4).tolist() for k in ("s", "ey", "epsi", "vx", "X", "Y")})
    print(f"{scenario:12s} v={v:4.2f} {model:9s} ey_mae={out['ey_mae']:.4f} m  epsi_mae={out['epsi_mae']:.4f} rad  "
          f"solve={out['solve_ms']:.0f} ms  {out['status']}", flush=True)
    return out


def soil_dict(s):
    return dict(c=float(s.c), phi_deg=float(np.degrees(s.phi)), K=float(s.K), mu_t=float(s.mu_t), f_r=float(s.f_r))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    a = ap.parse_args(argv)
    p = tracked_medium()
    fit = fit_models()
    print("추정:", {k: (soil_dict(v) if hasattr(v, "phi") else v) for k, v in fit.items()}, flush=True)

    # (1) 선회 저항 모멘트 검증: 학습에 쓰지 않은 반지름에서
    plant = CoupledPlant(p, SOILS["real"])
    radii = (6.0, 8.0, 10.0, 14.0, 20.0, 30.0, 45.0)
    rows = steady_turns(plant, [v / 3.6 for v in SPEEDS_KMH], radii)
    mr = model_mr(rows, p, fit)
    table = []
    for v in SPEEDS_KMH:
        idx = [i for i, q in enumerate(rows) if abs(q["v"] * 3.6 - v) < 1e-6]
        true = np.array([rows[i]["Mr"] for i in idx])
        table.append(dict(v_kmh=v, Mr_mean=float(np.mean(true)),
                          **{f"mae_{k}": float(np.mean(np.abs(m[idx] - true))) for k, m in mr.items()},
                          **{f"pct_{k}": float(100.0 * np.mean(np.abs(m[idx] - true) / true)) for k, m in mr.items()}))
        print(f"M_r {v:4.0f} km/h: 실제 평균 {table[-1]['Mr_mean']:.0f} N m, " +
              ", ".join(f"{k} {table[-1]['pct_' + k]:.0f} %" for k in mr), flush=True)

    # (2) 경로 추종 MPC
    cases = [(s, v, m, fit) for s in SCENARIOS for v in V_TEST for m in MODELS]
    with ProcessPoolExecutor(a.jobs) as ex:
        runs = list(ex.map(run_case, cases))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        note="가정값 시뮬레이션. 플랜트는 결합 전단 모델 + 하중 이동 + 궤도 마모 3 % + 속도 제곱 저항.",
        fit=dict(separate=soil_dict(fit["sep_soil"]), separate_wear=fit["sep_wear"], coupled=soil_dict(fit["cpl_soil"]),
                 coupled_wear=fit["cpl_wear"], nikitin=dict(mu_max=fit["nik_mu"], a=fit["nik_a"]), n_steps=fit["n_steps"],
                 plant=soil_dict(SOILS["real"])),
        steady=[dict(q, **{f"Mr_{k}": float(m[i]) for k, m in mr.items()}) for i, q in enumerate(rows)],
        mr_table=table, runs=runs), ensure_ascii=False))
    print("저장:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
