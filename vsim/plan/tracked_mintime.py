"""궤도 차량의 최소 시간 궤적 계획. 독립 변수는 중심선 호 길이 s (닫힌 트랙, 균일 격자 M 점).

바퀴 차량의 최소 시간 계획은 보통 질점 + 마찰원을 쓴다. 궤도 차량은 선회 자체가 추진력을 쓰므로(선회 저항을 좌우 추진력 차로
이긴다) 질점으로는 '선회하면서 얼마나 오를 수 있나'를 표현할 수 없다. 그래서 MPC 와 **같은 동역학 모델**(LearnedModel:
토양 + 외란 GP)을 결함 제약에 그대로 쓴다.

마디 변수  w_i = (ey, epsi, vx, vy, r, uL, uR)
결함       ey, epsi, vx 는 사다리꼴, vy, r 은 후진 오일러 (수십 ms 의 빠른 모드가 격자 간격보다 짧다: 사다리꼴이면 진동한다)
추진력 예산  |h(i_j L / K)| <= eta, j = L, R.  h 는 최대 추진력에 대한 비율 (model.thrust_shape). 1 - eta 가 제어의 몫으로 남는다
입력 변화율  |u' | <= rate_frac * du_max
비용       랩 시간 + w_energy x 지면에서 잃는 에너지 + 작은 정규화 (입력 변화).  w_energy = 0 이면 최소 시간
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

import casadi as ca
import numpy as np

from vsim.tracked import model as M
from vsim.tracked.offroad import LearnedModel, Scene, model_accel
from vsim.tracked.params import SoilParams, TrackedParams

NV = 7
NAMES = ("ey", "epsi", "vx", "vy", "r", "uL", "uR")
SCALE = np.array([1.0, 0.2, 3.0, 0.1, 0.2, 3.0, 3.0])        # 풀이 안에서 쓰는 변수 척도


@dataclass(frozen=True)
class TrackedPlanLimits:
    eta: float = 0.8               # 추진력 예산 (0~1)
    v_min: float = 0.5
    v_max: float = 6.0
    margin: float = 0.4            # 차체 옆면에서 가장자리까지 남길 거리 [m]
    rate_frac: float = 0.6         # 구동계 변화율 가운데 계획이 쓰는 몫
    epsi_max: float = 0.6
    w_du: float = 2e-3             # 정규화 가중치
    w_energy: float = 0.0          # lambda [s/MJ]: 손실 1 MJ 를 줄이려고 더 써도 되는 시간


@dataclass
class TrackedPlan:
    s: np.ndarray
    W: np.ndarray                  # (M, 7) = NAMES
    kappa: np.ndarray
    theta: np.ndarray
    lap_time: float
    status: str
    solve_s: float
    limits: TrackedPlanLimits
    model_name: str
    energy: float = float("nan")   # 계획 모델로 계산한 한 바퀴 손실 에너지 [MJ]

    def col(self, name: str) -> np.ndarray:
        return self.W[:, NAMES.index(name)]

    @property
    def ok(self) -> bool:
        return self.status in ("Solve_Succeeded", "Solved_To_Acceptable_Level")


def thrust_use(vx, r, uL, uR, p: TrackedParams, soil: SoilParams, op=M.NP):
    """좌우 궤도의 추진력 이용률 (F_j / F_max,j), 부호는 구동 +."""
    hb = 0.5 * p.B
    return tuple(M.thrust_shape(M.slip_ratio(u, v, p.v_eps, op) * p.L / soil.K, op)
                 for u, v in ((uL, vx - r * hb), (uR, vx + r * hb)))


def ground_losses(vx, vy, r, uL, uR, p: TrackedParams, soil: SoilParams, op=M.NP):
    """지면에서 열로 잃는 일률 [W]: (궤도 미끄럼, 주행 저항, 옆으로 끌림). uL, uR 은 지면에 전달되는 궤도 속도.

    미끄럼  sum F_j (u_j - v_j),   주행 저항  sum R_j v_j,   끌림  -(F_y vy + M_lat r).  셋 다 0 이상이다.
    구동 일률 sum F_j u_j = 세 손실 + 운동 에너지와 위치 에너지의 변화율. 닫힌 코스를 주기적으로 돌면 변화의 합이 0 이다."""
    hb = 0.5 * p.B
    slip = roll = 0.0
    for u, v in ((uL, vx - r * hb), (uR, vx + r * hb)):
        F = M.track_thrust(M.slip_ratio(u, v, p.v_eps, op), p.W_track, p, soil, op)
        slip = slip + F * (u - v)
        roll = roll + soil.f_r * p.W_track * op.tanh(v / p.v_lat) * v
    Fy, Mlat = M.lateral_forces(vy, r, p, soil, op)
    return slip, roll, -(Fy * vy + Mlat * r)


def step_defects(x, xn, d, dn, ds):
    """이웃한 두 마디의 결함 5 개. x, xn: (ey, epsi, vx, vy, r) 의 이 마디·다음 마디 값, d, dn: 호 길이 미분.

    느린 셋은 사다리꼴, 빠른 둘(vy, r)은 다음 마디의 미분만 쓰는 후진 오일러."""
    slow = [xn[j] - x[j] - 0.5 * ds * (d[j] + dn[j]) for j in range(3)]
    fast = [xn[j] - x[j] - ds * dn[j] for j in (3, 4)]
    return slow + fast


def turn_budget(p: TrackedParams, soil: SoilParams, eta: float = 1.0) -> dict:
    """횡 마찰이 포화한 정상 선회(느린 속도)의 추진력 예산과, 남은 추진력으로 오를 수 있는 경사율."""
    F = p.A * soil.c + p.W_track * np.tan(soil.phi)
    dF = 2.0 * (soil.mu_t * p.W * p.L / 4.0) / p.B              # (B/2)(F_R - F_L) = mu_t W L / 4
    left = 2.0 * eta * F - dF                                   # 바깥 궤도가 eta F 일 때 두 궤도의 합
    sin_t = np.clip(left / p.W - soil.f_r, -1.0, 1.0)
    sin_s = np.clip(2.0 * eta * F / p.W - soil.f_r, -1.0, 1.0)
    return dict(F_max=F, dF=dF, turn_share=dF / (2.0 * F), grade_turn=float(np.tan(np.arcsin(sin_t))),
                grade_straight=float(np.tan(np.arcsin(sin_s))))


def node_model(ey, epsi, vx, vy, r, uL, uR, kappa, theta, p, mdl: LearnedModel, dist_fn=None, op=M.NP,
               use_fn=thrust_use, d_fixed=None):
    """(s' [m/s], (ey', epsi', vx', vy', r') 의 시간 미분, (이용률 L, R)). d_fixed: 마디에 미리 구해 둔 외란 (있으면 dist_fn 대신)."""
    d = d_fixed
    if d is None and dist_fn is not None:
        d = dist_fn(ca.horzcat(vx, vy, r, uL, uR))
    uR = (1.0 - mdl.wear) * uR                           # 외란의 특징은 명령한 uR, 힘은 전달된 uR 로
    sd, eyd, ed = M.frenet_kinematics((0.0, ey, epsi, vx, vy, r), kappa, op)
    ax, ay, rd = model_accel(vx, vy, r, uL, uR, theta, epsi, p, mdl.soil, d, op)
    return sd, (eyd, ed, ax, ay, rd), use_fn(vx, r, uL, uR, p, mdl.soil, op)


def initial_guess(kappa, ds, p: TrackedParams, soil: SoilParams, lim: TrackedPlanLimits) -> np.ndarray:
    """중심선을 따라 보수적인 속도로 도는 추정. 미끄럼은 선회 저항을 이기는 데 드는 만큼만 대충 넣는다."""
    from vsim.track.reference import speed_profile
    v = np.clip(speed_profile(kappa, ds, 0.5, 0.3, -0.5, min(lim.v_max, 4.0)), lim.v_min + 0.1, None)
    r = v * kappa
    F = p.A * soil.c + p.W_track * np.tan(soil.phi)
    use = np.clip(soil.mu_t * p.W * p.L / 4.0 / p.B / F, 0.0, 0.7) * np.tanh(r / 0.05)
    xs = np.linspace(0.0, 30.0, 600)
    slip = np.interp(np.abs(use), M.thrust_shape(xs), xs) * np.sign(use) * soil.K / p.L
    return np.column_stack([np.zeros_like(v), np.zeros_like(v), v, np.zeros_like(v), r,
                            (v - 0.5 * p.B * r) * (1.0 - slip), (v + 0.5 * p.B * r) * (1.0 + slip)])


def plan_tracked(scene: Scene, mdl: LearnedModel, lim: TrackedPlanLimits = TrackedPlanLimits(), M_nodes: int = 220,
                 W0: Optional[np.ndarray] = None, use_fn=thrust_use, defect_fn=step_defects,
                 loss_fn=ground_losses, max_iter: int = 600, d_nodes: Optional[np.ndarray] = None) -> TrackedPlan:
    """mdl 의 모델로 최소 시간 궤적을 푼다. W0 (M, 7) 이 있으면 그 해에서 출발한다.
    d_nodes (M, 3): 마디마다 미리 구해 둔 외란 가속도. 주면 mdl 의 GP 를 최적화 안에 넣지 않고 이 값을 상수로 더한다
    (Su 외 2023 처럼 GP 를 최적화 전에 평가하는 방식).
    use_fn, defect_fn, loss_fn 은 바꿔 끼울 수 있는 식."""
    tr, p = scene.track, scene.params
    n = int(M_nodes)
    s = np.arange(n) * tr.length / n
    ds = tr.length / n
    kap = np.asarray(tr.kappa(s), float)
    th = np.asarray(scene.grade(s), float)
    hw = np.asarray(tr.half_width(s), float) - 0.5 * p.body_width - lim.margin

    # 마디 하나의 식을 함수로 만들어 M 번 부른다 (식 그래프가 작다)
    z, k_, t_, d_ = ca.SX.sym("z", NV), ca.SX.sym("k"), ca.SX.sym("th"), ca.SX.sym("d", 3)
    q = [z[j] * SCALE[j] for j in range(NV)]
    sd, xd, use = node_model(*q, k_, t_, p, mdl, None if d_nodes is not None else mdl.disturbance_ca(), M.CA, use_fn,
                             d_fixed=None if d_nodes is None else d_)
    loss = sum(loss_fn(q[2], q[3], q[4], q[5], (1.0 - mdl.wear) * q[6], p.with_(g=p.g * ca.cos(t_)), mdl.soil, M.CA))
    node = ca.Function("node", [z, k_, t_, d_], [ca.vertcat(*[e / sd for e in xd]), 1.0 / sd, ca.vertcat(*use), sd,
                                             1e-6 * loss / sd]).expand()

    Z = ca.MX.sym("Z", NV, n)
    D, T, U, SD, E = node.map(n)(Z, ca.DM(kap).T, ca.DM(th).T, ca.DM(np.zeros((n, 3)) if d_nodes is None else np.asarray(d_nodes, float)).T)         # D (5, n): 호 길이 미분
    roll = lambda A: ca.horzcat(A[:, 1:], A[:, 0])  # noqa: E731
    X = Z[:5, :] * ca.repmat(ca.DM(SCALE[:5]), 1, n)
    Xn, Dn = roll(X), roll(D)
    rows = lambda A: [A[j, :] for j in range(5)]  # noqa: E731
    defects = ca.vertcat(*[e / SCALE[j] for j, e in enumerate(defect_fn(rows(X), rows(Xn), rows(D), rows(Dn), ds))])
    Uu = Z[5:, :] * SCALE[5]
    dU = (roll(Uu) - Uu) / ds
    rate = dU * ca.repmat(SD, 2, 1)
    lap = ds * ca.sum2(T)
    energy = ds * ca.sum2(E)                                        # [MJ]
    J = lap + lim.w_du * ds * ca.sumsqr(dU)
    if lim.w_energy > 0.0:
        J = J + lim.w_energy * energy
    g = ca.vertcat(ca.vec(defects), ca.vec(U), ca.vec(rate))
    rmax = lim.rate_frac * p.du_max
    lbg = np.concatenate([np.zeros(5 * n), np.full(2 * n, -lim.eta), np.full(2 * n, -rmax)])
    ubg = np.concatenate([np.zeros(5 * n), np.full(2 * n, lim.eta), np.full(2 * n, rmax)])
    lb = np.column_stack([-hw, np.full(n, -lim.epsi_max), np.full(n, lim.v_min), np.full(n, -2.0), np.full(n, -1.5),
                          np.full(n, -p.u_max), np.full(n, -p.u_max)]) / SCALE
    ub = np.column_stack([hw, np.full(n, lim.epsi_max), np.full(n, lim.v_max), np.full(n, 2.0), np.full(n, 1.5),
                          np.full(n, p.u_max), np.full(n, p.u_max)]) / SCALE
    w = ca.vec(Z)
    solver = ca.nlpsol("tracked_plan", "ipopt", {"x": w, "f": J, "g": g},
                       {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes", "ipopt.max_iter": max_iter,
                        "ipopt.tol": 1e-5, "ipopt.acceptable_tol": 1e-4, "ipopt.mu_strategy": "adaptive"})
    G0 = initial_guess(kap, ds, p, mdl.soil, lim) if W0 is None else np.asarray(W0, float)
    t0 = time.perf_counter()
    sol = solver(x0=np.clip(G0 / SCALE, lb, ub).ravel(), lbx=lb.ravel(), ubx=ub.ravel(), lbg=lbg, ubg=ubg)
    W = np.asarray(sol["x"]).reshape(n, NV) * SCALE
    lt, en = (float(v) for v in ca.Function("lap", [w], [lap, energy])(sol["x"]))
    return TrackedPlan(s, W, kap, th, lt, str(solver.stats()["return_status"]), time.perf_counter() - t0, lim, mdl.name, en)


def to_reference(scene: Scene, plan: TrackedPlan, name: str = "tracked_plan"):
    """TrackedPlan -> vsim Reference (ey, epsi, v 를 트랙 격자로). MPC 는 이 셋을 따라간다."""
    from vsim.track.reference import Reference
    tr = scene.track
    f = lambda a: np.interp(tr.s, plan.s, a, period=tr.length)  # noqa: E731
    v = f(plan.col("vx"))
    return Reference(tr, tr.curve, v, f(plan.col("ey")), f(plan.col("epsi")), v.copy(), name=name)


__all__ = ["TrackedPlanLimits", "TrackedPlan", "plan_tracked", "to_reference", "thrust_use", "ground_losses", "node_model", "step_defects",
           "turn_budget",
           "initial_guess", "NAMES", "NV", "SCALE"]
