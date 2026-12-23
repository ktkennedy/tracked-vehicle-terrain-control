"""궤도 차량 경로 추종 MPC. 입력은 좌우 궤도 속도 [uL, uR].

상태는 도로 좌표 x = [s, ey, epsi, vx, vy, r] (model.py 머리말).
예측 모델은 둘 중 하나:
  'kin'  미끄럼 없는 기구학 (vx = (uL+uR)/2, vy = 0, r = (uR-uL)/B)
  'dyn'  미끄럼을 아는 동역학 (model.frenet_deriv, 모델이 가정하는 토양으로)
여기에 학습한 잔차 평균을 더할 수 있다. 잔차 특징은 FRENET_STATE + INPUTS 와 'soil'(그 단계의 토양 표지,
지도에서 안다고 가정)에서 고른다.

다중 사격 NLP. 결정 변수 w = [vec(X) 6 x (N+1), vec(U) 2 x N, eps N] (단계별로 이어 붙임).
매개변수 p = [ey_ref, epsi_ref, v_ref, kappa, soil (각 N+1), u_prev (2)].
비용  sum_{k=1..N} q_ey (ey-ey_ref)^2 + q_epsi (epsi-epsi_ref)^2 + q_v (vx-v_ref)^2
      + sum_{k=0..N-1} r_du |u_k - u_{k-1}|^2 (u_{-1} = u_prev) + r_dd ((uR-uL)_k)^2 + 완화 변수 벌점
제약  X_{k+1} = f(X_k, U_k, kappa_k, soil_k),  |ey_k| <= width_scale*half_width + eps_k (k = 1..N),
      |u_k - u_{k-1}| <= du_max dt,  |u| <= u_max,  eps >= 0.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import casadi as ca
import numpy as np

from vsim.tracked import model as M
from vsim.tracked.params import SoilParams, TrackedParams

NX, NU = 6, 2
FEATURE_NAMES = M.FRENET_STATE + M.INPUTS + ("soil",)
_OK = ("Solve_Succeeded", "Solved_To_Acceptable_Level")

SOLVER_OPTS: Dict[str, Any] = {
    "expand": True, "print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
    "ipopt.max_iter": 80, "ipopt.tol": 1e-6, "ipopt.acceptable_tol": 1e-4, "ipopt.acceptable_iter": 5,
    "ipopt.warm_start_init_point": "yes", "ipopt.warm_start_bound_push": 1e-6,
    "ipopt.warm_start_mult_bound_push": 1e-6, "ipopt.mu_init": 1e-3, "ipopt.mu_strategy": "adaptive",
}


@dataclass(frozen=True)
class TrackedWeights:
    q_ey: float = 3.0
    q_epsi: float = 20.0
    q_v: float = 2.0
    r_du: float = 4.0          # 궤도 속도 변화율 [1/(m/s)^2]
    r_dd: float = 0.0          # 좌우 속도 차이 (기본 끔)
    slack_lin: float = 1e3
    slack_quad: float = 1e4


@dataclass
class TrackedNLP:
    """만든 NLP 와 한계. solve_tracked 가 이것을 받아 푼다."""
    N: int
    dt: float
    solver: Any
    f_fn: Any                  # (w, p) -> 비용
    g_fn: Any                  # (w, p) -> 제약
    lbw: np.ndarray
    ubw: np.ndarray
    lbg: np.ndarray
    ubg: np.ndarray
    step_fn: Any               # (x, u, kappa, soil) -> x_next
    wmax: Optional[float] = None   # local_width 로 만들었을 때만: ref 에 ey_max 가 없으면 쓰는 |ey| 한계 [m]

    @property
    def n_w(self) -> int:
        return len(self.lbw)


# ---------------------------------------------------------------------------- 예측 모델
def make_step(kind: str, params: TrackedParams, soil: Optional[SoilParams], dt: float, substeps: int,
              kin_fn: Optional[Callable] = None) -> ca.Function:
    """(x 6, u 2, kappa, soil) -> x_next 인 casadi.Function. 'soil' 입력은 잔차용 (모델 자체는 쓰지 않는다)."""
    f = M.step_function(kind, params, soil, dt, substeps, kin_fn=kin_fn)
    x, u, k, sf = ca.SX.sym("x", NX), ca.SX.sym("u", NU), ca.SX.sym("kappa"), ca.SX.sym("soil")
    return ca.Function(f"step_{kind}", [x, u, k, sf], [f(x, u, k)], ["x", "u", "kappa", "soil"], ["x_next"])


def add_residual(step_fn: ca.Function, mean_fn: ca.Function, feature_names: Sequence[str],
                 target_names: Sequence[str]) -> ca.Function:
    """x_next = step_fn(x, u, kappa, soil) + [잔차 평균을 target 자리에]."""
    x, u, k, sf = ca.SX.sym("x", NX), ca.SX.sym("u", NU), ca.SX.sym("kappa"), ca.SX.sym("soil")
    allv = ca.vertcat(x, u, sf)
    z = ca.horzcat(*[allv[FEATURE_NAMES.index(n)] for n in feature_names])
    mu = mean_fn(z)
    add = [ca.SX(0)] * NX
    for j, n in enumerate(target_names):
        add[M.FRENET_STATE.index(n)] = mu[j]
    return ca.Function("step_res", [x, u, k, sf], [step_fn(x, u, k, sf) + ca.vertcat(*add)],
                       ["x", "u", "kappa", "soil"], ["x_next"])


# ---------------------------------------------------------------------------- NLP
def build_tracked_nlp(step_fn: ca.Function, N: int, dt: float, half_width: float, u_max: float, du_max: float,
                      weights: Optional[TrackedWeights] = None, width_scale: float = 0.8,
                      solver_opts: Optional[Dict[str, Any]] = None, local_width: bool = False) -> TrackedNLP:
    """local_width=False: |ey| 한계가 모든 단계에서 width_scale x half_width 로 같다 (폭이 일정한 도로).
    local_width=True: 한계가 단계마다의 매개변수 ey_max (N+1) 이다. 폭이 변하는 도로에서 그 자리의 폭을 넣는다."""
    w8 = weights if weights is not None else TrackedWeights()
    X = ca.SX.sym("X", NX, N + 1)
    U = ca.SX.sym("U", NU, N)
    E = ca.SX.sym("eps", N)
    P_ey, P_epsi, P_v, P_k, P_s = (ca.SX.sym(n, N + 1) for n in ("ey_ref", "epsi_ref", "v_ref", "kappa", "soil"))
    P_up = ca.SX.sym("u_prev", NU)
    wmax = width_scale * half_width
    if local_width:
        P_w = ca.SX.sym("ey_max", N + 1)
        P, lim, bound = ca.vertcat(P_ey, P_epsi, P_v, P_k, P_s, P_up, P_w), P_w[1:], 0.0
    else:
        P, lim, bound = ca.vertcat(P_ey, P_epsi, P_v, P_k, P_s, P_up), 0.0, wmax

    g_dyn = [X[:, k + 1] - step_fn(X[:, k], U[:, k], P_k[k], P_s[k]) for k in range(N)]
    ey = X[1, 1:].T
    dU = ca.horzcat(U[:, 0] - P_up, U[:, 1:] - U[:, :-1])
    J = w8.q_ey * ca.sumsqr(ey - P_ey[1:]) + w8.q_epsi * ca.sumsqr(X[2, 1:].T - P_epsi[1:]) \
        + w8.q_v * ca.sumsqr(X[3, 1:].T - P_v[1:]) + w8.r_du * ca.sumsqr(dU) \
        + w8.r_dd * ca.sumsqr(U[1, :] - U[0, :]) + w8.slack_lin * ca.sum1(E) + w8.slack_quad * ca.sumsqr(E)
    g = ca.vertcat(*g_dyn, ey - E - lim, ey + E + lim, ca.vec(dU))
    w = ca.vertcat(ca.vec(X), ca.vec(U), E)
    opts = dict(SOLVER_OPTS)
    opts.update(solver_opts or {})
    solver = ca.nlpsol("tracked_mpc", "ipopt", {"x": w, "f": J, "g": g, "p": P}, opts)

    lbw = np.concatenate([np.full(NX * (N + 1), -np.inf), np.full(NU * N, -u_max), np.zeros(N)])
    ubw = np.concatenate([np.full(NX * (N + 1), np.inf), np.full(NU * N, u_max), np.full(N, np.inf)])
    dmax = du_max * dt
    lbg = np.concatenate([np.zeros(NX * N), np.full(N, -np.inf), np.full(N, -bound), np.full(NU * N, -dmax)])
    ubg = np.concatenate([np.zeros(NX * N), np.full(N, bound), np.full(N, np.inf), np.full(NU * N, dmax)])
    return TrackedNLP(N, dt, solver, ca.Function("f", [w, P], [J]), ca.Function("g", [w, P], [g]),
                      lbw, ubw, lbg, ubg, step_fn, wmax if local_width else None)


def param_vector(ref: Dict[str, np.ndarray], u_prev) -> np.ndarray:
    """p = [ey_ref, epsi_ref, v_ref, kappa, soil (각 N+1), u_prev (2)]. ref 에 ey_max 가 있으면 끝에 붙인다 (local_width 용)."""
    return np.concatenate([ref["ey"], ref["epsi"], ref["v"], ref["kappa"], ref["soil"],
                           np.asarray(u_prev, float).reshape(2), np.asarray(ref.get("ey_max", ()), float)])


def solve_tracked(nlp: TrackedNLP, x0, ref: Dict[str, np.ndarray], u_prev, w0):
    """x0 칸을 지금 상태로 묶고 푼다. 성공 (w, info), 실패 (None, info)."""
    lbw, ubw = nlp.lbw.copy(), nlp.ubw.copy()
    wmax = getattr(nlp, "wmax", None)
    if wmax is None:
        ref = {k: v for k, v in ref.items() if k != "ey_max"}
    elif "ey_max" not in ref:
        ref = dict(ref, ey_max=np.full(nlp.N + 1, wmax))
    lbw[:NX] = x0
    ubw[:NX] = x0
    t0 = time.perf_counter()
    try:
        sol = nlp.solver(x0=w0, p=param_vector(ref, u_prev), lbx=lbw, ubx=ubw, lbg=nlp.lbg, ubg=nlp.ubg)
        status = nlp.solver.stats().get("return_status", "unknown")
    except Exception as e:  # pragma: no cover
        sol, status = None, repr(e)
    ms = 1000.0 * (time.perf_counter() - t0)
    info = dict(status=status, solve_ms=ms)
    if sol is None or status not in _OK:
        return None, info
    w = np.asarray(sol["x"]).ravel()
    if not np.all(np.isfinite(w)):
        return None, info
    info["cost"] = float(sol["f"])
    return w, info


def shift_warm_start(w_prev: np.ndarray, N: int, x0) -> np.ndarray:
    """앞 해를 한 칸 민다 (마지막 되풀이). s 는 이어지게, X[0] = x0."""
    nX = NX * (N + 1)
    X = w_prev[:nX].reshape(N + 1, NX)
    U = w_prev[nX:nX + NU * N].reshape(N, NU)
    E = w_prev[nX + NU * N:]
    X = np.vstack([X[1:], X[-1:]])
    U = np.vstack([U[1:], U[-1:]])
    E = np.concatenate([E[1:], E[-1:]])
    X[:, 0] += x0[0] - X[0, 0]
    X[0] = x0
    return np.concatenate([X.ravel(), U.ravel(), E])


def reference_funcs() -> Dict[str, Callable]:
    return dict(make_step=make_step, build_tracked_nlp=build_tracked_nlp, solve_tracked=solve_tracked,
                shift_warm_start=shift_warm_start, add_residual=add_residual)


# ---------------------------------------------------------------------------- 제어기
class TrackedMPC:
    """좌우 궤도 속도 MPC. funcs 로 부품(make_step, build_tracked_nlp, solve_tracked, shift_warm_start,
    add_residual)을 바꿀 수 있다."""

    def __init__(self, params: TrackedParams, model_soil: Optional[SoilParams], half_width: float,
                 kind: str = "dyn", N: int = 15, dt: float = 0.1, substeps: int = 6,
                 weights: Optional[TrackedWeights] = None, width_scale: float = 0.8, residual=None,
                 funcs: Optional[Dict[str, Callable]] = None, kin_fn: Optional[Callable] = None,
                 solver_opts: Optional[Dict[str, Any]] = None):
        self.params, self.model_soil = params, model_soil
        self.half_width = float(half_width)
        self.kind = kind
        self.N, self.dt, self.substeps = int(N), float(dt), int(substeps)
        self.weights = weights if weights is not None else TrackedWeights()
        self.width_scale = float(width_scale)
        self.funcs = reference_funcs()
        self.funcs.update(funcs or {})
        self.kin_fn = kin_fn
        self.solver_opts = solver_opts
        self.residual = residual
        self._dirty = True
        self.reset()

    @property
    def name(self) -> str:
        return f"tracked_mpc_{self.kind}" + ("+gp" if self.residual is not None else "")

    def set_residual(self, residual) -> None:
        self.residual = residual
        self._dirty = True
        self.reset()

    def set_funcs(self, **funcs) -> None:
        self.funcs.update(funcs)
        self._dirty = True
        self.reset()

    def _build(self) -> None:
        t0 = time.perf_counter()
        f = self.funcs
        if self.kin_fn is not None and f["make_step"] is make_step:     # 기구학 식만 바꿈
            step = make_step(self.kind, self.params, self.model_soil, self.dt, self.substeps, kin_fn=self.kin_fn)
        else:
            step = f["make_step"](self.kind, self.params, self.model_soil, self.dt, self.substeps)
        if self.residual is not None:
            step = f["add_residual"](step, self.residual.casadi(), tuple(self.residual.feature_names),
                                     tuple(self.residual.target_names))
        self._step = step
        self.nlp = f["build_tracked_nlp"](step, self.N, self.dt, self.half_width, self.params.u_max,
                                          self.params.du_max, self.weights, self.width_scale, self.solver_opts)
        self.build_time_s = time.perf_counter() - t0
        self._dirty = False

    def reset(self) -> None:
        if self._dirty:
            self._build()
        self._w_prev = None
        self.n_fail_total = 0
        self.n_solves = 0

    def _cold_start(self, x0, ref, u_prev) -> np.ndarray:
        X = np.zeros((self.N + 1, NX))
        X[0] = x0
        U = np.tile(np.asarray(u_prev, float), (self.N, 1))
        for k in range(self.N):
            X[k + 1] = np.asarray(self._step(X[k], U[k], ref["kappa"][k], ref["soil"][k]), float).ravel()
        return np.concatenate([X.ravel(), U.ravel(), np.zeros(self.N)])

    def compute(self, x0: np.ndarray, ref: Dict[str, np.ndarray], u_prev: np.ndarray):
        """x0 Frenet 상태, ref (ey, epsi, v, kappa, soil, s; 길이 N+1), u_prev 지난 주기의 실제 입력.
        반환 (u0 (2,), info)."""
        f = self.funcs
        w0 = self._cold_start(x0, ref, u_prev) if self._w_prev is None \
            else f["shift_warm_start"](self._w_prev, self.N, x0)
        w, info = f["solve_tracked"](self.nlp, x0, ref, u_prev, w0)
        self.n_solves += 1
        ok = w is not None
        if ok:
            self._w_prev = np.asarray(w, float)
        else:
            self.n_fail_total += 1
            self._w_prev = w0
        nX = NX * (self.N + 1)
        X = self._w_prev[:nX].reshape(self.N + 1, NX)
        U = self._w_prev[nX:nX + NU * self.N].reshape(self.N, NU)
        out = dict(solve_time_ms=float(info.get("solve_ms", np.nan)), success=ok, fallback=not ok,
                   status=str(info.get("status", "")), x_pred=X.copy(), u_pred=U.copy(), ref=ref)
        return U[0].copy(), out


__all__ = ["TrackedWeights", "TrackedNLP", "TrackedMPC", "make_step", "add_residual", "build_tracked_nlp",
           "solve_tracked", "shift_warm_start", "param_vector", "reference_funcs", "FEATURE_NAMES", "SOLVER_OPTS"]
