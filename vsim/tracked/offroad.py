"""경사가 있는 야지에서의 궤도 차량: 모델에 없는 효과를 가진 플랜트, 토양 추정, 외란 GP, 주행.

평지 모델(vsim.tracked.model)에 더하는 것
  경사 theta(s)      중심선 방향 오르막이 +. 지면 수직력 W cos(theta), 중력 성분 (-g sin(theta) cos(epsi), +g sin(theta) sin(epsi))
  Hidden             **플랜트에만** 있는 효과 (제어기 모델에는 식이 없다): 원심력에 의한 좌우 하중 이동, 선회할 때 늘어나는
                     주행 저항, 속도 제곱 저항, 오른쪽 궤도 마모. 토양 추정이 '같은 식끼리 맞추기'가 되지 않게 하려고 넣었다
  외란 d (3,)        (vx', vy', r') 에 더하는 가속도. 한 제어 주기 동안 일정하다고 본다

학습 모델 = 토양 파라미터 5 개 (c, phi, K, mu_t, f_r) + 좌우 편차 wear + (검증을 통과하면) 외란 GP d(vx, vy, r, uL, uR).
외란은 '한 주기 뒤 상태 차이'가 아니라 **연속 시간 가속도**이므로 MPC(시간 간격 dt)와 계획(호 길이 간격 ds)에 같은 함수를
간격 환산 없이 쓸 수 있다.

모든 차량·토양·Hidden·경사 값은 가정값이다.
"""
from __future__ import annotations

import os

from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np

from vsim.sim.lookup import PathLookup
from vsim.tracked import model as M
from vsim.tracked.mpc import TrackedMPC, TrackedWeights
from vsim.tracked.params import SoilParams, TrackedParams, get_soil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FEATURES = ("vx", "vy", "r", "uL", "uR")
TARGETS = ("dvx", "dvy", "dr")
SOIL_NAMES = ("c", "phi", "K", "mu_t", "f_r")
SOIL_SCALE = np.array([1e4, 0.3, 0.03, 0.5, 0.05])
SOIL_LO = np.array([0.05, 0.2, 0.2, 0.2, 0.05])          # SOIL_SCALE 로 나눈 값의 한계
SOIL_HI = np.array([3.0, 2.5, 4.0, 2.0, 4.0])
RESID_SCALE = np.array([0.03, 0.03, 0.05])               # 추정 비용의 (vx, vy, r) 척도 [m/s, m/s, rad/s]


# ---------------------------------------------------------------------------- 지형
@dataclass(frozen=True)
class GradeProfile:
    """매끄러운 사다리꼴 경사 구간의 합. zones = ((s0, s1, 경사율), ...), ramp [m] 에 걸쳐 오르고 내린다."""
    zones: Tuple[Tuple[float, float, float], ...] = ()
    length: float = 1.0
    ramp: float = 6.0

    def __call__(self, s):
        """경사각 theta(s) [rad]. s 는 스칼라나 배열, 한 바퀴를 넘어도 된다."""
        s = np.mod(np.asarray(s, float), self.length)
        g = np.zeros_like(s)
        step = lambda z: 0.5 - 0.5 * np.cos(np.pi * np.clip(z, 0.0, 1.0))  # noqa: E731
        for a, b, q in self.zones:
            g = g + q * step((s - a) / self.ramp) * step((b - s) / self.ramp)
        return np.arctan(g)


# ---------------------------------------------------------------------------- 플랜트
@dataclass(frozen=True)
class Hidden:
    """플랜트에만 있는 효과 (가정값). 모두 0 이면 플랜트와 모델의 식이 같다."""
    h_cg: float = 1.1          # 무게중심 높이 [m]: 하중 이동 m h vx r / B
    c_turn: float = 0.03       # 선회할 때 늘어나는 주행 저항 계수 [-]
    r_turn: float = 0.15       # 그 저항이 포화하는 요레이트 척도 [rad/s]
    c_v2: float = 0.004        # 속도 제곱 저항 [1/m] (감속도 = c_v2 vx^2)
    wear_R: float = 0.03       # 오른쪽 궤도·스프로킷 마모: 지면에 전달되는 궤도 속도가 이 비율만큼 느리다 [-]


NO_HIDDEN = Hidden(0.0, 0.0, 0.15, 0.0, 0.0)


def model_accel(vx, vy, r, uL, uR, theta, epsi, p: TrackedParams, soil: SoilParams, d=None, op=M.NP):
    """제어기 모델의 (vx', vy', r'): 평지 모델의 힘 + 경사 + 외란 d."""
    q = p.with_(g=p.g * op.cos(theta))                       # 지면 수직력만 cos(theta) 배
    ax, ay, rd = M.body_accel(vx, vy, r, uL, uR, q, soil, op)
    gs = p.g * op.sin(theta)
    ax, ay = ax - gs * op.cos(epsi), ay + gs * op.sin(epsi)
    if d is not None:
        ax, ay, rd = ax + d[0], ay + d[1], rd + d[2]
    return ax, ay, rd


def plant_accel(vx, vy, r, uL, uR, theta, epsi, p: TrackedParams, soil: SoilParams, hid: Hidden):
    """플랜트의 (vx', vy', r'): 모델의 힘에 좌우 하중 이동과 두 저항을 더한다."""
    uR = uR * (1.0 - hid.wear_R)
    N = p.W * np.cos(theta)
    lim = 0.45 * N
    dW = np.clip(hid.h_cg * p.m * vx * r / p.B, -lim, lim)   # r > 0 (좌선회) 이면 오른쪽 궤도가 더 눌린다
    WL, WR = 0.5 * N - dW, 0.5 * N + dW
    hb = 0.5 * p.B
    vL, vR = vx - r * hb, vx + r * hb
    FL = M.track_thrust(M.slip_ratio(uL, vL, p.v_eps), WL, p, soil)
    FR = M.track_thrust(M.slip_ratio(uR, vR, p.v_eps), WR, p, soil)
    RL = soil.f_r * WL * np.tanh(vL / p.v_lat)
    RR = soil.f_r * WR * np.tanh(vR / p.v_lat)
    Fy, Mlat = M.lateral_forces(vy, r, p.with_(g=p.g * np.cos(theta)), soil)
    extra = hid.c_turn * N * np.tanh(np.abs(r) / hid.r_turn) * np.tanh(vx / p.v_lat) + hid.c_v2 * p.m * vx * np.abs(vx)
    gs = p.g * np.sin(theta)
    ax = (FL + FR - RL - RR - extra) / p.m + vy * r - gs * np.cos(epsi)
    ay = Fy / p.m - vx * r + gs * np.sin(epsi)
    rd = (hb * (FR - FL) + hb * (RL - RR) + Mlat) / p.Iz
    return ax, ay, rd


def plant_losses(vx, vy, r, uL, uR, theta, p: TrackedParams, soil: SoilParams, hid: Hidden) -> Dict[str, np.ndarray]:
    """플랜트가 잃는 일률 [W] (배열 가능): slip, roll, scrub, extra(선회·속도 저항) 과 구동 일률 drive = sum F_j u_j.

    plant_accel 과 같은 힘을 쓴다 (하중 이동, 마모 포함). 계획의 손실(ground_losses)과 달리 숨은 저항도 센다."""
    uR = uR * (1.0 - hid.wear_R)
    N = p.W * np.cos(theta)
    dW = np.clip(hid.h_cg * p.m * vx * r / p.B, -0.45 * N, 0.45 * N)
    hb = 0.5 * p.B
    slip = roll = drive = 0.0
    for u, v, W in ((uL, vx - r * hb, 0.5 * N - dW), (uR, vx + r * hb, 0.5 * N + dW)):
        F = M.track_thrust(M.slip_ratio(u, v, p.v_eps), W, p, soil)
        slip, drive = slip + F * (u - v), drive + F * u
        roll = roll + soil.f_r * W * np.tanh(v / p.v_lat) * v
    k = np.cos(theta)                                        # 횡 마찰은 수직력에 비례
    Fy, Mlat = M.lateral_forces(vy, r, p, soil)
    extra = (hid.c_turn * N * np.tanh(np.abs(r) / hid.r_turn) * np.tanh(vx / p.v_lat) + hid.c_v2 * p.m * vx * np.abs(vx)) * vx
    return dict(slip=slip, roll=roll, scrub=-k * (Fy * vy + Mlat * r), extra=extra, drive=drive)


def driven_energy(scene: "Scene", log: Dict[str, np.ndarray], dt: float = 0.1) -> Dict[str, float]:
    """주행 기록의 한 바퀴 에너지 [MJ]. loss = 네 손실의 합, drive = 구동 일률의 양의 부분(회생 없음)의 합."""
    P = plant_losses(*(log[k] for k in ("vx", "vy", "r", "uL", "uR", "theta")), scene.params, scene.plant.soil, scene.plant.hidden)
    out = {k: float(np.sum(v) * dt * 1e-6) for k, v in P.items() if k != "drive"}
    return dict(out, loss=float(sum(out.values())), drive=float(np.sum(np.maximum(P["drive"], 0.0)) * dt * 1e-6))


class OffroadPlant:
    """전역 좌표 [X, Y, psi, vx, vy, r]. 한 주기 동안 입력·경사·길 방향을 고정하고 RK4 로 적분한다."""

    def __init__(self, params: TrackedParams, soil, grade: GradeProfile, hidden: Hidden = Hidden(), dt: float = 0.005):
        self.params, self.soil, self.grade, self.hidden, self.dt = params, get_soil(soil), grade, hidden, float(dt)

    def step(self, x, u, T: float, s: float, psi_road: float) -> np.ndarray:
        th = float(self.grade(s))
        n = max(1, int(round(T / self.dt)))
        p, so, hid = self.params, self.soil, self.hidden

        def f(z):
            a = plant_accel(z[3], z[4], z[5], u[0], u[1], th, z[2] - psi_road, p, so, hid)
            c, sn = np.cos(z[2]), np.sin(z[2])
            return np.array([z[3] * c - z[4] * sn, z[3] * sn + z[4] * c, z[5], *a])

        x = np.asarray(x, float).copy()
        for _ in range(n):
            x = M._rk4(f, x, T / n)
        return x


# ---------------------------------------------------------------------------- 예측 모델
def offroad_deriv(x, u, kappa, theta, p, soil, d=None, op=M.NP):
    """Frenet 상태 [s, ey, epsi, vx, vy, r] 의 미분 (배열이면 마지막 축이 상태)."""
    if op is M.NP:
        x, u = np.moveaxis(np.asarray(x, float), -1, 0), np.moveaxis(np.asarray(u, float), -1, 0)
    sd, eyd, ed = M.frenet_kinematics(x, kappa, op)
    ax, ay, rd = model_accel(x[3], x[4], x[5], u[0], u[1], theta, x[2], p, soil, d, op)
    return op.stack([sd, eyd, ed, ax, ay, rd])


def offroad_step(x, u, kappa, theta, p, soil, dt, substeps, d=None, op=M.NP):
    """한 제어 주기 (RK4 substeps 번). d 는 (dvx, dvy, dr), 주기 동안 일정."""
    h = dt / substeps
    for _ in range(int(substeps)):
        x = M._rk4(lambda z: offroad_deriv(z, u, kappa, theta, p, soil, d, op), x, h)
    return x


@dataclass
class LearnedModel:
    """계획과 제어가 함께 쓰는 모델: 토양 + (있으면) 외란 GP."""
    soil: SoilParams
    gp: Any = None                       # predict(Z) -> (평균, 표준편차), casadi() -> (1 x 5) -> (1 x 3)
    name: str = "model"
    wear: float = 0.0                    # 오른쪽 궤도 속도 편차 (0 = 없음)

    def disturbance_ca(self) -> Optional[ca.Function]:
        return None if self.gp is None else self.gp.casadi()


def make_offroad_step(mdl: LearnedModel, p: TrackedParams, dt: float, substeps: int) -> ca.Function:
    """MPC 예측: casadi.Function (x 6, u 2, kappa, theta) -> x_next. 외란은 주기 처음의 (x, u) 에서 한 번 구한다."""
    x, u, k, th = ca.SX.sym("x", 6), ca.SX.sym("u", 2), ca.SX.sym("kappa"), ca.SX.sym("theta")
    fn = mdl.disturbance_ca()
    d = None if fn is None else fn(ca.horzcat(x[3], x[4], x[5], u[0], u[1]))
    xn = offroad_step(x, effective_input(u, mdl.wear, M.CA), k, th, p, mdl.soil, dt, substeps, d, M.CA)
    return ca.Function("step_offroad", [x, u, k, th], [xn], ["x", "u", "kappa", "soil"], ["x_next"])


# ---------------------------------------------------------------------------- 자료와 학습
@dataclass
class Steps:
    """제어 주기마다 한 줄. x, x_next: 측정한 Frenet 상태 (n, 6), u (n, 2), kappa, theta (n,)."""
    x: np.ndarray
    u: np.ndarray
    kappa: np.ndarray
    theta: np.ndarray
    x_next: np.ndarray
    dt: float = 0.1

    def __len__(self) -> int:
        return len(self.x)

    def select(self, m) -> "Steps":
        return Steps(self.x[m], self.u[m], self.kappa[m], self.theta[m], self.x_next[m], self.dt)

    @staticmethod
    def concat(items: Sequence["Steps"]) -> "Steps":
        c = lambda n: np.concatenate([getattr(i, n) for i in items], axis=0)  # noqa: E731
        return Steps(c("x"), c("u"), c("kappa"), c("theta"), c("x_next"), items[0].dt)

    def noisy(self, sigma=(0.02, 0.02, 0.01), seed: int = 0) -> "Steps":
        """속도 칸(vx, vy, r)의 측정 잡음 (표준편차, 가정값)."""
        rng = np.random.default_rng(seed)
        a, b = self.x.copy(), self.x_next.copy()
        a[:, 3:] += rng.normal(size=(len(a), 3)) * np.asarray(sigma)
        b[:, 3:] += rng.normal(size=(len(b), 3)) * np.asarray(sigma)
        return replace(self, x=a, x_next=b)


ID_SUBSTEPS = 10


def effective_input(u, wear: float, op=M.NP):
    """좌우 편차 보정: 지면에 전달되는 궤도 속도 (uL, (1 - wear) uR)."""
    if op is M.NP:
        return np.asarray(u, float) * np.array([1.0, 1.0 - wear])
    return ca.vertcat(u[0], (1.0 - wear) * u[1])


def predict_steps(st: Steps, p: TrackedParams, soil: SoilParams, d: Optional[np.ndarray] = None,
                  wear: float = 0.0) -> np.ndarray:
    """모델의 한 주기 예측 (n, 6). d: (n, 3) 외란, wear: 오른쪽 궤도 속도 편차."""
    dd = None if d is None else np.asarray(d, float).T
    return offroad_step(st.x, effective_input(st.u, wear), st.kappa, st.theta, p, soil, st.dt, ID_SUBSTEPS, dd)


def soil_from_vector(z, name: str = "identified") -> SoilParams:
    return SoilParams(name, *(np.asarray(z, float) * SOIL_SCALE))


WEAR_SCALE, WEAR_MAX = 0.05, 0.15


def identify(st: Steps, p: TrackedParams, soil0: SoilParams, with_wear: bool = True, stride: int = 2,
             prior: float = 1.0) -> Tuple[SoilParams, float]:
    """한 주기 속도 예측 오차의 (견고한) 최소제곱으로 토양 5 개와 좌우 편차 wear 를 추정한다. 반환 (soil, wear).

    접지압이 거의 일정한 자료에서는 최대 추진력 A c + W tan(phi) 만 보이고 c 와 phi 를 따로 알 수 없다. prior 는 그
    방향에서 값이 한계까지 흘러가지 않게 soil0 쪽으로 약하게 당기는 가중치다 (척도로 나눈 차이 1 = 잔차 1 개)."""
    from scipy.optimize import least_squares
    s = st.select(slice(None, None, stride))
    z0 = np.append(np.array([getattr(soil0, n) for n in SOIL_NAMES]) / SOIL_SCALE, 0.0)
    wmax = WEAR_MAX / WEAR_SCALE if with_wear else 1e-9
    lo, hi = np.append(SOIL_LO, -wmax), np.append(SOIL_HI, wmax)

    def res(z):
        pred = predict_steps(s, p, soil_from_vector(z[:5]), wear=z[5] * WEAR_SCALE)
        e = (pred[:, 3:] - s.x_next[:, 3:]) / RESID_SCALE
        return np.concatenate([e.ravel(), prior * (z - z0)])

    o = least_squares(res, np.clip(z0, lo, hi), bounds=(lo, hi), loss="soft_l1")
    return soil_from_vector(o.x[:5]), float(o.x[5] * WEAR_SCALE) if with_wear else 0.0


def invert_disturbance(st: Steps, p: TrackedParams, soil: SoilParams, wear: float = 0.0, iters: int = 6) -> np.ndarray:
    """측정한 다음 속도를 정확히 내는 외란 d (n, 3): predict_steps(st, p, soil, d)[:, 3:] = x_next[:, 3:] 의 뉴턴 해."""
    n = len(st)
    d = np.zeros((n, 3))
    h = 1e-4
    for _ in range(iters):
        e = predict_steps(st, p, soil, d, wear)[:, 3:] - st.x_next[:, 3:]
        J = np.stack([(predict_steps(st, p, soil, d + h * np.eye(3)[j], wear)[:, 3:] - st.x_next[:, 3:] - e) / h
                      for j in range(3)], axis=-1)
        d = d - np.linalg.solve(J, e[..., None])[..., 0]
        if np.max(np.abs(e)) < 1e-10:
            break
    return d


def gp_features(st: Steps) -> np.ndarray:
    return np.column_stack([st.x[:, 3:6], st.u])


def fit_disturbance_gp(st: Steps, p: TrackedParams, soil: SoilParams, wear: float = 0.0, n_inducing: int = 40, seed: int = 0):
    """외란 GP. 자료가 많으면 성긴 GP (vsim.learn.sparse_gp)."""
    from threadpoolctl import threadpool_limits      # scikit-learn 이 함께 설치한다
    from vsim.learn.sparse_gp import SparseGPResidual
    g = SparseGPResidual(FEATURES, TARGETS, st.dt, n_inducing=n_inducing, n_subsample=300, seed=seed, n_restarts=1)
    d = invert_disturbance(st, p, soil, wear)
    with threadpool_limits(1):                       # 작은 행렬이라 여러 스레드가 오히려 느리다
        g.fit(gp_features(st), d)
    return g


class GatedGP:
    """외란 GP 에서 검증을 통과한 목표만 쓴다 (통과하지 못한 목표의 평균은 0)."""

    def __init__(self, gp, keep: Sequence[bool]):
        self.gp, self.keep = gp, np.asarray(keep, bool)
        self.feature_names, self.target_names = FEATURES, TARGETS

    def predict(self, Z):
        mu, sd = self.gp.predict(Z)
        return mu * self.keep, sd

    def casadi(self) -> ca.Function:
        z = ca.SX.sym("z", 1, len(FEATURES))
        return ca.Function("gated", [z], [self.gp.casadi()(z) * ca.DM(self.keep.astype(float)).T])


def holdout_blocks(n: int, block: int = 25, every: int = 4) -> np.ndarray:
    """검증 줄 표지 (n,) bool: 길이 block 의 연속 구간을 every 개마다 하나씩 뺀다 (이웃 줄은 서로 닮아서 낱줄로 나누지 않는다)."""
    return (np.arange(n) // block) % every == every - 1


def gate_targets(e_without: np.ndarray, e_with: np.ndarray, z: float = 2.0) -> np.ndarray:
    """목표마다 외란을 넣었을 때 검증 오차 제곱이 표준 오차의 z 배보다 더 줄었는지 (짝지은 비교)."""
    gain = np.asarray(e_without, float) ** 2 - np.asarray(e_with, float) ** 2
    se = np.std(gain, axis=0, ddof=1) / np.sqrt(len(gain))
    return np.mean(gain, axis=0) > z * se


def fit_gated_gp(st: Steps, p: TrackedParams, soil: SoilParams, wear: float = 0.0, n_inducing: int = 40, seed: int = 0):
    """(GatedGP 또는 None, 정보). 따로 뺀 구간의 한 주기 속도 오차가 실제로 줄어든 목표만 남긴다."""
    hold = holdout_blocks(len(st))
    tr, va = st.select(~hold), st.select(hold)
    g = fit_disturbance_gp(tr, p, soil, wear, n_inducing, seed)
    e0 = predict_steps(va, p, soil, None, wear)[:, 3:] - va.x_next[:, 3:]
    mu = g.predict(gp_features(va))[0]
    keep = np.zeros(3, bool)
    for j in range(3):                                   # 목표 하나씩만 넣어 본다
        d = np.zeros_like(mu)
        d[:, j] = mu[:, j]
        e1 = predict_steps(va, p, soil, d, wear)[:, 3:] - va.x_next[:, 3:]
        keep[j] = gate_targets(e0[:, [j]], e1[:, [j]])[0]
    info = dict(keep=keep, rmse_without=np.sqrt(np.mean(e0 ** 2, 0)))
    if not keep.any():
        return None, info
    return GatedGP(fit_disturbance_gp(st, p, soil, wear, n_inducing, seed), keep), info


def one_step_rmse(st: Steps, p: TrackedParams, mdl: LearnedModel) -> np.ndarray:
    """(vx, vy, r) 한 주기 예측 RMSE."""
    d = None if mdl.gp is None else mdl.gp.predict(gp_features(st))[0]
    e = predict_steps(st, p, mdl.soil, d, mdl.wear)[:, 3:] - st.x_next[:, 3:]
    return np.sqrt(np.mean(e ** 2, axis=0))


# ---------------------------------------------------------------------------- 주행
@dataclass
class Scene:
    """한 실험의 고정된 것: 트랙, 차, 경사, 플랜트."""
    track: Any
    params: TrackedParams
    grade: GradeProfile
    plant: OffroadPlant


# 첫 U 턴(약 60~115 m)에서 오르고 둘째 U 턴에서 내려오는 경사 (가정값)
GRADE_ZONES = ((52.0, 108.0, 0.06), (162.0, 218.0, -0.06))


def make_scene(soil="real", hidden: Hidden = Hidden(), zones=GRADE_ZONES, map_dir: str = "maps/tracked_course") -> Scene:
    from vsim.track.track import Track
    from vsim.tracked.params import tracked_medium
    tr = Track.load(map_dir if os.path.exists(map_dir) else os.path.join(ROOT, map_dir))
    p = tracked_medium()
    g = GradeProfile(tuple(zones), tr.length)
    return Scene(tr, p, g, OffroadPlant(p, soil, g, hidden))


def make_controller(scene: Scene, mdl: LearnedModel, N: int = 12, dt: float = 0.1, substeps: int = 5,
                    weights: Optional[TrackedWeights] = None, step_builder: Callable = make_offroad_step,
                    local_width: bool = False) -> TrackedMPC:
    """vsim.tracked.mpc 의 MPC 를 그대로 쓰고 예측 모델만 바꾼다. 매개변수 'soil' 자리에는 그 단계의 경사각을 넣는다."""
    p = scene.params
    build = lambda kind, params, soil, dt_, sub: step_builder(mdl, p, dt_, sub)  # noqa: E731
    w = weights or TrackedWeights(q_ey=3.0, q_epsi=20.0, q_v=2.0, r_du=4.0)
    funcs = dict(make_step=build)
    if local_width:                                      # 단계마다 그 자리의 도로 폭을 받는 MPC (drive 의 edge_buffer 와 함께)
        from functools import partial
        from vsim.tracked.mpc import build_tracked_nlp
        funcs["build_tracked_nlp"] = partial(build_tracked_nlp, local_width=True)
    return TrackedMPC(p, mdl.soil, scene.track.half_width_min, N=N, dt=dt, substeps=substeps, weights=w, funcs=funcs)


@dataclass
class DriveResult:
    log: Dict[str, np.ndarray]
    metrics: Dict[str, Any]
    steps: Steps


def drive(scene: Scene, reference, ctrl: TrackedMPC, t_max: float = 120.0, body_half: Optional[float] = None,
          edge_buffer: Optional[float] = None, start: Optional[Sequence[float]] = None) -> DriveResult:
    """기준 궤적을 한 바퀴 따라간다. dev = ey - ey_ref (계획에서 벗어난 거리), 가장자리 여유 = 폭/2 - |ey| - 차 폭/2.

    edge_buffer [m] 를 주면 제어기에 그 자리의 도로 폭을 알려 준다: 예측 단계마다 |ey| <= 폭/2 - 차 폭/2 - edge_buffer.
    제어기는 make_controller(..., local_width=True) 로 만든 것이어야 한다 (아니면 이 값은 쓰이지 않는다).
    주지 않으면 제어기는 도로에서 가장 좁은 곳의 폭 하나만 안다 (폭이 일정한 도로용, 이전 방식).
    start = (vy, r, uL, uR): 출발선에서의 값. 주지 않으면 옆 속도와 요레이트 0, 두 궤도 속도는 기준 속도로 출발한다
    (출발선이 급커브 안에 있으면 그 순간 차가 돌고 있지 않아 바로 벗어날 수 있다)."""
    tr, p, plant = scene.track, scene.params, scene.plant
    L, dt = tr.length, ctrl.dt
    bh = 0.5 * p.body_width if body_half is None else body_half
    ctrl.reset()
    ey0, ep0, v0 = reference.ey_ref(0.0), reference.epsi_ref(0.0), reference.v_ref_c(0.0)
    X0, Y0, psi0 = tr.frenet_to_global(0.0, ey0, ep0)
    x = np.array([X0, Y0, psi0, v0, 0.0, 0.0])
    u = np.array([v0, v0])
    if start is not None:
        x[4:], u = np.asarray(start[:2], float), np.clip(np.asarray(start[2:], float), -p.u_max, p.u_max)
    keys = "t s ey epsi vx vy r uL uR ey_ref v_ref theta solve_ms fallback X Y".split()
    log: Dict[str, List[float]] = {k: [] for k in keys}
    rows, s_hint, s_prev, xF_prev = [], 0.0, 0.0, None
    status, lap, travelled = "timeout", float("nan"), 0.0
    for k in range(int(t_max / dt) + 1):
        s, ey, epsi = tr.global_to_frenet(x[0], x[1], x[2], s_hint)
        ds = (s - s_prev + 0.5 * L) % L - 0.5 * L
        travelled += ds if k > 0 else 0.0
        wrapped = travelled > 0.5 * L and s < s_prev - 0.5 * L
        xF = np.array([s, ey, epsi, x[3], x[4], x[5]])
        if xF_prev is not None:
            nx = xF.copy()
            nx[0] = xF_prev[0] + ((s - xF_prev[0] + 0.5 * L) % L - 0.5 * L)
            rows[-1].append(nx)
        if wrapped:
            frac = (L - s_prev) / max(s + L - s_prev, 1e-9)        # 결승선을 지난 시각을 주기 안에서 보간
            status, lap = "completed", (k - 1 + frac) * dt
            break
        if abs(ey) > tr.half_width(s) - bh + 0.5:                 # 차체가 가장자리를 0.5 m 넘게 벗어나면 중단
            status = "off track"
            break
        s_hint = s_prev = s
        h = PathLookup(reference, s, s, x[3]).horizon(ctrl.N, dt)
        ref = {n: np.asarray(h[n], float).reshape(-1) for n in ("s", "ey", "epsi", "v", "kappa")}
        ref["soil"] = np.asarray(scene.grade(ref["s"]), float)
        if edge_buffer is not None:
            ref["ey_max"] = np.maximum(np.asarray(tr.half_width(ref["s"]), float) - bh - edge_buffer, 0.0)
        cmd, info = ctrl.compute(xF, ref, u)
        u = np.clip(u + np.clip(cmd - u, -p.du_max * dt, p.du_max * dt), -p.u_max, p.u_max)
        kap, th = float(tr.kappa(s)), float(scene.grade(s))
        for n, v in zip(keys, (k * dt, s, ey, epsi, x[3], x[4], x[5], u[0], u[1], reference.ey_ref(s),
                               reference.v_ref_c(s), th, info["solve_time_ms"], float(info["fallback"]), x[0], x[1])):
            log[n].append(float(v))
        rows.append([xF, u.copy(), kap, th])
        xF_prev = xF
        x = plant.step(x, u, dt, s, x[2] - epsi)
    rows = [r for r in rows if len(r) == 5]
    lg = {k: np.asarray(v) for k, v in log.items()}
    st = Steps(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
               np.array([r[3] for r in rows]), np.array([r[4] for r in rows]), dt)
    dev = lg["ey"] - lg["ey_ref"]
    margin = np.array([tr.half_width(s) for s in lg["s"]]) - np.abs(lg["ey"]) - bh
    m = dict(status=status, lap_time=lap, dev_rms=float(np.sqrt(np.mean(dev ** 2))), dev_max=float(np.max(np.abs(dev))),
             edge_margin_min=float(np.min(margin)), v_err_rms=float(np.sqrt(np.mean((lg["vx"] - lg["v_ref"]) ** 2))),
             solve_ms_mean=float(np.mean(lg["solve_ms"])), fallbacks=int(np.sum(lg["fallback"])))
    return DriveResult(lg, m, st)
