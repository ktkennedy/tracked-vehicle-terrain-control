"""궤도 차량(스키드 스티어) 모델 — 기구학과 동역학.

좌표: 차체 좌표 x 앞, y 왼쪽, r 반시계(좌선회) 양수. 왼쪽 궤도는 y = +B/2, 오른쪽은 y = -B/2.
입력 u = [uL, uR]: 좌우 궤도 속도 [m/s] (= 스프로킷 반지름 x 스프로킷 각속도). 구동계는 이 속도를 그대로 낸다고 본다.

기구학 (미끄럼 없음)       v = (uR + uL) / 2,   r = (uR - uL) / B
궤도 ICR 기구학 궤도 순간 회전 중심의 y 좌표 yL, yR 와 차체 ICR 의 x 좌표 xc 로
                           r = (uR - uL) / (yL - yR),  vx = (uR yL - uL yR) / (yL - yR),  vy = -xc r
동역학 (상태 [X, Y, psi, vx, vy, r] 또는 Frenet [s, ey, epsi, vx, vy, r])
  궤도 j 의 지면 속도  v_j = vx - r y_j
  미끄럼률            i_j = (u_j - v_j) / sqrt(u_j^2 + v_eps^2)        ← 저속 특이점 처리 (아래)
  종 추진력 (Janosi–Hanamoto 를 접지 길이로 적분, 접지압 균일)
                      F_j = (A c + W_j tan(phi)) h(i_j L / K),  h(x) = sign(x) [1 - (1 - e^{-|x|}) / |x|]
  주행 저항            R_j = f_r W_j tanh(v_j / v_lat)
  횡 마찰 (궤도 길이 방향 n_seg 조각, 두 궤도 합)
                      F_y = - sum_k mu_t (W / n) tanh((vy + r x_k) / v_lat),   M_lat = sum_k x_k F_y,k
  운동 방정식          m (vx' - vy r) = F_L + F_R - R_L - R_R
                      m (vy' + vx r) = F_y
                      Iz r'          = (B/2)(F_R - F_L) + (B/2)(R_L - R_R) + M_lat

저속 특이점: 고전적 정의 i = (u - v)/u (구동) 는 u -> 0 에서 발산한다. 여기서는 분모를 sqrt(u^2 + v_eps^2) 로 바꿔 어디서나 유한하고 매끄럽게 했다.
|u| >> v_eps 에서는 고전적 정의와 같고, 정지 근처에서는 미끄럼 속도 (u - v) 에 비례하는 점성 마찰처럼 동작한다.
횡 마찰의 부호 함수(Coulomb)도 v = 0 에서 불연속이므로 tanh(v / v_lat) 로 매끄럽게 했다.
두 정규화 속도는 수치 처리를 위한 가정값이고 물리 상수가 아니다.

단순화 (가정): 접지압 균일, 좌우 하중 이동 없음, 종 추진력과 횡 마찰을 따로 계산(실제로는 한 전단 응력을 나눠 쓴다),
횡 마찰은 전단 변위의 누적 없이 미끄럼 속도의 부호만 본다, 침하·불도저 저항 없음.
식은 numpy 와 CasADi 가 같은 코드(연산 모음 op 만 바꿈)를 쓴다.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Callable, Optional

import casadi as ca
import numpy as np

from vsim.tracked.params import SoilParams, TrackedParams

NP = SimpleNamespace(sin=np.sin, cos=np.cos, tanh=np.tanh, sqrt=np.sqrt, expm1=np.expm1, exp=np.exp,
                     stack=lambda xs: np.stack(np.broadcast_arrays(*xs), axis=-1), lib="numpy")
CA = SimpleNamespace(sin=ca.sin, cos=ca.cos, tanh=ca.tanh, sqrt=ca.sqrt, expm1=ca.expm1, exp=ca.exp,
                     stack=lambda xs: ca.vertcat(*xs), lib="casadi")

GLOBAL_STATE = ("X", "Y", "psi", "vx", "vy", "r")
FRENET_STATE = ("s", "ey", "epsi", "vx", "vy", "r")
INPUTS = ("uL", "uR")
_TINY = 1e-6        # |x| 를 sqrt(x^2 + tiny^2) 로 매끄럽게 (h 의 0 근처)


# ---------------------------------------------------------------------------- 기구학
def skid_steer_kinematics(uL, uR, B):
    """미끄럼 없는 스키드 스티어: (v, r)."""
    return 0.5 * (uR + uL), (uR - uL) / B


def track_speeds_for(v, r, B):
    """원하는 (v, r) 를 내는 (uL, uR) (미끄럼 없음)."""
    return v - 0.5 * B * r, v + 0.5 * B * r


def icr_kinematics(uL, uR, yL, yR, xc):
    """궤도 ICR 기구학: (vx, vy, r). 미끄럼이 없으면 yL = B/2, yR = -B/2, xc = 0."""
    r = (uR - uL) / (yL - yR)
    vx = (uR * yL - uL * yR) / (yL - yR)
    return vx, -xc * r, r


def slip_ratio(u, v, v_eps, op=NP):
    """미끄럼률 i = (u - v) / sqrt(u^2 + v_eps^2). u: 궤도 속도, v: 그 궤도의 지면 속도."""
    return (u - v) / op.sqrt(u * u + v_eps * v_eps)


# ---------------------------------------------------------------------------- 힘
def thrust_shape(x, op=NP):
    """h(x) = sign(x) [1 - (1 - e^{-|x|}) / |x|], x = i L / K. 홀함수, 0 근처에서 x/2, |x| -> inf 에서 ±1."""
    a = op.sqrt(x * x + _TINY * _TINY)
    g = 1.0 + op.expm1(-a) / a          # = 1 - (1 - e^{-a}) / a  (expm1 로 작은 a 에서 소거 오차를 피한다)
    return (x / a) * g


def track_thrust(i, W_track, p: TrackedParams, soil: SoilParams, op=NP):
    """궤도 한 줄의 종 추진력 [N] (Janosi–Hanamoto 를 접지 길이로 적분, 접지압 균일)."""
    F_max = p.A * soil.c + W_track * np.tan(soil.phi)
    return F_max * thrust_shape(i * p.L / soil.K, op)


def segment_positions(p: TrackedParams) -> np.ndarray:
    """궤도 조각 중심의 x 좌표 (n_seg,), 앞이 +."""
    n = int(p.n_seg)
    return -0.5 * p.L + (np.arange(n) + 0.5) * p.L / n


def lateral_forces(vy, r, p: TrackedParams, soil: SoilParams, op=NP):
    """두 궤도의 횡 마찰 합 (F_y [N], M_lat [N m])."""
    xs = segment_positions(p)
    w = soil.mu_t * p.W / len(xs)
    Fy = 0.0
    Mz = 0.0
    for xk in xs:
        f = -w * op.tanh((vy + r * float(xk)) / p.v_lat)
        Fy = Fy + f
        Mz = Mz + float(xk) * f
    return Fy, Mz


def body_forces(vx, vy, r, uL, uR, p: TrackedParams, soil: SoilParams, op=NP,
                slip_fn: Optional[Callable] = None):
    """차체 좌표의 (Fx, Fy, Mz). slip_fn(u, v, v_eps) 를 주면 미끄럼률을 그것으로."""
    hb = 0.5 * p.B
    vL = vx - r * hb
    vR = vx + r * hb
    sf = slip_fn if slip_fn is not None else (lambda u, v, e: slip_ratio(u, v, e, op))
    iL = sf(uL, vL, p.v_eps)
    iR = sf(uR, vR, p.v_eps)
    Wt = p.W_track
    FL = track_thrust(iL, Wt, p, soil, op)
    FR = track_thrust(iR, Wt, p, soil, op)
    RL = soil.f_r * Wt * op.tanh(vL / p.v_lat)
    RR = soil.f_r * Wt * op.tanh(vR / p.v_lat)
    Fy, Mlat = lateral_forces(vy, r, p, soil, op)
    Fx = FL + FR - RL - RR
    Mz = hb * (FR - FL) + hb * (RL - RR) + Mlat
    return Fx, Fy, Mz


def body_accel(vx, vy, r, uL, uR, p: TrackedParams, soil: SoilParams, op=NP, slip_fn=None):
    """(vx', vy', r')."""
    Fx, Fy, Mz = body_forces(vx, vy, r, uL, uR, p, soil, op, slip_fn)
    return Fx / p.m + vy * r, Fy / p.m - vx * r, Mz / p.Iz


# ---------------------------------------------------------------------------- 상태 미분
def global_deriv(x, u, p: TrackedParams, soil: SoilParams, op=NP, slip_fn=None):
    """전역 좌표 상태 [X, Y, psi, vx, vy, r] 의 미분 (numpy 는 (6,) 또는 (..., 6))."""
    if op is NP:
        x = np.moveaxis(np.asarray(x, float), -1, 0)
        u = np.moveaxis(np.asarray(u, float), -1, 0)
    psi, vx, vy, r = x[2], x[3], x[4], x[5]
    ax, ay, rd = body_accel(vx, vy, r, u[0], u[1], p, soil, op, slip_fn)
    return op.stack([vx * op.cos(psi) - vy * op.sin(psi), vx * op.sin(psi) + vy * op.cos(psi), r, ax, ay, rd])


def frenet_kinematics(x, kappa, op=NP):
    """Frenet 위치 미분 (s', ey', epsi') — vsim.control.frenet_model 과 같은 식."""
    ey, epsi, vx, vy, r = x[1], x[2], x[3], x[4], x[5]
    s_dot = (vx * op.cos(epsi) - vy * op.sin(epsi)) / (1.0 - ey * kappa)
    return s_dot, vx * op.sin(epsi) + vy * op.cos(epsi), r - kappa * s_dot


def frenet_deriv(x, u, kappa, p: TrackedParams, soil: SoilParams, op=NP):
    """Frenet 상태 [s, ey, epsi, vx, vy, r] 의 미분 (동역학 모델)."""
    if op is NP:
        x = np.moveaxis(np.asarray(x, float), -1, 0)
        u = np.moveaxis(np.asarray(u, float), -1, 0)
    sd, eyd, ed = frenet_kinematics(x, kappa, op)
    ax, ay, rd = body_accel(x[3], x[4], x[5], u[0], u[1], p, soil, op)
    return op.stack([sd, eyd, ed, ax, ay, rd])


def _rk4(f, x, h):
    k1 = f(x)
    k2 = f(x + 0.5 * h * k1)
    k3 = f(x + 0.5 * h * k2)
    k4 = f(x + h * k3)
    return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def frenet_step_dyn(x, u, kappa, p, soil, dt, substeps, op=NP):
    """동역학 모델로 한 제어 주기 (RK4 를 substeps 번, 입력·곡률은 고정)."""
    h = dt / substeps
    for _ in range(int(substeps)):
        x = _rk4(lambda z: frenet_deriv(z, u, kappa, p, soil, op), x, h)
    return x


def frenet_step_kin(x, u, kappa, B, dt, substeps, op=NP, kin_fn: Optional[Callable] = None):
    """기구학 모델로 한 제어 주기. 위치는 RK4 로 적분하고, (vx, vy, r) 는 기구학 값으로 바로 둔다.

    kin_fn(uL, uR, B) -> (v, r) 를 주면 그것을 쓴다.
    """
    kf = kin_fn if kin_fn is not None else skid_steer_kinematics
    v, r = kf(u[0], u[1], B)
    if op is NP:
        x = np.asarray(x, float)

    def f(z):
        zz = op.stack([z[0], z[1], z[2], v, 0.0 * v, r])
        sd, eyd, ed = frenet_kinematics(zz, kappa, op)
        return op.stack([sd, eyd, ed])

    pos = op.stack([x[0], x[1], x[2]])
    h = dt / substeps
    for _ in range(int(substeps)):
        pos = _rk4(f, pos, h)
    return op.stack([pos[0], pos[1], pos[2], v, 0.0 * v, r])


def step_function(kind: str, p: TrackedParams, soil: Optional[SoilParams], dt: float, substeps: int,
                  kin_fn: Optional[Callable] = None, name: str = "tracked_step") -> ca.Function:
    """casadi.Function (x 6, u 2, kappa) -> x_next. kind: 'kin' | 'dyn'."""
    x = ca.SX.sym("x", 6)
    u = ca.SX.sym("u", 2)
    k = ca.SX.sym("kappa")
    if kind == "kin":
        xn = frenet_step_kin(x, u, k, p.B, dt, substeps, CA, kin_fn)
    elif kind == "dyn":
        xn = frenet_step_dyn(x, u, k, p, soil, dt, substeps, CA)
    else:
        raise ValueError(f"kind 는 'kin' 또는 'dyn' (받은 값 {kind!r})")
    return ca.Function(name, [x, u, k], [xn], ["x", "u", "kappa"], ["x_next"])


def accel_jacobian(vx, vy, r, uL, uR, p: TrackedParams, soil: SoilParams) -> np.ndarray:
    """(vx', vy', r') 의 (vx, vy, r) 에 대한 야코비안 (3x3). 빠른 모드(고유값)를 볼 때 쓴다."""
    z = ca.SX.sym("z", 3)
    f = ca.vertcat(*body_accel(z[0], z[1], z[2], uL, uR, p, soil, CA))
    J = ca.Function("J", [z], [ca.jacobian(f, z)])
    return np.array(J([vx, vy, r]))


__all__ = ["skid_steer_kinematics", "track_speeds_for", "icr_kinematics", "slip_ratio", "thrust_shape",
           "track_thrust", "segment_positions", "lateral_forces", "body_forces", "body_accel", "global_deriv",
           "frenet_kinematics", "frenet_deriv", "frenet_step_dyn", "frenet_step_kin", "step_function",
           "accel_jacobian", "NP", "CA", "GLOBAL_STATE", "FRENET_STATE", "INPUTS"]
