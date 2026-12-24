"""종 미끄럼과 횡 미끄럼을 한 전단 응력으로 묶은 궤도-지면 모델 (Zhang 외 2024, Wong 의 일반 이론의 꼴).

vsim.tracked.model 은 종 추진력(Janosi-Hanamoto)과 횡 마찰(Coulomb, 계수 mu_t)을 따로 계산한다. 여기서는 궤도 아래
한 점이 지면에 대해 미끄러지는 속도 벡터를 구하고, 전단 응력 하나가 그 반대 방향으로 작용한다고 본다.

  궤도 j (y_j = +B/2 왼쪽, -B/2 오른쪽) 의 조각 k (x_k, 앞이 +) 에서
    종 미끄럼 속도   s_x = u_j - (vx - r y_j)          (궤도가 뒤로 미끄러지면 +, 추진)
    횡 미끄럼 속도   s_y = -(vy + r x_k)
    합               sigma = sqrt(s_x^2 + s_y^2)
    전단 변위        j = sigma (L/2 - x_k) / |u_j|      (조각이 땅에 닿은 뒤 지난 시간 x 미끄럼 속도)
    전단력           dF = (A c + W_j tan(phi)) / n (1 - exp(-j / K)) (s_x, s_y) / sigma
  차체의 힘   Fx = sum dF_x - 주행 저항,  Fy = sum dF_y,  Mz = sum (x_k dF_y - y_j dF_x)

couple=False 이면 횡 힘을 구할 때 종 미끄럼을 0 으로 둔다 (Zhang 외가 '미끄럼을 무시한 경우'로 비교한 것).
횡 저항 계수 mu_t 는 쓰지 않는다. 횡 저항은 c, phi, K 에서 나온다. 접지압은 균일하다고 본다. 모든 값은 가정값이다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from vsim.tracked import model as M
from vsim.tracked.params import SoilParams, TrackedParams

_EPS = 1e-3          # sigma 의 0 근처를 매끄럽게 [m/s]


def coupled_forces(vx, vy, r, uL, uR, p: TrackedParams, soil: SoilParams, op=M.NP, couple: bool = True,
                   WL=None, WR=None, tan_phi=None):
    """차체 좌표의 (Fx, Fy, Mz, M_r). M_r 은 횡 전단력이 만드는 선회 저항 모멘트 (부호 포함)."""
    hb = 0.5 * p.B
    xs = M.segment_positions(p)
    n = len(xs)
    tp = np.tan(soil.phi) if tan_phi is None else tan_phi
    WL = p.W_track if WL is None else WL
    WR = p.W_track if WR is None else WR
    Fx = Fy = Mz = Mr = 0.0
    for u, y, W in ((uL, hb, WL), (uR, -hb, WR)):
        v = vx - r * y
        sx = u - v
        au = op.sqrt(u * u + p.v_eps * p.v_eps)
        fmax = (p.A * soil.c + W * tp) / n
        for xk in xs:
            xk = float(xk)
            sy = -(vy + r * xk)
            t = (0.5 * p.L - xk) / au
            if couple:
                sig = op.sqrt(sx * sx + sy * sy + _EPS * _EPS)
                mag = fmax * (-op.expm1(-sig * t / soil.K)) / sig
                fx, fy = mag * sx, mag * sy
            else:
                sgx = op.sqrt(sx * sx + _EPS * _EPS)
                sgy = op.sqrt(sy * sy + _EPS * _EPS)
                fx = fmax * (-op.expm1(-sgx * t / soil.K)) * sx / sgx
                fy = fmax * (-op.expm1(-sgy * t / soil.K)) * sy / sgy
            Fx, Fy = Fx + fx, Fy + fy
            Mz, Mr = Mz + xk * fy - y * fx, Mr + xk * fy
        R = soil.f_r * W * op.tanh(v / p.v_lat)
        Fx, Mz = Fx - R, Mz + y * R
    return Fx, Fy, Mz, Mr


def coupled_accel(vx, vy, r, uL, uR, p, soil, op=M.NP, couple: bool = True, tan_phi=None):
    """(vx', vy', r')."""
    Fx, Fy, Mz, _ = coupled_forces(vx, vy, r, uL, uR, p, soil, op, couple, tan_phi=tan_phi)
    return Fx / p.m + vy * r, Fy / p.m - vx * r, Mz / p.Iz


def coupled_deriv(x, u, kappa, p, soil, op=M.NP, couple: bool = True, tan_phi=None):
    """Frenet 상태 [s, ey, epsi, vx, vy, r] 의 미분 (평지)."""
    if op is M.NP:
        x, u = np.moveaxis(np.asarray(x, float), -1, 0), np.moveaxis(np.asarray(u, float), -1, 0)
    sd, eyd, ed = M.frenet_kinematics(x, kappa, op)
    ax, ay, rd = coupled_accel(x[3], x[4], x[5], u[0], u[1], p, soil, op, couple, tan_phi)
    return op.stack([sd, eyd, ed, ax, ay, rd])


def coupled_step(x, u, kappa, p, soil, dt, substeps, op=M.NP, couple: bool = True, tan_phi=None):
    h = dt / substeps
    for _ in range(int(substeps)):
        x = M._rk4(lambda z: coupled_deriv(z, u, kappa, p, soil, op, couple, tan_phi), x, h)
    return x


@dataclass
class CoupledPlant:
    """전역 좌표 [X, Y, psi, vx, vy, r] 의 평지 플랜트 (vsim.tracked.offroad.OffroadPlant 와 같은 step 꼴).

    h_cg > 0 이면 원심력에 의한 좌우 하중 이동, wear_R 은 오른쪽 궤도의 전달 속도 손실, c_v2 는 속도 제곱 저항.
    이 셋은 플랜트에만 있고 제어기 모델에는 없다."""
    params: TrackedParams
    soil: SoilParams
    h_cg: float = 1.1
    wear_R: float = 0.03
    c_v2: float = 0.004
    dt: float = 0.005
    hidden: Optional[object] = None

    def accel(self, vx, vy, r, uL, uR):
        p = self.params
        uR = uR * (1.0 - self.wear_R)
        lim = 0.45 * p.W
        dW = np.clip(self.h_cg * p.m * vx * r / p.B, -lim, lim)
        Fx, Fy, Mz, _ = coupled_forces(vx, vy, r, uL, uR, p, self.soil, WL=p.W_track - dW, WR=p.W_track + dW)
        Fx = Fx - self.c_v2 * p.m * vx * np.abs(vx)
        return Fx / p.m + vy * r, Fy / p.m - vx * r, Mz / p.Iz

    def step(self, x, u, T: float, s: float = 0.0, psi_road: float = 0.0) -> np.ndarray:
        n = max(1, int(round(T / self.dt)))

        def f(z):
            a = self.accel(z[3], z[4], z[5], u[0], u[1])
            c, sn = np.cos(z[2]), np.sin(z[2])
            return np.array([z[3] * c - z[4] * sn, z[3] * sn + z[4] * c, z[5], *a])

        x = np.asarray(x, float).copy()
        for _ in range(n):
            x = M._rk4(f, x, T / n)
        return x


__all__ = ["coupled_forces", "coupled_accel", "coupled_deriv", "coupled_step", "CoupledPlant"]
