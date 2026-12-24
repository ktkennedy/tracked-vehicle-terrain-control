"""Trivedi 외 2024 (arXiv:2411.03289, "Data-Driven Sampling Based Stochastic MPC for Skid-Steer Mobile Robot Navigation") 의
방법을 이 저장소의 궤도 차량으로 옮긴 실험.

    python -m vsim.experiments.papers.trivedi          약 40분 (4코어)

논문이 한 일      상태 [X, Y, theta, v, omega], 입력 [v_ref, omega_ref]. 속도 두 개의 한 주기 예측에 GP 잔차를 더한다 (식 1, 2).
                  지형마다 GP 를 두고 가중합한다 (식 3, 4). 평균과 공분산을 1차 전개로 전파하고 (식 10), MPPI 의 비용에 GP 분산을
                  넣고 (식 11, 12), 전파한 위치 공분산만큼 도로 반폭과 장애물 거리를 줄인다 (식 14, 16).
                  유니사이클(UNI), 5계수 운동학(EDD5)과 원 트랙, 사각 트랙, 장애물 회피에서 비교한다.
여기서 한 일      같은 식을 numpy 로 구현하고, 가정값 궤도 차량 플랜트(15 t, 숨은 효과 포함)에서 같은 세 과제를 돌린다.
방법 넷          uni       v = v_ref, omega = omega_ref
                  edd5      궤도 ICR 운동학에 좌우 배율을 더한 5계수 모델을 지형마다 최소제곱으로 맞춤 (그 지형의 값을 쓴다)
                  gp_mean   동적 유니사이클 + GP 평균만 (분산 비용과 여유 줄이기 없음). 논문에 없는 비교로 여기서 더했다
                  gp        논문의 방법: GP 평균 + 분산 비용 + 여유 줄이기
                  gp_tight  분산 비용 없이 여유 줄이기만,  gp_low  분산 비용을 gp 의 1/10 로. 분산 비용의 가중치는 논문에 값이
                            없고 결과를 크게 바꿔서 세 가지로 돌렸다 (분산은 학습 자료에서의 중앙값으로 나눠 넣는다)
논문과 다른 점    - 차: 논문은 17 kg 급 4륜 스키드 스티어(최고 2 m/s), 여기는 15 t 궤도 차량(시험 속도 4 m/s). 명령 (v_ref, omega_ref)
                    는 미끄럼 없는 운동학으로 좌우 궤도 속도로 바꾸고 구동계 변화율 한계를 건다.
                  - 논문은 GPU 에서 20 Hz 로 돈다. 여기는 CPU numpy 이고 실시간이 아니다. 표본 수와 학습 점 수를 줄였다
                    (표본 400, 구간 15, 지형마다 학습 점 200; 논문은 학습 점 300, 표본 수는 본문에 없음).
                  - MPPI 의 입력 잡음을 5 주기씩 묶었다. 차의 응답이 느려서(시정수 약 1 초) 주기마다 독립인 잡음으로는 구간 뒤쪽
                    입력이 비용에 거의 영향을 주지 못해 최적화되지 않았다. 논문에는 없는 처리다.
                  - 비용의 가중치 alpha, beta 와 잡음, 온도는 논문에 값이 없어 여기서 정했다. 미끄럼 항(alpha_2)은 모델에 옆 속도가
                    없어 넣지 않았다.
                  - 지형 가중치(식 4)의 L1 항 대신 지수 평활을 썼다.
                  - 지형: 논문은 잔디, 아스팔트, 타일. 여기는 이 저장소의 흙 셋 (real, sand, theory).
                  - EDD5 의 식은 Mandow 외 2007 의 ICR 운동학 꼴로 구성했다. 논문이 쓴 식과 대조하지 못했다.
모든 값은 가정값이다.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vsim.tracked import model as M
from vsim.tracked.offroad import ROOT, GradeProfile, Hidden, OffroadPlant
from vsim.tracked.params import SOILS, tracked_medium

OUT = Path(ROOT) / "results" / "papers" / "trivedi.json"
TERRAINS = ("real", "sand", "theory")
METHODS = ("uni", "edd5", "gp_mean", "gp_tight", "gp_low", "gp")
VAR_WEIGHT = dict(gp_tight=0.0, gp_low=0.1, gp=1.0)     # 분산 비용 가중치의 배율 (alpha_0, beta_0 에 곱한다)
DT = 0.1
N_H, N_S = 15, 400                      # 예측 구간, 표본 수
V_MAX, W_MAX = 5.0, 1.2                 # 명령 한계
SIG_U = np.array([0.5, 0.25])           # MPPI 입력 잡음 표준편차 (v_ref, omega_ref)
HOLD = 5                                # MPPI 잡음을 묶는 주기 수 (응답이 느린 차라 먼 입력도 함께 움직이게)
LAMBDA = 0.4                            # MPPI 온도
P_X = 0.95                              # 기회 제약 확률
CHI2 = 5.991                            # 자유도 2 카이제곱의 0.95 분위수
Z_P = 1.645                             # 표준 정규의 0.95 분위수
NOISE = np.array([0.02, 0.01])          # (v, omega) 측정 잡음
N_TRAIN = 200
SEEDS = (0, 1, 2)                       # 추종 과제의 반복 (MPPI 표본과 측정 잡음의 난수)
LANE_R = 2.0                            # 추종 과제의 도로 반폭 r [m]
V_DES = 4.0
BODY_R = 1.8                            # 장애물 과제에서 차를 원으로 볼 때의 반지름 [m]
ALPHA = dict(var=0.3, dev=2.0, safe=10.0, speed=1.0)
BETA = dict(var=0.3, obs=100.0, stage=1.0, term=10.0)
GOAL_SCALE = 5.0                        # 목표까지 거리 비용의 척도 [m]
OBS_MARGIN = 0.3                        # 모든 방법이 장애물에서 남기는 거리 [m]
GOAL_TOL, T_AVOID = 3.0, 30.0           # 도착으로 치는 거리 [m], 제한 시간 [s]


# ---------------------------------------------------------------------------- 플랜트와 자료
def make_plant(terrain: str) -> OffroadPlant:
    return OffroadPlant(tracked_medium(), SOILS[terrain], GradeProfile((), 1.0), Hidden())


def apply(plant, x, u_prev, cmd):
    """명령 (v_ref, omega_ref) 를 한 주기 건다. 반환 (다음 상태, 실제로 건 궤도 속도)."""
    p = plant.params
    tgt = np.array(M.track_speeds_for(cmd[0], cmd[1], p.B))
    u = np.clip(u_prev + np.clip(tgt - u_prev, -p.du_max * DT, p.du_max * DT), -p.u_max, p.u_max)
    return plant.step(x, u, DT, 0.0, 0.0), u


def collect(terrain: str, v_hi: float = V_MAX, T: float = 150.0, seed: int = 0):
    """무작위 계단 명령으로 달린 기록. 열: v, omega, v_ref, omega_ref, v_next, omega_next, vy, uL, uR (속도에 측정 잡음)."""
    rng = np.random.default_rng(seed)
    plant = make_plant(terrain)
    x, u = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), np.array([1.0, 1.0])
    rows, cmd, hold = [], np.array([1.0, 0.0]), 0
    for _ in range(int(T / DT)):
        if hold <= 0:
            cmd = np.array([rng.uniform(0.5, v_hi), rng.uniform(-W_MAX, W_MAX) * rng.choice([0.3, 1.0])])
            hold = rng.integers(8, 25)
        hold -= 1
        xn, u = apply(plant, x, u, cmd)
        rows.append([x[3], x[5], cmd[0], cmd[1], xn[3], xn[5], xn[4], u[0], u[1]])
        x = xn
    D = np.array(rows)
    D[:, [0, 4]] += rng.normal(size=(len(D), 2)) * NOISE[0]
    D[:, [1, 5]] += rng.normal(size=(len(D), 2)) * NOISE[1]
    return D


# ---------------------------------------------------------------------------- 모델
def fit_nominal(D):
    """동적 유니사이클 (De La Cruz 와 Carelli 2006 의 꼴): v' = a1 w^2 + a2 v + a3 v_ref,  w' = b1 v w + b2 w + b3 w_ref."""
    v, w, vr, wr = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    a = np.linalg.lstsq(np.column_stack([w * w, v, vr]), (D[:, 4] - v) / DT, rcond=None)[0]
    b = np.linalg.lstsq(np.column_stack([v * w, w, wr]), (D[:, 5] - w) / DT, rcond=None)[0]
    return a, b


def nominal_step(v, w, vr, wr, nom):
    a, b = nom
    return v + DT * (a[0] * w * w + a[1] * v + a[2] * vr), w + DT * (b[0] * v * w + b[1] * w + b[2] * wr)


def fit_edd5(D, B):
    """(yL, yR, xc, aL, aR): r = (aR uR - aL uL)/(yL - yR), vx = (aR uR yL - aL uL yR)/(yL - yR), vy = -xc r."""
    from scipy.optimize import least_squares
    uL, uR = M.track_speeds_for(D[:, 2], D[:, 3], B)

    def model(z):
        return M.icr_kinematics(z[3] * uL, z[4] * uR, z[0], z[1], z[2])

    def res(z):
        vx, vy, r = model(z)
        return np.concatenate([vx - D[:, 4], vy - D[:, 6], 2.0 * (r - D[:, 5])])

    return least_squares(res, [0.5 * B, -0.5 * B, 0.0, 1.0, 1.0]).x


class TerrainGP:
    """지형 하나의 GP 둘 (delta_v, delta_omega). 입력 (v, omega, v_ref, omega_ref). 예측은 표본 묶음에 대해 한 번에."""

    def __init__(self, D, nom, seed: int = 0):
        from threadpoolctl import threadpool_limits
        from vsim.learn.gp import GPResidual
        rng = np.random.default_rng(seed)
        S = D[rng.choice(len(D), size=min(N_TRAIN, len(D)), replace=False)]
        pv, pw = nominal_step(S[:, 0], S[:, 1], S[:, 2], S[:, 3], nom)
        g = GPResidual(("v", "w", "vr", "wr"), ("dv", "dw"), DT, n_restarts=1, seed=seed)
        with threadpool_limits(1):
            g.fit(S[:, :4], np.column_stack([S[:, 4] - pv, S[:, 5] - pw]))
        self.g = g
        self.parts = [dict(p, Linv=np.linalg.inv(p["L"])) for p in g.parts]
        self.Z = S[:, :4]

    def predict(self, Z):
        """Z (n, 4) -> (평균 (n, 2), 분산 (n, 2))."""
        from vsim.learn.gp import rbf_np
        Zs = self.g.scaler.np(Z)
        mu, var = [], []
        for p in self.parts:
            Ks = rbf_np(Zs, p["X"], p["const"], p["ls"])
            mu.append(Ks @ p["alpha"] * p["y_std"] + p["y_mean"])
            v = Ks @ p["Linv"].T
            var.append(np.maximum(p["const"] + p["noise"] - np.einsum("ij,ij->i", v, v), 0.0) * p["y_std"] ** 2)
        return np.stack(mu, 1), np.stack(var, 1)


class Models:
    """네 방법의 예측. step(mu (S, 5), U (S, 2)) -> (다음 mu, 분산 (S, 2) 또는 None)."""

    def __init__(self, method: str, terrain: str, bank: dict):
        self.method, self.nom = method, bank["nom"]
        self.edd = bank["edd"][terrain]
        self.gps = [bank["gp"][t] for t in TERRAINS] if method.startswith("gp") else []
        self.w = np.full(len(TERRAINS), 1.0 / len(TERRAINS))
        self.B = tracked_medium().B
        self.hist = []

    def residual(self, Z):
        mu, var = 0.0, 0.0
        for wi, g in zip(self.w, self.gps):
            if wi < 0.02:                                 # 가중치가 거의 0 인 지형은 건너뛴다 (계산 시간)
                continue
            m, c = g.predict(Z)
            mu, var = mu + wi * m, var + wi * wi * c
        return mu, var

    def step(self, mu, U):
        X, Y, th, v, w = mu.T
        vy, var = 0.0, None
        if self.method == "uni":
            vn, wn = U[:, 0], U[:, 1]
        elif self.method == "edd5":
            z = self.edd
            uL, uR = M.track_speeds_for(U[:, 0], U[:, 1], self.B)
            vn, vy, wn = M.icr_kinematics(z[3] * uL, z[4] * uR, z[0], z[1], z[2])
        else:
            vn, wn = nominal_step(v, w, U[:, 0], U[:, 1], self.nom)
            m, var = self.residual(np.column_stack([v, w, U]))
            vn, wn = vn + m[:, 0], wn + m[:, 1]
        c, s = np.cos(th), np.sin(th)
        out = np.column_stack([X + DT * (v * c - vy * s), Y + DT * (v * s + vy * c), th + DT * w, vn, wn])
        return out, var

    def jac(self, mu):
        """명목 모델의 상태 야코비안 (5 x 5), 식 10 의 grad f."""
        X, Y, th, v, w = mu
        a, b = self.nom
        J = np.eye(5)
        J[0, 2], J[0, 3] = -DT * v * np.sin(th), DT * np.cos(th)
        J[1, 2], J[1, 3] = DT * v * np.cos(th), DT * np.sin(th)
        J[2, 4] = DT
        J[3, 3], J[3, 4] = 1.0 + DT * a[1], DT * 2.0 * a[0] * w
        J[4, 3], J[4, 4] = DT * b[0] * w, 1.0 + DT * (b[0] * v + b[1])
        return J

    def update_weights(self, z_prev, y, H: int = 10, smooth: float = 0.5) -> None:
        """식 4 의 지형 가중치: 지난 H 주기에서 지형별 GP 예측이 실제 속도와 얼마나 맞았는지로 (합 1, 0 이상)."""
        if not self.gps:
            return
        from scipy.optimize import nnls
        pv, pw = nominal_step(z_prev[0], z_prev[1], z_prev[2], z_prev[3], self.nom)
        F = np.array([g.predict(z_prev[None])[0][0] + np.array([pv, pw]) for g in self.gps])     # (M, 2)
        self.hist = (self.hist + [(F, np.asarray(y, float))])[-H:]
        A = np.vstack([np.vstack([f[:, 0] / NOISE[0], f[:, 1] / NOISE[1]]) for f, _ in self.hist])
        bvec = np.concatenate([[yy[0] / NOISE[0], yy[1] / NOISE[1]] for _, yy in self.hist])
        big = 1e3
        w = nnls(np.vstack([A, big * np.ones(len(self.gps))]), np.append(bvec, big))[0]
        w = w / max(w.sum(), 1e-9)
        self.w = smooth * self.w + (1.0 - smooth) * w


# ---------------------------------------------------------------------------- 과제
def dist_circle(P, R):
    return np.abs(np.hypot(P[..., 0], P[..., 1] - R) - R)


def square_corners(side):
    return np.array([[0.0, 0.0], [side, 0.0], [side, side], [0.0, side], [0.0, 0.0]])


def dist_polyline(P, C):
    d = np.full(P.shape[:-1], np.inf)
    for a, b in zip(C[:-1], C[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
        d = np.minimum(d, np.linalg.norm(P - (a + t[..., None] * ab), axis=-1))
    return d


class Tracking:
    """식 11: alpha0 trace(C) + alpha1 d + alpha3 0.9^k [도로 밖] + alpha4 |v_des - v|. 도로 반폭은 식 14 로 줄인다."""

    def __init__(self, kind: str, v_des: float = V_DES):
        self.kind, self.v_des = kind, v_des
        self.R, self.C = 15.0, square_corners(30.0)

    def dist(self, P):
        return dist_circle(P, self.R) if self.kind == "circle" else dist_polyline(P, self.C)

    def stage(self, mu, k, var, tight, var0):
        r_bar = max(LANE_R - tight["r"][k], 0.2) if tight is not None else LANE_R
        d = self.dist(mu[:, :2])
        c = ALPHA["dev"] * d / LANE_R + ALPHA["safe"] * 0.9 ** k * (d > r_bar) + ALPHA["speed"] * np.abs(self.v_des - mu[:, 3]) / self.v_des
        if var is not None and tight is not None:
            c = c + ALPHA["var"] * var.sum(1) / var0
        return c

    def terminal(self, mu):
        return 0.0


class Avoid:
    """식 12: beta0 trace(C) + beta1 [충돌] + beta2 (목표까지 거리) + beta3 (끝 상태의 목표까지 거리). 장애물 거리는 식 16 으로 줄인다."""

    def __init__(self, obstacles, goal=(50.0, 0.0)):
        self.obs, self.goal = np.asarray(obstacles, float).reshape(-1, 3), np.asarray(goal, float)

    def signed(self, P):
        """(가장 가까운 장애물까지의 부호 거리 (n,), 그 장애물에서 차를 향한 단위 벡터 (n, 2))."""
        if not len(self.obs):
            return np.full(len(P), 1e3), np.zeros((len(P), 2))
        dv = P[:, None, :] - self.obs[None, :, :2]
        dn = np.linalg.norm(dv, axis=-1)
        d = dn - self.obs[None, :, 2] - BODY_R
        j = np.argmin(d, axis=1)
        i = np.arange(len(P))
        return d[i, j], dv[i, j] / np.maximum(dn[i, j], 1e-9)[:, None]

    def stage(self, mu, k, var, tight, var0):
        d, n = self.signed(mu[:, :2])
        if tight is not None:
            S = tight["Sxy"][k]
            d = d - Z_P * np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", n, S, n), 0.0))
        c = BETA["obs"] * (d < OBS_MARGIN) + BETA["stage"] * np.linalg.norm(mu[:, :2] - self.goal, axis=1) / GOAL_SCALE
        if var is not None and tight is not None:
            c = c + BETA["var"] * var.sum(1) / var0
        return c

    def terminal(self, mu):
        return BETA["term"] * np.linalg.norm(mu[:, :2] - self.goal, axis=1) / GOAL_SCALE


# ---------------------------------------------------------------------------- MPPI
class MPPI:
    def __init__(self, models: Models, task, seed: int = 0, v0: float = 1.0, var0: float = 1.0):
        self.m, self.task, self.rng, self.var0 = models, task, np.random.default_rng(seed), var0
        self.U = np.tile([v0, 0.0], (N_H, 1))
        self.tight = None
        self.chance = models.method in VAR_WEIGHT
        self.var_w = VAR_WEIGHT.get(models.method, 0.0)
        self.last = {}

    def control(self, state):
        m = self.m
        nb = -(-N_H // HOLD)                               # 잡음은 HOLD 주기 동안 같은 값 + 작은 흰 잡음
        eps = np.repeat(self.rng.normal(size=(N_S, nb, 2)), HOLD, axis=1)[:, :N_H]
        eps = (eps + 0.3 * self.rng.normal(size=(N_S, N_H, 2))) * SIG_U
        eps[0] = 0.0
        Us = self.U[None] + eps
        Us[..., 0] = np.clip(Us[..., 0], 0.0, V_MAX)
        Us[..., 1] = np.clip(Us[..., 1], -W_MAX, W_MAX)
        mu = np.tile(state, (N_S, 1))
        J = np.zeros(N_S)
        for k in range(N_H):
            mu, var = m.step(mu, Us[:, k])
            J += self.task.stage(mu, k, var, self.tight if self.chance else None, self.var0 / max(self.var_w, 1e-12))
        J += self.task.terminal(mu)
        w = np.exp(-(J - J.min()) / LAMBDA)
        w /= w.sum()
        self.U = np.einsum("s,skj->kj", w, Us)
        u0 = self.U[0].copy()
        if self.chance:                                    # 여유 줄이기: 고른 입력열로 공분산을 전파 (다음 주기에 쓴다)
            x, S = np.asarray(state, float).copy(), np.zeros((5, 5))
            r, Sxy = np.zeros(N_H), np.zeros((N_H, 2, 2))
            for k in range(N_H):
                Jf = m.jac(x)
                xn, var = m.step(x[None], self.U[k][None])
                S = Jf @ S @ Jf.T + np.diag([0.0, 0.0, 0.0, var[0, 0], var[0, 1]])
                x = xn[0]
                Sxy[k] = S[:2, :2]
                r[k] = np.sqrt(CHI2 * np.linalg.eigvalsh(S[:2, :2])[-1])
            self.tight = dict(r=r, Sxy=Sxy)
            self.last = dict(tight_end=float(r[-1]))
        self.U = np.vstack([self.U[1:], self.U[-1:]])
        return u0


# ---------------------------------------------------------------------------- 실행
def build_bank(v_hi: float = V_MAX, seed: int = 0) -> dict:
    p = tracked_medium()
    data = {t: collect(t, v_hi, seed=seed + i) for i, t in enumerate(TERRAINS)}
    nom = fit_nominal(np.vstack(list(data.values())))
    gp = {t: TerrainGP(data[t], nom, seed) for t in TERRAINS}
    var0 = float(np.median(np.concatenate([g.predict(g.Z)[1].sum(1) for g in gp.values()])))
    test = {t: collect(t, v_hi, T=40.0, seed=100 + i) for i, t in enumerate(TERRAINS)}
    rm = {}
    for t in TERRAINS:                                     # 한 주기 예측 오차 (학습에 안 쓴 자료)
        T_ = test[t]
        pv, pw = nominal_step(T_[:, 0], T_[:, 1], T_[:, 2], T_[:, 3], nom)
        m, _ = gp[t].predict(T_[:, :4])
        rm[t] = dict(nominal=[float(np.sqrt(np.mean((pv - T_[:, 4]) ** 2))), float(np.sqrt(np.mean((pw - T_[:, 5]) ** 2)))],
                     gp=[float(np.sqrt(np.mean((pv + m[:, 0] - T_[:, 4]) ** 2))), float(np.sqrt(np.mean((pw + m[:, 1] - T_[:, 5]) ** 2)))],
                     uni=[float(np.sqrt(np.mean((T_[:, 2] - T_[:, 4]) ** 2))), float(np.sqrt(np.mean((T_[:, 3] - T_[:, 5]) ** 2)))])
    return dict(nom=nom, gp=gp, edd={t: fit_edd5(data[t][:300], p.B) for t in TERRAINS}, var0=var0, rmse=rm, v_hi=v_hi)


_BANKS = {}


def bank_for(v_hi):
    if v_hi not in _BANKS:
        _BANKS[v_hi] = build_bank(v_hi)
    return _BANKS[v_hi]


def _one_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)                                   # 작은 행렬이라 BLAS 스레드를 하나로 (프로세스를 여럿 띄운다)


def run_tracking(args):
    kind, terrain, method, v_hi, v_des, length, seed = args
    _one_thread()
    bank = bank_for(v_hi)
    task = Tracking(kind, v_des)
    models = Models(method, terrain, bank)
    ctl = MPPI(models, task, seed=1 + seed, v0=2.0, var0=bank["var0"])
    plant = make_plant(terrain)
    x, u = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0]), np.array([2.0, 2.0])
    rng = np.random.default_rng(5 + seed)
    path, dist, tights, ws = [], 0.0, [], []
    t0 = time.perf_counter()
    for k in range(int(4.0 * length / v_des / DT)):
        y = np.array([x[3], x[5]]) + rng.normal(size=2) * NOISE
        cmd = ctl.control(np.array([x[0], x[1], x[2], y[0], y[1]]))
        xn, u = apply(plant, x, u, cmd)
        models.update_weights(np.array([y[0], y[1], cmd[0], cmd[1]]), np.array([xn[3], xn[5]]) + rng.normal(size=2) * NOISE)
        dist += float(np.hypot(xn[0] - x[0], xn[1] - x[1]))
        x = xn
        path.append([x[0], x[1], x[3]])
        tights.append(ctl.last.get("tight_end", 0.0))
        ws.append(models.w.copy())
        if dist >= length:
            break
    P = np.array(path)
    d = task.dist(P[:, :2])
    out = dict(task=kind, terrain=terrain, method=method, v_hi=v_hi, v_des=v_des, seed=seed, rmse=float(np.sqrt(np.mean(d ** 2))),
               d_max=float(d.max()), out_frac=float(np.mean(d > LANE_R)), v_mean=float(P[:, 2].mean()), time=len(P) * DT,
               reached=bool(dist >= length), tight_mean=float(np.mean(tights)), w_final=np.round(ws[-1], 3).tolist(),
               ms_per_step=1e3 * (time.perf_counter() - t0) / len(P), path=np.round(P[::2], 2).tolist())
    print(f"{kind:7s} {terrain:6s} {method:8s} v_hi={v_hi} v_des={v_des}: RMSE {out['rmse']:.3f} m, 최대 {out['d_max']:.2f} m, "
          f"도로 밖 {100 * out['out_frac']:.0f} %, 평균 속도 {out['v_mean']:.2f} m/s, 여유 줄임 {out['tight_mean']:.2f} m, "
          f"{out['ms_per_step']:.0f} ms/주기", flush=True)
    return out


def random_obstacles(seed: int):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6))
    return np.column_stack([rng.uniform(12.0, 40.0, n), rng.uniform(-6.0, 6.0, n), rng.uniform(1.0, 2.5, n)])


def run_avoid(args):
    terrain, method, trial = args
    _one_thread()
    bank = bank_for(V_MAX)
    task = Avoid(random_obstacles(trial))
    models = Models(method, terrain, bank)
    ctl = MPPI(models, task, seed=trial, v0=2.0, var0=bank["var0"])
    plant = make_plant(terrain)
    x, u = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0]), np.array([2.0, 2.0])
    rng = np.random.default_rng(100 + trial)
    hit, t_goal, d_min, path = False, None, np.inf, []
    for k in range(int(T_AVOID / DT)):
        y = np.array([x[3], x[5]]) + rng.normal(size=2) * NOISE
        cmd = ctl.control(np.array([x[0], x[1], x[2], y[0], y[1]]))
        xn, u = apply(plant, x, u, cmd)
        models.update_weights(np.array([y[0], y[1], cmd[0], cmd[1]]), np.array([xn[3], xn[5]]) + rng.normal(size=2) * NOISE)
        x = xn
        path.append([x[0], x[1]])
        d = float(task.signed(x[None, :2])[0][0])
        d_min = min(d_min, d)
        if d < 0.0:
            hit = True
            break
        if np.hypot(x[0] - task.goal[0], x[1] - task.goal[1]) < GOAL_TOL:
            t_goal = (k + 1) * DT
            break
    return dict(terrain=terrain, method=method, trial=trial, success=bool(t_goal is not None and not hit), hit=hit,
                t_goal=t_goal, d_min=float(d_min), n_obs=int(len(task.obs)), path=np.round(np.array(path)[::3], 2).tolist(),
                obs=np.round(task.obs, 2).tolist())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--trials", type=int, default=33)
    ap.add_argument("--keep", action="store_true", help="저장된 추종 결과가 있는 조건은 다시 돌리지 않는다 (장애물 과제는 항상 다시)")
    a = ap.parse_args(argv)
    bank = bank_for(V_MAX)
    print("한 주기 예측 RMSE (v [m/s], omega [rad/s]):", json.dumps(bank["rmse"]), flush=True)
    track = [(k, t, m, V_MAX, V_DES, 100.0, s) for k in ("circle", "square") for t in TERRAINS for m in METHODS for s in SEEDS]
    ood = [(k, t, m, 3.0, 4.5, 100.0, s) for k in ("circle",) for t in TERRAINS for m in METHODS[2:] for s in SEEDS]
    avoid = [(t, m, i) for t in TERRAINS for m in METHODS for i in range(a.trials)]
    bank3 = bank_for(3.0)                                   # 갈래를 나누기 전에 만들어 둔다
    old = json.loads(OUT.read_text()) if a.keep and OUT.exists() else dict(tracking=[], ood=[])
    key = lambda r: (r["task"], r["terrain"], r["method"], r["v_hi"], r["v_des"], r["seed"])  # noqa: E731
    have = {key(r): r for r in old["tracking"] + old["ood"]}
    todo = [c for c in track + ood if (c[0], c[1], c[2], c[3], c[4], c[6]) not in have]
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(run_tracking, todo):
            have[key(r)] = r
        r_track = [have[(c[0], c[1], c[2], c[3], c[4], c[6])] for c in track]
        r_ood = [have[(c[0], c[1], c[2], c[3], c[4], c[6])] for c in ood]
        r_avoid = list(ex.map(run_avoid, avoid, chunksize=4))
    table = {}
    for t in TERRAINS:
        for m in METHODS:
            A = [r for r in r_avoid if r["terrain"] == t and r["method"] == m]
            tg = [r["t_goal"] for r in A if r["success"]]
            table[f"{t}:{m}"] = dict(success=sum(r["success"] for r in A), n=len(A), hits=sum(r["hit"] for r in A),
                                     t_goal_mean=float(np.mean(tg)) if tg else None, t_goal_std=float(np.std(tg)) if tg else None)
            print(f"장애물 {t:6s} {m:8s}: 성공 {table[f'{t}:{m}']['success']}/{len(A)}, 충돌 {table[f'{t}:{m}']['hits']}, "
                  f"도착 {table[f'{t}:{m}']['t_goal_mean']}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(
        note="가정값 시뮬레이션. 플랜트는 vsim.tracked.offroad.OffroadPlant (숨은 효과 포함), 평지.",
        settings=dict(N=N_H, S=N_S, dt=DT, sig_u=SIG_U.tolist(), lam=LAMBDA, p_x=P_X, n_train=N_TRAIN, lane_r=LANE_R,
                      v_des=V_DES, alpha=ALPHA, beta=BETA, body_r=BODY_R, goal_scale=GOAL_SCALE,
                      obs_margin=OBS_MARGIN, goal_tol=GOAL_TOL, t_avoid=T_AVOID, hold=HOLD, w_max=W_MAX, v_max=V_MAX),
        nominal=dict(a=bank["nom"][0].tolist(), b=bank["nom"][1].tolist()), edd5={t: bank["edd"][t].tolist() for t in TERRAINS},
        one_step_rmse=bank["rmse"], one_step_rmse_train3=bank3["rmse"], tracking=r_track, ood=r_ood, avoid_table=table,
        avoid=r_avoid), ensure_ascii=False))
    print("저장:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
