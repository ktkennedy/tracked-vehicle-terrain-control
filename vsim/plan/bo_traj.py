"""궤적을 웨이블릿 저주파 계수 몇 개로 표현하고 베이지안 최적화로 고르는 도구.

방법은 Nam, Kim, Kang, Kwon, "Track-centric Iterative Learning for Global Trajectory Optimization in Autonomous Racing" 을 따르고,
코드는 새로 썼다 (닫힌 도로라 웨이블릿은 주기 경계, 대리 모델은 scikit-learn).

1. 궤적 표현 (TrajBasis): 기준 계획의 횡위치 n(s) 와 속도 v(s) 를 db4 웨이블릿으로 나누고 가장 거친 근사 계수만 움직인다.
       n(s) = n_base(s) + sum_k dn_k phi_k(s),   v(s) = v_base(s) + sum_k dv_k phi_k(s)      (모두 2 n_coef 개, 기본 10개)
   phi_k 는 도로를 n_coef 개로 나눠 덮는 매끄러운 언덕이고 합이 1 이다. 그래서 dn_k 의 단위는 m, dv_k 는 m/s 로 읽으면 된다.
2. 탐색 (minimize_lcb): 점수를 GP(Matern 5/2)로 흉내 내고, 신뢰 하한 mean - sqrt(beta) std 가 가장 낮은 점을 다음에 달려 본다.
   beta 를 5 에서 0.1 로 줄여 탐색에서 활용으로 옮겨 간다. 아주 나쁜 점수는 로그로 눌러 대리 모델에 넣는다 (tau).
점수는 bo_road.py 의 choose_plan 이 정한다.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# db4 스케일링 필터 (길이 8, Daubechies 1988 의 표 값)
_DB4 = np.array([0.23037781330889650, 0.71484657055291570, 0.63088076792985890, -0.02798376941685985,
                 -0.18703481171909309, 0.03084138183556076, 0.03288301166688520, -0.01059740178506903])


def dwt_periodic(x: np.ndarray, levels: int) -> List[np.ndarray]:
    """주기 신호의 db4 분해 [cA_L, cD_L, ..., cD_1]. len(x) 는 2^levels 의 배수."""
    h, g = _DB4, _DB4[::-1] * (-1.0) ** np.arange(len(_DB4))
    a, out = np.asarray(x, float), []
    for _ in range(levels):
        n = len(a)
        if n % 2:
            raise ValueError("신호 길이가 2^levels 의 배수가 아니다")
        idx = (2 * np.arange(n // 2)[:, None] + np.arange(len(h))) % n
        out.append(a[idx] @ g)
        a = a[idx] @ h
    return [a] + out[::-1]


def idwt_periodic(coeffs: List[np.ndarray]) -> np.ndarray:
    h, g = _DB4, _DB4[::-1] * (-1.0) ** np.arange(len(_DB4))
    a = np.asarray(coeffs[0], float)
    for d in coeffs[1:]:
        n = 2 * len(a)
        x = np.zeros(n)
        idx = (2 * np.arange(len(a))[:, None] + np.arange(len(h))) % n
        np.add.at(x, idx, a[:, None] * h + np.asarray(d, float)[:, None] * g)
        a = x
    return a


class TrajBasis:
    """근사 계수 n_coef 개에 해당하는 언덕 phi (M x n_coef, 행마다 합 1). M = n_coef 2^levels."""

    def __init__(self, length: float, n_coef: int = 5, levels: int = 6):
        self.length, self.n_coef, self.levels = float(length), int(n_coef), int(levels)
        self.M = self.n_coef * 2 ** self.levels
        self.s = np.arange(self.M) * self.length / self.M
        zeros = [np.zeros(self.n_coef * 2 ** j) for j in range(self.levels)]
        self.phi = np.stack([idwt_periodic([e] + zeros) for e in np.eye(self.n_coef)], axis=1) * 2.0 ** (self.levels / 2)

    def coeffs(self, y: np.ndarray) -> np.ndarray:
        """신호의 근사 계수 (phi 와 같은 단위: 상수 신호 c 이면 모두 c)."""
        return dwt_periodic(y, self.levels)[0] / 2.0 ** (self.levels / 2)


class SplineBasis:
    """비교용 표현: 고르게 놓은 제어점 n_coef 개를 지나는 주기 3차 스플라인 (TrajBasis 와 같은 꼴, 행마다 합 1).

    웨이블릿 대신 흔한 곡선 표현을 썼을 때의 차이를 보려는 것이다 (Nam 외의 ablation 1). 격자와 변수 수는 TrajBasis 와 같다.
    """

    def __init__(self, length: float, n_coef: int = 5, levels: int = 6):
        from scipy.interpolate import CubicSpline
        self.length, self.n_coef, self.levels = float(length), int(n_coef), int(levels)
        self.M = self.n_coef * 2 ** self.levels
        self.s = np.arange(self.M) * self.length / self.M
        knots = np.arange(self.n_coef + 1) * self.length / self.n_coef
        self.phi = np.stack([CubicSpline(knots, np.append(e, e[0]), bc_type="periodic")(self.s) for e in np.eye(self.n_coef)], axis=1)

    def coeffs(self, y: np.ndarray) -> np.ndarray:
        """제어점 자리의 값 (스플라인은 제어점을 지나므로 phi @ coeffs(y) 는 제어점에서 y 와 같다)."""
        return np.asarray(y, float)[::2 ** self.levels]


BASES = {"wavelet": TrajBasis, "spline": SplineBasis}


class CandidateTraj:
    """기준 계획 + 계수 변화 -> MPC 가 쓰는 기준선 (중심선 격자의 ey_c, epsi_c, v_c)."""

    def __init__(self, track, base_plan, basis: TrajBasis, n_max: Callable[[np.ndarray], np.ndarray],
                 v_min: float, v_max: float):
        self.track, self.basis, self.base = track, basis, base_plan
        L, s = track.length, basis.s
        self.kappa = np.asarray(track.kappa(s), float)
        self.nb = np.interp(s, base_plan.s, base_plan.n, period=L)
        self.vb = np.interp(s, base_plan.s, base_plan.v, period=L)
        xi = np.interp(s, base_plan.s, base_plan.xi, period=L)
        self.beta = xi - self._course(self.nb)              # 차체 방향 - 진행 방향 (기준 계획의 미끄럼을 그대로 둔다)
        self.hw = np.asarray(n_max(s), float) * np.ones(len(s))
        self.v_min, self.v_max = float(v_min), float(v_max)

    def _course(self, n: np.ndarray) -> np.ndarray:
        ds = self.basis.s[1] - self.basis.s[0]
        dn = (np.roll(n, -1) - np.roll(n, 1)) / (2 * ds)
        return np.arctan2(dn, 1.0 - n * self.kappa)

    def profile(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """theta = [dn_1.., dv_1..] -> (n, xi, v) (basis.s 격자)."""
        k = self.basis.n_coef
        th = np.asarray(theta, float)
        n = np.clip(self.nb + self.basis.phi @ th[:k], -self.hw, self.hw)
        v = np.clip(self.vb + self.basis.phi @ th[k:], self.v_min, self.v_max)
        return n, self._course(n) + self.beta, v

    def reference(self, theta: np.ndarray) -> SimpleNamespace:
        n, xi, v = self.profile(theta)
        s, L, ts = self.basis.s, self.track.length, self.track.s
        return SimpleNamespace(ey_c=np.interp(ts, s, n, period=L), epsi_c=np.interp(ts, s, xi, period=L),
                               v_c=np.interp(ts, s, v, period=L))

    def plan(self, theta: np.ndarray, **info) -> SimpleNamespace:
        """진짜 주행에 쓸 계획 (plan_to_reference 가 받는 꼴)."""
        n, xi, v = self.profile(theta)
        ds = self.basis.s[1] - self.basis.s[0]
        lap = float(np.sum(ds * (1.0 - n * self.kappa) / (v * np.cos(self._course(n)))))
        return SimpleNamespace(s=self.basis.s, n=n, xi=xi, v=v, kappa=self.kappa, lap_time=lap,
                               mu_nodes=np.full(len(n), np.nan), sigma=None, mode="bo", gp=getattr(self.base, "gp", None),
                               status=info.pop("status", "bo"), solve_s=info.pop("solve_s", 0.0), theta=np.asarray(theta), **info)


# ============================================================================ Bayesian optimization
@dataclass
class BOResult:
    x: np.ndarray                 # 가장 좋았던 점
    y: float
    X: np.ndarray                 # 달려 본 모든 점과 점수
    Y: np.ndarray
    wall_s: float
    best_hist: np.ndarray = field(default_factory=lambda: np.zeros(0))


def minimize_lcb(fun: Callable[[np.ndarray], float], lo: np.ndarray, hi: np.ndarray, x0: np.ndarray, n_init: int = 20,
                 n_trials: int = 50, seed: int = 0, beta0: float = 5.0, beta1: float = 0.1, tau: float = 0.2,
                 callback: Optional[Callable] = None) -> BOResult:
    """fun 을 n_init + n_trials 번 평가해 최소를 찾는다. x0 (한 점 또는 여러 점) 를 가장 먼저 평가한다 (지금 가진 답보다
    나빠지지 않게). 나머지 처음 표본은 Sobol 로 고르게 뿌린다.

    tau: 대리 모델에는 tau log(1 + (y - y_min) / tau) 를 넣는다. 최소 근처(차이 << tau)는 그대로, 아주 나쁜 점수는 눌러서
    완주 못 한 주행 하나가 척도를 망치지 않게 한다. 자르지 않으므로 출발점이 나빠도 어느 쪽이 덜 나쁜지 남는다.
    """
    from scipy.stats import qmc
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    t0 = time.perf_counter()
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = len(lo)
    x0 = np.asarray(x0, float).reshape(-1, d)
    rng = np.random.default_rng(seed)
    to01 = lambda x: (x - lo) / (hi - lo)
    fr01 = lambda z: lo + z * (hi - lo)
    sob = qmc.Sobol(d, scramble=True, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z = np.vstack([np.clip(to01(x0), 0, 1), sob.random(max(n_init - len(x0), 0))])
    Y = []
    for z in Z:
        Y.append(float(fun(fr01(z))))
        if callback is not None:
            callback(len(Y), Y)
    Y = np.array(Y)
    kern = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(0.5 * np.ones(d), (0.05, 20.0), nu=2.5) + WhiteKernel(1e-4, (1e-7, 1e-1))
    for it in range(int(n_trials)):
        yy = tau * np.log1p((Y - Y.min()) / tau)
        gp = GaussianProcessRegressor(kern, normalize_y=True, alpha=1e-10, n_restarts_optimizer=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(Z, yy)
        kern = gp.kernel_
        kern.k1.k2.length_scale = np.clip(kern.k1.k2.length_scale, 0.06, 15.0)        # 다음 맞춤이 끝값에 갇히지 않게
        beta = beta1 + (beta0 - beta1) * (n_trials - it) / n_trials

        def lcb(z):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")           # 자료 점에서 분산이 -1e-17 같은 값이 될 때의 경고
                m, sd = gp.predict(np.atleast_2d(z), return_std=True)
            return m - math.sqrt(beta) * sd

        best = Z[np.argmin(yy)]
        C = np.vstack([rng.random((1500, d)), np.clip(best + 0.1 * rng.standard_normal((700, d)), 0, 1),
                       np.clip(best + 0.03 * rng.standard_normal((300, d)), 0, 1)])
        a = lcb(C)
        z = C[np.argmin(a)]
        for sc in (0.08, 0.04, 0.02, 0.01):                                            # 표본으로 다듬기
            P = np.clip(z + sc * rng.standard_normal((200, d)), 0, 1)
            ap = lcb(P)
            if ap.min() < lcb(z)[0]:
                z = P[np.argmin(ap)]
        Z = np.vstack([Z, z[None]])
        Y = np.append(Y, float(fun(fr01(z))))
        if callback is not None:
            callback(len(Y), Y)
    i = int(np.argmin(Y))
    return BOResult(x=fr01(Z[i]), y=float(Y[i]), X=fr01(Z), Y=Y, wall_s=time.perf_counter() - t0,
                    best_hist=np.minimum.accumulate(Y))


__all__ = ["dwt_periodic", "idwt_periodic", "TrajBasis", "SplineBasis", "BASES", "CandidateTraj", "BOResult", "minimize_lcb"]
