"""성긴 GP 잔차 모델 (유도점 투영, DTC/투영 과정 평균).

초매개변수는 부분 표본에 맞춘 전체 GP 에서
얻고, 유도점은 k-means 중심. y 는 전체 자료의 평균과 표준편차로 정규화하고 되돌린다.
평균  mu(z) = y_std * k(z, Zm) alpha + y_mean,
alpha = Lm^-T (I + V V^T / s2)^-1 V y_n / s2,  V = Lm^-1 Kmn,  Kmm = Lm Lm^T.
분산  var = k** - q** + k*m Sigma km* + s2,  Sigma = (Kmm + Kmn Knm / s2)^-1.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular

from vsim.learn.gp import (DEFAULT_FEATURES, DEFAULT_TARGETS, GPResidual, _CasadiMixin, _metrics,
                           _Scaler, rbf_np, rbf_row_ca)

_JITTER = 1e-8


class SparseGPResidual(_CasadiMixin):
    kind = "sparse_gp"

    def __init__(self, feature_names: Sequence[str] = DEFAULT_FEATURES,
                 target_names: Sequence[str] = DEFAULT_TARGETS, dt: float = 0.0,
                 n_inducing: int = 100, n_subsample: int = 400, seed: int = 0,
                 n_restarts: int = 2, inducing: str = "kmeans"):
        if inducing not in ("kmeans", "all"):
            raise ValueError("inducing 은 'kmeans' 또는 'all'")
        self.feature_names = tuple(feature_names)
        self.target_names = tuple(target_names)
        self.dt = float(dt)
        self.n_inducing = int(n_inducing)
        self.n_subsample = int(n_subsample)
        self.seed = int(seed)
        self.n_restarts = int(n_restarts)
        self.inducing = inducing
        self.scaler: Optional[_Scaler] = None
        self.Zm: Optional[np.ndarray] = None
        self.parts: List[Dict[str, Any]] = []
        self._ca_fn = None

    # -------------------------------------------------------------------- 학습
    def fit(self, Z: np.ndarray, Y: np.ndarray,
            hyperparams: Optional[Sequence[Tuple[float, np.ndarray, float]]] = None
            ) -> Dict[str, float]:
        """hyperparams = [(const, ls, noise), ...] (표준화 입력·정규화 출력 기준)를 주면 그대로 쓴다."""
        Z = np.asarray(Z, float)
        Y = np.asarray(Y, float).reshape(len(Z), -1)
        n, d = Z.shape
        rng = np.random.default_rng(self.seed)
        self.scaler = _Scaler.fit(Z)
        Zs = self.scaler.np(Z)

        # 유도점
        if self.inducing == "all" or self.n_inducing >= n:
            self.Zm = Zs.copy()
        else:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=self.n_inducing, random_state=self.seed, n_init=4)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.Zm = km.fit(Zs).cluster_centers_

        # 초매개변수: 부분 표본의 전체 GP
        if hyperparams is None:
            sub = rng.choice(n, size=min(self.n_subsample, n), replace=False)
            gp = GPResidual(self.feature_names, self.target_names, self.dt,
                            n_restarts=self.n_restarts, seed=self.seed)
            gp.fit(Z[sub], Y[sub])
            hyperparams = []
            for j, p in enumerate(gp.parts):
                # 부분 표본 기준의 표준화(입력)·정규화(출력)를 전체 자료 기준으로 바꾼다
                ls = p["ls"] * gp.scaler.scale / self.scaler.scale
                ratio = p["y_std"] ** 2 / max(float(np.var(Y[:, j])), 1e-300)
                hyperparams.append((p["const"] * ratio, ls, p["noise"] * ratio))
        self.parts = []
        for j in range(Y.shape[1]):
            const, ls, noise = hyperparams[j]
            ls = np.asarray(ls, float) * np.ones(d)
            ym = float(Y[:, j].mean())
            ys = float(Y[:, j].std()) or 1.0
            yn = (Y[:, j] - ym) / ys
            s2 = max(float(noise), 1e-10)
            Kmm = rbf_np(self.Zm, self.Zm, const, ls) + _JITTER * const * np.eye(len(self.Zm))
            Kmn = rbf_np(self.Zm, Zs, const, ls)
            Lm = cholesky(Kmm, lower=True)
            V = solve_triangular(Lm, Kmn, lower=True)
            B = np.eye(len(self.Zm)) + V @ V.T / s2
            LB = cholesky(B, lower=True)
            c = cho_solve((LB, True), V @ yn) / s2
            alpha = solve_triangular(Lm.T, c, lower=False)
            Lm_inv = solve_triangular(Lm, np.eye(len(self.Zm)), lower=True)
            Kmm_inv = Lm_inv.T @ Lm_inv
            LB_inv = solve_triangular(LB, np.eye(len(self.Zm)), lower=True)
            Sigma = Lm_inv.T @ (LB_inv.T @ LB_inv) @ Lm_inv     # (Kmm + Kmn Knm / s2)^-1
            self.parts.append(dict(alpha=alpha, const=float(const), ls=ls, noise=s2, y_mean=ym,
                                   y_std=ys, Kmm_inv=Kmm_inv, Sigma=Sigma))
        self._ca_fn = None
        mu, _ = self.predict(Z)
        out = _metrics(Y, mu, self.target_names)
        out["n_inducing"] = float(len(self.Zm))
        return out

    # -------------------------------------------------------------------- 예측
    def predict(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Zs = self.scaler.np(np.atleast_2d(np.asarray(Z, float)))
        mus, sds = [], []
        for p in self.parts:
            Ksm = rbf_np(Zs, self.Zm, p["const"], p["ls"])
            mus.append((Ksm @ p["alpha"]) * p["y_std"] + p["y_mean"])
            q = np.einsum("ij,jk,ik->i", Ksm, p["Kmm_inv"], Ksm)
            sv = np.einsum("ij,jk,ik->i", Ksm, p["Sigma"], Ksm)
            var = np.maximum(p["const"] - q + sv + p["noise"], 0.0)
            sds.append(np.sqrt(var) * p["y_std"])
        return np.stack(mus, 1), np.stack(sds, 1)

    def _mean_ca(self, z: Any) -> Any:
        zs = self.scaler.ca(z)
        outs = []
        for p in self.parts:
            k = rbf_row_ca(zs, self.Zm, p["const"], p["ls"])
            outs.append(ca.dot(k, ca.DM(p["alpha"])) * p["y_std"] + p["y_mean"])
        return ca.horzcat(*outs)

    @property
    def n_points(self) -> int:
        return 0 if self.Zm is None else int(len(self.Zm))

    # -------------------------------------------------------------------- 저장
    def save(self, path: str) -> None:
        d: Dict[str, Any] = dict(kind="sparse_gp", feature_names=np.array(self.feature_names),
                                 target_names=np.array(self.target_names), dt=self.dt,
                                 x_mean=self.scaler.mean, x_scale=self.scaler.scale, Zm=self.Zm)
        for j, p in enumerate(self.parts):
            for k, v in p.items():
                d[f"p{j}_{k}"] = v
        np.savez(path, **d)

    @classmethod
    def _from_npz(cls, d: Any) -> "SparseGPResidual":
        m = cls([str(s) for s in d["feature_names"]], [str(s) for s in d["target_names"]],
                float(d["dt"]))
        m.scaler = _Scaler(d["x_mean"], d["x_scale"])
        m.Zm = np.array(d["Zm"])
        for j in range(len(m.target_names)):
            p = {k: np.array(d[f"p{j}_{k}"]) for k in ("alpha", "ls", "Kmm_inv", "Sigma")}
            for k in ("const", "noise", "y_mean", "y_std"):
                p[k] = float(d[f"p{j}_{k}"])
            m.parts.append(p)
        return m


__all__ = ["SparseGPResidual"]
