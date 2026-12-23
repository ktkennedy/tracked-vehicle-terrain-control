"""GP 잔차 모델 (scikit-learn GPR: 상수 x ARD RBF + 백색 잡음, 입력 표준화, normalize_y).

예측은 학습 뒤 꺼낸 배열로 numpy 에서 직접 한다(저장/불러오기 뒤에도 같은 길). 이 값은 scikit-learn 의
`predict` 와 같다(시험). `casadi()` 의 평균은 normalize_y 의 평균과 표준편차를 모두 되돌린다:
  mu(z) = y_std * k(z, X)^T alpha + y_mean
"""
from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import casadi as ca
import numpy as np


DEFAULT_FEATURES: Tuple[str, ...] = ("vy", "r", "a", "delta")
DEFAULT_TARGETS: Tuple[str, ...] = ("vy", "r")


# ---------------------------------------------------------------------------- 공통 도구
def rbf_np(A: np.ndarray, B: np.ndarray, const: float, ls: np.ndarray) -> np.ndarray:
    As, Bs = A / ls, B / ls
    d2 = np.sum(As ** 2, 1)[:, None] + np.sum(Bs ** 2, 1)[None, :] - 2.0 * As @ Bs.T
    return const * np.exp(-0.5 * np.maximum(d2, 0.0))


def rbf_row_ca(zs: Any, centers: np.ndarray, const: float, ls: np.ndarray) -> Any:
    """zs (1 x d, SX) 와 고정 중심 (n x d) 사이의 RBF 값 (n x 1)."""
    C = centers / ls
    zl = zs / ca.DM(ls.reshape(1, -1))
    d2 = ca.sumsqr(zl) + ca.DM(np.sum(C ** 2, 1)) - 2.0 * ca.mtimes(ca.DM(C), zl.T)
    return const * ca.exp(-0.5 * d2)


class _Scaler:
    def __init__(self, mean: np.ndarray, scale: np.ndarray):
        self.mean = np.asarray(mean, float).reshape(-1)
        self.scale = np.asarray(scale, float).reshape(-1)

    @staticmethod
    def fit(Z: np.ndarray) -> "_Scaler":
        sc = Z.std(axis=0)
        sc[sc < 1e-12] = 1.0
        return _Scaler(Z.mean(axis=0), sc)

    def np(self, Z: np.ndarray) -> np.ndarray:
        return (Z - self.mean) / self.scale

    def ca(self, z: Any) -> Any:
        return (z - ca.DM(self.mean.reshape(1, -1))) / ca.DM(self.scale.reshape(1, -1))


def _metrics(Y: np.ndarray, mu: np.ndarray, names: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {"n": float(len(Y))}
    for j, n in enumerate(names):
        e = Y[:, j] - mu[:, j]
        out[f"rmse_{n}"] = float(np.sqrt(np.mean(e ** 2)))
        var = float(np.var(Y[:, j]))
        out[f"r2_{n}"] = float(1.0 - np.mean(e ** 2) / var) if var > 0 else float("nan")
    return out


class _CasadiMixin:
    """평균 함수의 CasADi 판과 야코비안."""
    feature_names: Tuple[str, ...]
    target_names: Tuple[str, ...]
    _ca_fn: Optional[ca.Function] = None

    def _mean_ca(self, z: Any) -> Any:  # pragma: no cover - 하위 클래스가 채운다
        raise NotImplementedError

    def casadi(self) -> ca.Function:
        if self._ca_fn is None:
            z = ca.SX.sym("z", 1, len(self.feature_names))
            self._ca_fn = ca.Function(f"{type(self).__name__}_mean", [z], [self._mean_ca(z)],
                                      ["z"], ["mu"])
        return self._ca_fn

    def linearize(self, z0: np.ndarray) -> np.ndarray:
        z = ca.SX.sym("z", 1, len(self.feature_names))
        J = ca.Function("J", [z], [ca.jacobian(self._mean_ca(z), z)])
        return np.array(J(np.asarray(z0, float).reshape(1, -1)))


# ---------------------------------------------------------------------------- 전체 GP
class GPResidual(_CasadiMixin):
    kind = "gp"

    def __init__(self, feature_names: Sequence[str] = DEFAULT_FEATURES,
                 target_names: Sequence[str] = DEFAULT_TARGETS, dt: float = 0.0,
                 n_restarts: int = 2, seed: int = 0):
        self.feature_names = tuple(feature_names)
        self.target_names = tuple(target_names)
        self.dt = float(dt)
        self.n_restarts = int(n_restarts)
        self.seed = int(seed)
        self.scaler: Optional[_Scaler] = None
        self.parts: List[Dict[str, Any]] = []
        self.sk_models: List[Any] = []   # 학습 직후에만 있다 (저장하지 않는다)
        self._ca_fn = None

    def fit(self, Z: np.ndarray, Y: np.ndarray) -> Dict[str, float]:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        Z = np.asarray(Z, float)
        Y = np.asarray(Y, float).reshape(len(Z), -1)
        if Y.shape[1] != len(self.target_names) or Z.shape[1] != len(self.feature_names):
            raise ValueError("Z/Y 열 수가 이름과 맞지 않는다")
        self.scaler = _Scaler.fit(Z)
        Zs = self.scaler.np(Z)
        self.parts, self.sk_models = [], []
        for j in range(Y.shape[1]):
            kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                      * RBF(np.ones(Z.shape[1]), (1e-2, 1e3))
                      + WhiteKernel(1e-2, (1e-8, 1e0)))
            gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-8, normalize_y=True,
                                           n_restarts_optimizer=self.n_restarts,
                                           random_state=self.seed + j)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gpr.fit(Zs, Y[:, j])
            k = gpr.kernel_
            self.parts.append({
                "X": np.array(gpr.X_train_, float),
                "alpha": np.asarray(gpr.alpha_, float).reshape(-1),
                "const": float(k.k1.k1.constant_value),
                "ls": np.atleast_1d(np.asarray(k.k1.k2.length_scale, float)) * np.ones(Z.shape[1]),
                "noise": float(k.k2.noise_level),
                "y_mean": float(np.asarray(gpr._y_train_mean).reshape(-1)[0]),
                "y_std": float(np.asarray(gpr._y_train_std).reshape(-1)[0]),
                "L": np.array(gpr.L_, float),
            })
            self.sk_models.append(gpr)
        self._ca_fn = None
        mu, _ = self.predict(Z)
        return _metrics(Y, mu, self.target_names)

    def predict(self, Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        from scipy.linalg import solve_triangular
        Zs = self.scaler.np(np.atleast_2d(np.asarray(Z, float)))
        mus, sds = [], []
        for p in self.parts:
            Ks = rbf_np(Zs, p["X"], p["const"], p["ls"])
            mus.append((Ks @ p["alpha"]) * p["y_std"] + p["y_mean"])
            v = solve_triangular(p["L"], Ks.T, lower=True)
            var = np.maximum(p["const"] + p["noise"] - np.sum(v ** 2, 0), 0.0)
            sds.append(np.sqrt(var) * p["y_std"])
        return np.stack(mus, 1), np.stack(sds, 1)

    def _mean_ca(self, z: Any) -> Any:
        zs = self.scaler.ca(z)
        outs = []
        for p in self.parts:
            k = rbf_row_ca(zs, p["X"], p["const"], p["ls"])
            outs.append(ca.dot(k, ca.DM(p["alpha"])) * p["y_std"] + p["y_mean"])
        return ca.horzcat(*outs)

    @property
    def n_points(self) -> int:
        return int(self.parts[0]["X"].shape[0]) if self.parts else 0

    def save(self, path: str) -> None:
        d: Dict[str, Any] = dict(kind="gp", feature_names=np.array(self.feature_names),
                                 target_names=np.array(self.target_names), dt=self.dt,
                                 x_mean=self.scaler.mean, x_scale=self.scaler.scale)
        for j, p in enumerate(self.parts):
            for k, v in p.items():
                d[f"p{j}_{k}"] = v
        np.savez(path, **d)

    @classmethod
    def _from_npz(cls, d: Any) -> "GPResidual":
        m = cls([str(s) for s in d["feature_names"]], [str(s) for s in d["target_names"]],
                float(d["dt"]))
        m.scaler = _Scaler(d["x_mean"], d["x_scale"])
        for j in range(len(m.target_names)):
            p = {k: d[f"p{j}_{k}"] for k in ("X", "alpha", "ls", "L")}
            for k in ("const", "noise", "y_mean", "y_std"):
                p[k] = float(d[f"p{j}_{k}"])
            m.parts.append(p)
        return m

    def hyperparams(self) -> List[Tuple[float, np.ndarray, float]]:
        """(const, ls, noise) 목록. noise 에는 GPR 의 alpha(1e-8) 를 더한 실제 대각 값을 준다."""
        return [(p["const"], p["ls"].copy(), p["noise"] + 1e-8) for p in self.parts]


# ---------------------------------------------------------------------------- 편의 함수
def load_residual(path: str):
    """GPResidual / SparseGPResidual 저장 파일(npz)을 읽는다."""
    from vsim.learn.sparse_gp import SparseGPResidual
    if not os.path.exists(path) and os.path.exists(path + ".npz"):
        path = path + ".npz"      # np.savez 는 확장자를 붙인다
    d = np.load(path, allow_pickle=False)
    kind = str(d["kind"])
    if kind == "gp":
        return GPResidual._from_npz(d)
    if kind == "sparse_gp":
        return SparseGPResidual._from_npz(d)
    raise ValueError(f"모르는 잔차 모델 종류: {kind}")


__all__ = ["GPResidual", "load_residual", "rbf_np", "rbf_row_ca",
           "DEFAULT_FEATURES", "DEFAULT_TARGETS"]
