"""Closed track (centerline spline, walls, 3D road) and Frenet transforms.

Map folder: Traj/centerline.txt (x, y[, ...]), Traj/innerwall.txt,
Traj/outerwall.txt (comma separated), optional Traj/road3d.txt (s, z, bank, grade).
"""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline, splev, splprep

TWO_PI = 2.0 * math.pi


def wrap_angle(a: float) -> float:
    """Wrap to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


def _dedupe_closed(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)[:, :2]
    keep = np.ones(len(xy), dtype=bool)
    d = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    scale = max(float(np.ptp(xy[:, 0])), float(np.ptp(xy[:, 1])), 1e-9)
    keep[1:] = d > 1e-9 * scale
    xy = xy[keep]
    if np.hypot(*(xy[-1] - xy[0])) <= 1e-9 * scale:
        xy = xy[:-1]
    return xy


class ClosedCurve:
    """Periodic cubic spline resampled at equal arc length; s in [0, length).

    Scalar evaluation and projection use plain `math` for speed.
    """

    def __init__(self, xy: np.ndarray, ds: Optional[float] = None, smooth: float = 0.0):
        xy = _dedupe_closed(xy)
        if len(xy) < 4:
            raise ValueError("closed curve needs at least 4 distinct points")
        pts = np.vstack([xy, xy[:1]])
        m = len(pts)
        tck, _ = splprep([pts[:, 0], pts[:, 1]], s=float(smooth) * m, per=1, k=3)
        # arc length by dense sampling
        M = max(20000, 60 * m)
        u = np.linspace(0.0, 1.0, M + 1)
        x, y = splev(u, tck)
        seg = np.hypot(np.diff(x), np.diff(y))
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        length = float(cum[-1])
        if ds is None:
            ds = 0.05 if length < 200.0 else 0.25
        n = max(16, int(round(length / ds)))
        self.length = length
        self.n = n
        self.ds = length / n
        s_grid = np.arange(n) * self.ds
        u_grid = np.interp(s_grid, cum, u)
        gx, gy = splev(u_grid, tck)
        s_ext = np.concatenate([s_grid, [length]])
        P = np.column_stack([np.concatenate([gx, gx[:1]]), np.concatenate([gy, gy[:1]])])
        self._cs = CubicSpline(s_ext, P, bc_type="periodic")
        c = self._cs.c  # (4, n, 2), highest power first
        self._cx = c[:, :, 0].T.tolist()
        self._cy = c[:, :, 1].T.tolist()
        self.s = s_grid
        self.x = np.asarray(gx)
        self.y = np.asarray(gy)
        d1 = self._cs(s_grid, 1)
        d2 = self._cs(s_grid, 2)
        self.psi_grid = np.unwrap(np.arctan2(d1[:, 1], d1[:, 0]))
        sp = np.hypot(d1[:, 0], d1[:, 1])
        self.kappa_grid = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / sp ** 3
        self._xy_grid = np.column_stack([self.x, self.y])

    # ------------------------------------------------------------------ scalar eval
    def _eval(self, s: float) -> Tuple[float, float, float, float, float, float]:
        L = self.length
        s = s % L
        i = int(s / self.ds)
        if i >= self.n:
            i = self.n - 1
        t = s - i * self.ds
        a, b, c, d = self._cx[i]
        x = ((a * t + b) * t + c) * t + d
        dx = (3.0 * a * t + 2.0 * b) * t + c
        ddx = 6.0 * a * t + 2.0 * b
        a, b, c, d = self._cy[i]
        y = ((a * t + b) * t + c) * t + d
        dy = (3.0 * a * t + 2.0 * b) * t + c
        ddy = 6.0 * a * t + 2.0 * b
        return x, y, dx, dy, ddx, ddy

    def xy(self, s):
        if np.ndim(s) == 0:
            x, y = self._eval(float(s))[:2]
            return np.array([x, y])
        out = self._cs(np.mod(np.asarray(s, float), self.length))
        return out

    def psi(self, s):
        if np.ndim(s) == 0:
            _, _, dx, dy, _, _ = self._eval(float(s))
            return math.atan2(dy, dx)
        d1 = self._cs(np.mod(np.asarray(s, float), self.length), 1)
        return np.arctan2(d1[..., 1], d1[..., 0])

    def kappa(self, s):
        if np.ndim(s) == 0:
            _, _, dx, dy, ddx, ddy = self._eval(float(s))
            return (dx * ddy - dy * ddx) / (dx * dx + dy * dy) ** 1.5
        sm = np.mod(np.asarray(s, float), self.length)
        d1 = self._cs(sm, 1)
        d2 = self._cs(sm, 2)
        return (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]) / np.hypot(d1[..., 0], d1[..., 1]) ** 3

    # ------------------------------------------------------------------ frenet
    def frenet_to_global(self, s: float, ey: float, epsi: float = 0.0) -> Tuple[float, float, float]:
        x, y, dx, dy, _, _ = self._eval(float(s))
        sp = math.hypot(dx, dy)
        tx, ty = dx / sp, dy / sp
        return x - ey * ty, y + ey * tx, wrap_angle(math.atan2(dy, dx) + epsi)

    def nearest_index(self, X: float, Y: float, s_hint: Optional[float] = None, window: float = 5.0) -> int:
        if s_hint is None:
            d2 = (self.x - X) ** 2 + (self.y - Y) ** 2
            return int(np.argmin(d2))
        i0 = int((s_hint % self.length) / self.ds)
        w = max(8, int(window / self.ds))
        if 2 * w + 1 >= self.n:
            return self.nearest_index(X, Y, None)
        idx = np.arange(i0 - w, i0 + w + 1) % self.n
        d2 = (self.x[idx] - X) ** 2 + (self.y[idx] - Y) ** 2
        k = int(np.argmin(d2))
        if k == 0 or k == len(idx) - 1:      # hit the window edge -> global search
            return self.nearest_index(X, Y, None)
        return int(idx[k])

    def project(self, X: float, Y: float, s_hint: Optional[float] = None) -> Tuple[float, float]:
        """Returns (s, ey) of the closest point; s in [0, length)."""
        i = self.nearest_index(X, Y, s_hint)
        s = i * self.ds
        for _ in range(30):
            x, y, dx, dy, ddx, ddy = self._eval(s)
            ex, ey_ = X - x, Y - y
            g = ex * dx + ey_ * dy
            h = dx * dx + dy * dy - (ex * ddx + ey_ * ddy)
            if h <= 1e-12:
                h = dx * dx + dy * dy
            step = g / h
            if step > 2 * self.ds:
                step = 2 * self.ds
            elif step < -2 * self.ds:
                step = -2 * self.ds
            s += step
            if abs(step) < 1e-13 * max(1.0, self.length):
                break
        x, y, dx, dy, _, _ = self._eval(s)
        sp = math.hypot(dx, dy)
        ey = ((Y - y) * dx - (X - x) * dy) / sp
        return s % self.length, ey

    def global_to_frenet(self, X: float, Y: float, psi: float = 0.0,
                         s_hint: Optional[float] = None) -> Tuple[float, float, float]:
        s, ey = self.project(X, Y, s_hint)
        _, _, dx, dy, _, _ = self._eval(s)
        return s, ey, wrap_angle(psi - math.atan2(dy, dx))


class Track:
    """Closed track. Centerline + half width + (z, bank, grade) on an equal-ds grid."""

    def __init__(self, center_xy: np.ndarray, inner: Optional[np.ndarray] = None,
                 outer: Optional[np.ndarray] = None, half_width: Optional[float] = None,
                 road3d: Optional[np.ndarray] = None, ds: Optional[float] = None,
                 smooth: float = 0.0, name: str = "track", meta: Optional[Dict] = None):
        self.name = name
        self.meta = dict(meta or {})
        self.curve = ClosedCurve(center_xy, ds=ds, smooth=smooth)
        self.inner = None if inner is None else np.asarray(inner, float)[:, :2]
        self.outer = None if outer is None else np.asarray(outer, float)[:, :2]
        n = self.curve.n
        if self.inner is not None and self.outer is not None:
            self._hw_grid = self._half_width_from_walls()
        elif half_width is not None:
            self._hw_grid = np.full(n, float(half_width))
        else:
            raise ValueError("need walls or a constant half_width")
        self._z = np.zeros(n)
        self._bank = np.zeros(n)
        self._grade = np.zeros(n)
        if road3d is not None and len(road3d):
            r = np.asarray(road3d, float)
            sr = np.mod(r[:, 0], self.length)
            order = np.argsort(sr)
            sr = sr[order]
            for col, arr in ((1, self._z), (2, self._bank), (3, self._grade)):
                if r.shape[1] > col:
                    v = r[order, col]
                    arr[:] = np.interp(self.s, sr, v, period=self.length)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, map_dir: str, ds: Optional[float] = None, smooth: Optional[float] = None) -> "Track":
        traj = os.path.join(map_dir, "Traj")
        center = np.loadtxt(os.path.join(traj, "centerline.txt"), delimiter=",", ndmin=2)
        meta: Dict = {}
        mpath = os.path.join(map_dir, "meta.yaml")
        if os.path.exists(mpath):
            import yaml
            with open(mpath, encoding="utf-8") as f:
                meta = yaml.safe_load(f) or {}
        inner = outer = None
        ip, op = os.path.join(traj, "innerwall.txt"), os.path.join(traj, "outerwall.txt")
        if os.path.exists(ip) and os.path.exists(op):
            inner = np.loadtxt(ip, delimiter=",", ndmin=2)
            outer = np.loadtxt(op, delimiter=",", ndmin=2)
        road = None
        rp = os.path.join(traj, "road3d.txt")
        if os.path.exists(rp):
            road = np.loadtxt(rp, delimiter=",", ndmin=2)
        hw = meta.get("half_width")
        if hw is None and meta.get("width") is not None:
            hw = 0.5 * float(meta["width"])
        if ds is None:
            ds = meta.get("ds")
        if smooth is None:
            smooth = float(meta.get("smooth", 0.0))
        return cls(center, inner, outer, half_width=hw, road3d=road, ds=ds, smooth=smooth,
                   name=os.path.basename(os.path.normpath(map_dir)), meta=meta)

    def _half_width_from_walls(self) -> np.ndarray:
        from scipy.spatial import cKDTree
        res = []
        for wall in (self.inner, self.outer):
            w = _dedupe_closed(wall)
            w = np.vstack([w, w[:1]])
            seg = np.hypot(np.diff(w[:, 0]), np.diff(w[:, 1]))
            step = 0.25 * self.curve.ds
            pts = [w[:1]]
            for k in range(len(seg)):
                m = max(1, int(math.ceil(seg[k] / step)))
                t = np.arange(1, m + 1)[:, None] / m
                pts.append(w[k] + t * (w[k + 1] - w[k]))
            pts = np.vstack(pts)
            d, _ = cKDTree(pts).query(self.curve._xy_grid)
            res.append(d)
        return np.minimum(res[0], res[1])

    # ------------------------------------------------------------------ properties
    @property
    def length(self) -> float:
        return self.curve.length

    @property
    def ds(self) -> float:
        return self.curve.ds

    @property
    def s(self) -> np.ndarray:
        return self.curve.s

    @property
    def kappa_grid(self) -> np.ndarray:
        return self.curve.kappa_grid

    @property
    def half_width_grid(self) -> np.ndarray:
        return self._hw_grid

    @property
    def half_width_min(self) -> float:
        return float(np.min(self._hw_grid))

    def xy(self, s):
        return self.curve.xy(s)

    def psi(self, s):
        return self.curve.psi(s)

    def kappa(self, s):
        return self.curve.kappa(s)

    def _grid_interp(self, arr: np.ndarray, s):
        if np.ndim(s) == 0:
            sm = float(s) % self.length
            i = int(sm / self.ds)
            if i >= self.curve.n:
                i = self.curve.n - 1
            j = (i + 1) % self.curve.n
            t = sm / self.ds - i
            return float(arr[i] * (1.0 - t) + arr[j] * t)
        return np.interp(np.mod(s, self.length), self.s, arr, period=self.length)

    def half_width(self, s):
        return self._grid_interp(self._hw_grid, s)

    def z(self, s):
        return self._grid_interp(self._z, s)

    def bank(self, s):
        return self._grid_interp(self._bank, s)

    def grade(self, s):
        return self._grid_interp(self._grade, s)

    @property
    def has_3d(self) -> bool:
        return bool(np.any(self._z) or np.any(self._bank) or np.any(self._grade))

    def frenet_to_global(self, s: float, ey: float, epsi: float = 0.0) -> Tuple[float, float, float]:
        return self.curve.frenet_to_global(s, ey, epsi)

    def global_to_frenet(self, X: float, Y: float, psi: float = 0.0,
                         s_hint: Optional[float] = None) -> Tuple[float, float, float]:
        return self.curve.global_to_frenet(X, Y, psi, s_hint)

    def boundaries(self) -> Tuple[np.ndarray, np.ndarray]:
        """(left, right) boundary polylines from the half-width grid (closed)."""
        psi = self.curve.psi_grid
        nx, ny = -np.sin(psi), np.cos(psi)
        hw = self._hw_grid
        left = np.column_stack([self.curve.x + hw * nx, self.curve.y + hw * ny])
        right = np.column_stack([self.curve.x - hw * nx, self.curve.y - hw * ny])
        return left, right
