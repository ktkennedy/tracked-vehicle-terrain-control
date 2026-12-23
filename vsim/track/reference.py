"""Reference to follow: the path itself and its centerline-Frenet form (for MPC)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from vsim.track.track import ClosedCurve, Track


def speed_profile(kappa: np.ndarray, ds: float, ay_max: float, ax_max: float, ax_min: float,
                  v_max: float, v_min: float = 0.0) -> np.ndarray:
    """Curvature-limited speed with forward (accel) and backward (brake) passes on a closed loop."""
    kappa = np.asarray(kappa, float)
    n = len(kappa)
    with np.errstate(divide="ignore"):
        v_lim = np.sqrt(ay_max / np.maximum(np.abs(kappa), 1e-12))
    v_lim = np.clip(v_lim, v_min, v_max)
    v = np.tile(v_lim, 3)
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * ax_max * ds))
    amin = abs(ax_min)
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * amin * ds))
    return v[n:2 * n].copy()


class Reference:
    """(1) path: own arc length s_path, x, y, psi, kappa, v_ref.
    (2) centerline Frenet: ey_ref(s), epsi_ref(s), v_ref_c(s) on the track grid.
    """

    def __init__(self, track: Track, path: ClosedCurve, v_path: np.ndarray,
                 ey_c: np.ndarray, epsi_c: np.ndarray, v_c: np.ndarray, name: str = "reference"):
        self.track = track
        self.path = path
        self.name = name
        self.v_path = np.asarray(v_path, float)            # on path grid
        dv = np.gradient(self.v_path, path.ds)
        self.a_path = self.v_path * dv                      # v dv/ds
        self.ey_c = np.asarray(ey_c, float)                 # on track grid
        self.epsi_c = np.asarray(epsi_c, float)
        self.v_c = np.asarray(v_c, float)

    # ---------------------------------------------------------------- builders
    @classmethod
    def centerline(cls, track: Track, speed: Optional[Dict] = None, v_const: Optional[float] = None) -> "Reference":
        k = track.kappa_grid
        if v_const is not None:
            v = np.full(len(k), float(v_const))
        else:
            sp = dict(ay_max=2.0, ax_max=1.0, ax_min=-1.5, v_max=5.0)
            sp.update(speed or {})
            v = speed_profile(k, track.ds, **sp)
        z = np.zeros(len(k))
        return cls(track, track.curve, v, z, z.copy(), v.copy(), name="centerline")

    # ---------------------------------------------------------------- lookups
    def _path_interp(self, arr: np.ndarray, s: float) -> float:
        p = self.path
        sm = s % p.length
        i = int(sm / p.ds)
        if i >= p.n:
            i = p.n - 1
        j = (i + 1) % p.n
        t = sm / p.ds - i
        return float(arr[i] * (1.0 - t) + arr[j] * t)

    def _track_interp(self, arr: np.ndarray, s: float) -> float:
        return self.track._grid_interp(arr, s)

    def v_ref(self, s_path: float) -> float:
        return self._path_interp(self.v_path, s_path)

    def a_ref(self, s_path: float) -> float:
        return self._path_interp(self.a_path, s_path)

    def kappa_ref(self, s_path: float) -> float:
        return self.path.kappa(float(s_path))

    def ey_ref(self, s: float) -> float:
        return self._track_interp(self.ey_c, s)

    def epsi_ref(self, s: float) -> float:
        return self._track_interp(self.epsi_c, s)

    def v_ref_c(self, s: float) -> float:
        return self._track_interp(self.v_c, s)

    @property
    def lap_time_estimate(self) -> float:
        return float(np.sum(self.path.ds / np.maximum(self.v_path, 0.1)))
