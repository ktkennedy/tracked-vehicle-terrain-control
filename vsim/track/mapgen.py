"""Map builder: closed course from straight, arc and clothoid segments, and the map folder writer."""
from __future__ import annotations

import math
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------- segments
def _integrate_segment(x, y, th, seg, step):
    kind = seg[0]
    L = float(seg[1])
    if kind == "straight":
        k0 = k1 = 0.0
    elif kind == "arc":
        k0 = k1 = float(seg[2])
    elif kind == "clothoid":
        k0, k1 = float(seg[2]), float(seg[3])
    else:
        raise ValueError(f"unknown segment kind: {kind}")
    m = max(1, int(math.ceil(L / step)))
    h = L / m
    pts = []
    ks = []
    for j in range(m):
        km = k0 + (k1 - k0) * (j + 0.5) / m          # curvature at sub-step midpoint
        dth = km * h
        if abs(dth) < 1e-12:
            x += h * math.cos(th)
            y += h * math.sin(th)
        else:
            r = 1.0 / km
            x += r * (math.sin(th + dth) - math.sin(th))
            y += -r * (math.cos(th + dth) - math.cos(th))
        th += dth
        pts.append((x, y))
        ks.append(k0 + (k1 - k0) * (j + 1) / m)
    return x, y, th, pts, ks


def segments_track(segments: Sequence[Tuple], width: float, step: float = 0.05,
                   tol: float = 1e-3, bank: Optional[Sequence[float]] = None) -> Dict:
    """Assemble ("straight", L), ("arc", L, kappa), ("clothoid", L, k0, k1) pieces.

    Raises ValueError when the end does not meet the start (position tol [m], heading tol [rad]).
    bank: optional bank angle per segment (linear blend over clothoids is up to the caller).
    """
    x = y = th = 0.0
    pts = [(0.0, 0.0)]
    seg_id = [0]
    for k, seg in enumerate(segments):
        x, y, th, p, _ = _integrate_segment(x, y, th, seg, step)
        pts.extend(p)
        seg_id.extend([k] * len(p))
    gap = math.hypot(x, y)
    dth = (th + math.pi) % (2 * math.pi) - math.pi
    if gap > tol or abs(dth) > tol:
        raise ValueError(f"segments do not close: gap {gap:.4g} m, heading {dth:.4g} rad")
    P = np.array(pts[:-1])
    seg_id = np.array(seg_id[:-1])
    d = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(d)])
    dx = np.gradient(P[:, 0])
    dy = np.gradient(P[:, 1])
    nrm = np.hypot(dx, dy)
    nx, ny = -dy / nrm, dx / nrm
    left = P + 0.5 * width * np.column_stack([nx, ny])
    right = P - 0.5 * width * np.column_stack([nx, ny])
    road = None
    if bank is not None:
        b = np.asarray([bank[i] for i in seg_id], float)
        road = np.column_stack([s, np.zeros_like(s), b, np.zeros_like(s)])
    return dict(center=P, inner=right, outer=left, road3d=road,
                args=dict(kind="segments", segments=[list(sg) for sg in segments], width=float(width)))


# ---------------------------------------------------------------------------- save
def save_map(track_arrays: Dict, map_dir: str, meta: Optional[Dict] = None) -> str:
    """Write Traj/centerline.txt (x, y, 0), innerwall.txt, outerwall.txt, road3d.txt, meta.yaml."""
    import yaml

    traj = os.path.join(map_dir, "Traj")
    os.makedirs(traj, exist_ok=True)
    c = np.asarray(track_arrays["center"], float)
    if c.shape[1] < 3:
        c = np.column_stack([c, np.zeros(len(c))])
    np.savetxt(os.path.join(traj, "centerline.txt"), c, delimiter=",")
    np.savetxt(os.path.join(traj, "innerwall.txt"), np.asarray(track_arrays["inner"])[:, :2], delimiter=",")
    np.savetxt(os.path.join(traj, "outerwall.txt"), np.asarray(track_arrays["outer"])[:, :2], delimiter=",")
    if track_arrays.get("road3d") is not None:
        np.savetxt(os.path.join(traj, "road3d.txt"), track_arrays["road3d"], delimiter=",",
                   header="s,z,bank,grade")
    m = dict(meta or {})
    args = track_arrays.get("args", {})
    m.setdefault("width", args.get("width"))
    m.setdefault("units", "m, rad")
    m.setdefault("generator", args)
    with open(os.path.join(map_dir, "meta.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(_plain(m), f, sort_keys=False, allow_unicode=True)
    return map_dir


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o
