"""Look-ahead reference values for the MPC, bound to the current position."""
from __future__ import annotations

from typing import Dict

import numpy as np

from vsim.track.reference import Reference


class PathLookup:
    def __init__(self, ref: Reference, s_ref: float, s_center: float, vx: float):
        self.ref, self.s_ref, self.s_center, self.vx = ref, s_ref, s_center, vx

    def horizon(self, N: int, dt: float) -> Dict[str, np.ndarray]:
        """Step i advances by v * dt where v is the reference speed
        at step i-1 (the current speed for the first step). s is continuous (not wrapped)."""
        ref = self.ref
        s = np.empty(N + 1)
        s[0] = self.s_center
        vel = abs(self.vx)
        for i in range(1, N + 1):
            s[i] = s[i - 1] + vel * dt
            vel = abs(ref.v_ref_c(s[i]))
        L = ref.track.length
        sm = np.mod(s, L)
        tr = ref.track
        return dict(s=s,
                    ey=np.interp(sm, tr.s, ref.ey_c, period=L),
                    epsi=np.interp(sm, tr.s, ref.epsi_c, period=L),
                    v=np.interp(sm, tr.s, ref.v_c, period=L),
                    kappa=np.asarray(tr.kappa(sm), float))

