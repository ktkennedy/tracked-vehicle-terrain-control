"""궤도 차량용 맵. 다시 만들기: python -m vsim.tracked.maps

tracked_course   중형 궤도 차량(폭 3.2 m 가정)에 맞춘 닫힌 평지 코스. 반쪽(180° 회전)을 두 번 이어 붙이므로 언제나 닫힌다.
                 반쪽 = 직선 15 m → S자(반지름 18 m 호 8 m, 반대 방향 16 m, 다시 8 m) → 직선 8 m → 클로소이드 5 m →
                 반지름 16 m 반원 → 클로소이드 5 m. 폭 9 m
tracked_hill6    같은 코스에서 첫 U 턴은 오르막 6 %, 둘째 U 턴은 내리막 6 %
tracked_hill12   같은 배치, 12 %
모든 치수와 경사는 이 연구를 위해 정한 값이다 (실제 시험로가 아니다).
"""
from __future__ import annotations

import math
import os

import numpy as np

from vsim.track.mapgen import save_map, segments_track
from vsim.track.track import Track
from vsim.tracked.offroad import ROOT, GradeProfile

R_TURN, R_CHICANE, L_CHICANE, L_CLOTH, WIDTH = 16.0, 18.0, 8.0, 5.0, 9.0


def tracked_course() -> dict:
    k, kc = 1.0 / R_TURN, 1.0 / R_CHICANE
    half = [("straight", 15.0), ("arc", L_CHICANE, kc), ("arc", 2 * L_CHICANE, -kc), ("arc", L_CHICANE, kc),
            ("straight", 8.0), ("clothoid", L_CLOTH, 0.0, k), ("arc", math.pi * R_TURN - L_CLOTH, k),
            ("clothoid", L_CLOTH, k, 0.0)]
    out = segments_track(half + half, WIDTH, step=0.05, tol=1e-3)
    out["args"] = dict(kind="tracked_course", R_turn=R_TURN, R_chicane=R_CHICANE, L_chicane=L_CHICANE,
                       L_clothoid=L_CLOTH, width=WIDTH)
    return out


def main() -> None:
    flat = os.path.join(ROOT, "maps", "tracked_course")
    base = "straights, S-bend R 18 m, U-turns R 16 m with 5 m clothoids, width 9 m"
    save_map(tracked_course(), flat, meta=dict(description=f"{base}. Dimensions chosen for this study, not a real test track.", width=WIDTH))
    t = Track.load(flat)
    for pct in (6, 12):
        q = 0.01 * pct
        g = np.tan(GradeProfile(((52.0, 108.0, q), (162.0, 218.0, -q)), t.length)(t.s))
        z = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * t.ds)])
        arr = tracked_course()
        arr["road3d"] = np.column_stack([t.s, z, 0.0 * z, np.arctan(g)])
        save_map(arr, os.path.join(ROOT, "maps", f"tracked_hill{pct}"),
                 meta=dict(description=f"tracked_course with a {pct} % climb on the first U-turn and descent on the second. Assumed values.", width=WIDTH))


if __name__ == "__main__":
    main()
