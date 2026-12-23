"""viewer/ 의 소스를 외부 파일이 필요 없는 html 하나(viewer/road_view.html)로 묶는다.

    for m in tracked_hill6 tracked_hill12 offroad_loop: python drive_road.py maps/$m --model real|theory --no-open     (runs/ 를 먼저 만든다)
    python viewer/build.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from vsim.track.track import Track  # noqa: E402

ROADS = (("tracked_hill12", "궤도차량 코스, 12 %", "첫 U턴은 오르막, 둘째 U턴은 내리막. 가정값.", 2),
         ("tracked_hill6", "궤도차량 코스, 6 %", "첫 U턴은 오르막, 둘째 U턴은 내리막. 가정값.", 2),
         ("offroad_loop", "비포장 순환로", "길이 386 m, 경사 최대 15 %. 모양과 높이는 가정값.", 4))


def road(name, title, note, step):
    t = Track.load(str(ROOT / "maps" / name))
    n = len(range(0, t.curve.n, step))
    s = np.arange(n) * t.length / n
    xy, r = t.xy(s), lambda a, k=3: [round(float(v), k) for v in a]
    logs = []
    for model in ("real", "theory"):
        f = ROOT / "runs" / f"road_{name}_{model}.json"
        if not f.exists():
            print("없음 (주행 기록 없이 묶는다):", f)
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        h = j["horizon"]
        j["horizon"] = dict(dt=h["dt"], every=2, s=h["s"][::2], ey=h["ey"][::2], ep_end=h["ep_end"][::2])
        j["log"] = {k: j["log"][k] for k in ("t", "s", "ey", "epsi", "vx")}
        logs.append(j)
    return dict(id=name, title=title, note=note, L=t.length, x=r(xy[:, 0], 6), y=r(xy[:, 1], 6), z=r(t.z(s)),
                bank=r(t.bank(s), 4), hw=r(t.half_width(s)), logs=logs)


def js(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def main():
    roads = "const ROADS = " + js([road(*r) for r in ROADS]) + ";\n" + "".join(
        f"const {k} = {js((ROOT / f).read_text(encoding='utf-8'))};\n" for k, f in (("DRIVE_PY", "drive_road.py"), ("LEARN_PY", "learn_road.py"), ("BO_PY", "bo_road.py")))

    def inline(m):
        src = roads if m[1] == "roads.js" else (HERE / m[1]).read_text(encoding="utf-8")
        assert "</script" not in src.lower()
        return "<script>" + src + "</script>"

    html = re.sub(r'<script src="([^"]+)"></script>', inline, (HERE / "index.html").read_text(encoding="utf-8"))
    out = HERE / "road_view.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(html) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
