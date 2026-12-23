"""3D 화면과 README 의 영상을 만든다. 저장소 폴더에서 실행한다.

    python viewer/build.py                viewer/ 의 소스를 html 하나(viewer/road_view.html)로 묶는다
    python viewer/build.py --demo runs/learn_my_road_bo.json [...]
                                          주행 기록을 viewer/demo/<이름>.js 로 옮긴다
    python viewer/build.py --media        위 둘과 README 의 영상·화면 그림(docs/media/)까지 한 번에 다시 만든다
                                          (결과를 다시 계산한 뒤에 쓴다. 영상에는 Node.js, playwright, ffmpeg 가 필요하다)

road_view.html   더블클릭으로 열리는 화면. drive_road.py 와 learn_road.py 가 여기에 결과를 넣어 runs/ 에 html 을 쓴다.
                 기본 도로의 주행 기록(runs/road_<맵>_<real|theory>.json)을 함께 넣는다. --media 는 없는 기록을 먼저 만든다.
demo/<이름>.js    road_view.html?run=<이름> 으로 열면 재생되는 기록 (저장소 맨 위의 index.html 과 README 의 영상이 쓴다).
                 크기를 줄이려고 예측 구간은 두 주기에 하나만 남긴다.
--media 가 쓰는 주행은 python -m vsim.experiments.learning 이 runs/learning/ 에 남긴 것이다 (아래 DEMOS, MEDIA).
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from drive_road import boot_payload  # noqa: E402
from vsim.track.track import Track  # noqa: E402

ROADS = (("tracked_hill12", "궤도차량 코스, 12 %", "첫 U턴은 오르막, 둘째 U턴은 내리막. 가정값.", 2),
         ("tracked_hill6", "궤도차량 코스, 6 %", "첫 U턴은 오르막, 둘째 U턴은 내리막. 가정값.", 2),
         ("offroad_loop", "비포장 순환로", "길이 386 m, 경사 최대 15 %. 모양과 높이는 가정값.", 4))
LOG_KEYS = ("t", "s", "ey", "epsi", "vx")          # 화면이 쓰는 열

# --media 가 만드는 것. 영상을 바꾸려면 여기만 고친다 (인자는 viewer/record.js 의 옵션. 끝의 True 는 자막을 짧게: 작은 영상용).
DEMOS = ("tracked_hill12", "offroad_loop")         # runs/learning/<도로>_bo_0/ 의 주행 -> viewer/demo/learn_<도로>_bo.js
RUN = "viewer/road_view.html?run=learn_tracked_hill12_bo"
MEDIA = (("docs/media/learning_hill12.gif", RUN, ["--yaw", "3.14159", "--pit", "0.8", "--dist", "86", "--size", "800x450", "--fps", "15"], False),
         ("docs/media/chase_hill12.gif", RUN, ["--cam", "1", "--from", "12", "--to", "30", "--speed", "2.5", "--fps", "10", "--size", "480x270", "--hold", "0.5"], True),
         ("docs/media/road_maker.jpg", "viewer/road_view.html", ["--size", "1280x760"], False),
         ("docs/media/save_box.png", "viewer/road_view.html", ["--size", "1280x760", "--el", "savebox"], False))


def slim(lap: dict) -> dict:
    """주행 기록 하나에서 화면이 쓰는 것만 남긴다."""
    j, h = dict(lap), lap.get("horizon")
    if h and not h.get("every"):
        j["horizon"] = dict(dt=h["dt"], every=2, s=h["s"][::2], ey=h["ey"][::2], ep_end=h["ep_end"][::2])
    j["log"] = {k: lap["log"][k] for k in LOG_KEYS}
    return j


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
        logs.append(slim(json.loads(f.read_text(encoding="utf-8"))))
    return dict(id=name, title=title, note=note, L=t.length, x=r(xy[:, 0], 6), y=r(xy[:, 1], 6), z=r(t.z(s)),
                bank=r(t.bank(s), 4), hw=r(t.half_width(s)), logs=logs)


def js(v):
    return json.dumps(v, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def bundle() -> None:
    roads = "const ROADS = " + js([road(*r) for r in ROADS]) + ";\n"

    def inline(m):
        src = roads if m[1] == "roads.js" else (HERE / m[1]).read_text(encoding="utf-8")
        assert "</script" not in src.lower()
        return "<script>" + src + "</script>"

    html = re.sub(r'<script src="([^"]+)"></script>', inline, (HERE / "index.html").read_text(encoding="utf-8"))
    out = HERE / "road_view.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{len(html) / 1e6:.1f} MB")


def demo(path: str) -> None:
    f = Path(path)
    d = json.loads(f.read_text(encoding="utf-8"))
    if d.get("kind") == "vsim_road_learn":
        d = dict(d, laps=[slim(q) for q in d["laps"]])
    elif d.get("kind") == "vsim_road_drive":
        d = slim(d)
    else:
        raise SystemExit(f"{f}: drive_road.py 나 learn_road.py 가 쓴 json 이 아니다")
    out = HERE / "demo" / f"{f.stem}.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text("window.ROAD_BOOT=" + js(boot_payload(Track.load(str(ROOT / "maps" / d["map"])), d)) + ";\n", encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB   ->  viewer/road_view.html?run={f.stem}")


def green_lap(d: dict, short: bool = False) -> str:
    """영상 자막에 쓸 말: 초록 차가 달리는 바퀴. learn_road.py 는 도로 안에서 가장 빨랐던 바퀴가 마지막 바퀴가 아니면
    그 바퀴를 '최종 ...' 으로 끝에 한 번 더 싣고, 그 번호를 best 에 적는다."""
    n = sum(not q["label"].startswith("최종") for q in d["laps"]) - 1          # 학습 횟수
    how = " + BO" if any("bo" in q for q in d["laps"]) else ""
    if short:
        return f"after learning{how}"
    if not d["laps"][-1]["label"].startswith("최종"):
        return f"after {n} learning updates{how}"
    k = d["best"]
    return f"fastest lap, after {k} of {n} learning updates{how}" if k else f"fastest lap was the first one ({n} learning updates{how})"


def media() -> None:
    """기본 도로의 주행 기록 -> road_view.html -> demo/*.js -> docs/media/ 의 영상과 그림."""
    for name, *_ in ROADS:
        for model in ("real", "theory"):
            if not (ROOT / "runs" / f"road_{name}_{model}.json").exists():
                subprocess.run([sys.executable, "drive_road.py", f"maps/{name}", "--model", model, "--no-open"], cwd=ROOT, check=True)
    bundle()
    laps = {}
    for road_name in DEMOS:
        f = ROOT / "runs" / "learning" / f"{road_name}_bo_0" / "runs" / f"learn_{road_name}_bo.json"
        if not f.exists():
            print(f"없음: {f}\n  python -m vsim.experiments.learning 을 먼저 돌린다. 이 데모는 건너뛴다.")
            continue
        demo(str(f))
        laps[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    node = shutil.which("node")
    for out, page, args, short in MEDIA:
        run = page.partition("?run=")[2]
        if run and run not in laps:
            continue
        cap = ["--caption", "<i style='background:#b3401f'></i>before learning|<i style='background:#66703f'></i>"
               + green_lap(laps[run], short)] if run else []
        cmd = ["node", "viewer/record.js", page, out, *args, *cap]
        (ROOT / out).parent.mkdir(parents=True, exist_ok=True)
        if node is None or subprocess.run([node, *cmd[1:]], cwd=ROOT).returncode != 0:
            print("만들지 못했다 (Node.js, playwright, ffmpeg 가 있어야 한다). 직접 돌릴 명령:\n  " + " ".join(f'"{c}"' if " " in c or "<" in c else c for c in cmd))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", nargs="+", metavar="json", help="runs/ 의 주행 json. 주면 묶지 않고 demo/ 만 쓴다")
    ap.add_argument("--media", action="store_true", help="화면, 데모, README 의 영상과 그림을 모두 다시 만든다")
    a = ap.parse_args()
    if a.media:
        media()
    elif a.demo:
        for f in a.demo:
            demo(f)
    else:
        bundle()


if __name__ == "__main__":
    main()
