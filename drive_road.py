"""맵 하나를 궤도 차량으로 한 바퀴 달리고, 도는 모습을 3D 로 연다.

    python drive_road.py maps/tracked_hill12                흙을 정확히 아는 모델로 계획하고 제어
    python drive_road.py maps/tracked_hill12 --model theory 흙을 잘못 안 모델(theory)로 계획하고 제어
    python drive_road.py ~/Downloads/my_road.zip            도로 만들기 화면에서 받은 zip 을 maps/my_road 에 풀고 달린다

맵은 폴더(maps/my_road), 이름(my_road), 받은 zip 가운데 아무것으로나 줄 수 있다. 경사는 road3d.txt 의 grade 열을 그대로 쓴다.
궤도 차량 모델에는 뱅크 항이 없어서 뱅크는 무시된다. 차와 흙의 값은 모두 가정값이다 (vsim/tracked/params.py).
끝나면 지금 폴더의 runs/ 에 json 과 html 을 쓰고 브라우저로 html 을 연다 (--no-open 이면 열지 않는다). 학습은 learn_road.py.
"""
import argparse
import json
import os
import re
import time
import webbrowser
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUILTIN = ("offroad_loop", "tracked_course", "tracked_hill6", "tracked_hill12")      # 저장소에 들어 있는 맵 (덮어쓰지 않는다)
_ZIP_ENTRY = re.compile(r"maps/([A-Za-z0-9_-]+)/(Traj/[A-Za-z0-9_.-]+\.txt|meta\.yaml|road_edit\.json)")


def _is_map(d: Path) -> bool:
    return (d / "Traj" / "centerline.txt").is_file()


def map_names():
    """지금 쓸 수 있는 맵 이름 (저장소의 maps/ 와 지금 폴더의 maps/)."""
    return sorted({d.name for root in (HERE / "maps", Path("maps")) if root.is_dir() for d in root.iterdir() if _is_map(d)})


def _install(files, src) -> Path:
    """files {'maps/<이름>/Traj/centerline.txt': 내용을 돌려주는 함수, ...} 를 저장소의 maps/<이름>/ 에 쓴다. 반환: 맵 폴더.

    맵 파일이 아닌 것(예전 화면이 함께 넣던 스크립트 등)은 쓰지 않는다. 기본 맵과 이름이 같으면 멈춘다."""
    files = {n: f for n, f in files.items() if _ZIP_ENTRY.fullmatch(n)}
    names = sorted({_ZIP_ENTRY.fullmatch(n).group(1) for n in files})
    if len(names) != 1 or f"maps/{names[0]}/Traj/centerline.txt" not in files:
        raise SystemExit(f"{src} 은 도로 만들기 화면에서 받은 맵이 아니다 (그 안에 maps/<이름>/Traj/centerline.txt 가 하나 있어야 한다).")
    name = names[0]
    if name in BUILTIN:
        raise SystemExit(f"'{name}' 은 기본 맵의 이름이라 덮어쓰지 않는다. 도로 만들기 화면에서 맵 이름을 바꿔 다시 받는다.")
    dest = HERE / "maps" / name
    had = dest.exists()
    for n, read in files.items():
        out = HERE / n
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(read())
    print(f"{src} 을 maps/{name} 에 {'덮어썼다' if had else '풀었다'}. 다음부터는 maps/{name} 으로 부른다.")
    return dest


def import_zip(zpath: Path) -> Path:
    """도로 만들기 화면에서 받은 zip 을 풀지 않고 그대로 받아 저장소의 maps/<이름>/ 에 넣는다.

    같은 이름으로 여러 번 받으면 브라우저가 'my_road (1).zip' 처럼 번호를 붙인다. 그 가운데 가장 나중에 받은 것을 쓴다."""
    stem = re.sub(r" \(\d+\)$", "", zpath.stem)
    same = [f for f in zpath.parent.glob("*.zip") if re.fullmatch(re.escape(stem) + r"( \(\d+\))?", f.stem)] if zpath.parent.is_dir() else []
    if not same:
        raise SystemExit(f"zip 파일이 없다: {zpath}\n브라우저가 다른 폴더에 받았다면 그 경로를 넣는다. 탐색기에서 파일을 이 창에 끌어다 놓으면 경로가 입력된다.")
    newest = max(same, key=lambda f: f.stat().st_mtime)
    if newest != zpath:
        print(f"같은 이름으로 더 나중에 받은 {newest.name} 을 쓴다.")
    when = time.strftime("%H:%M", time.localtime(newest.stat().st_mtime))
    try:
        with zipfile.ZipFile(newest) as z:
            return _install({n: (lambda n=n: z.read(n)) for n in z.namelist()}, f"{newest.name} ({when} 에 받은 것)")
    except zipfile.BadZipFile:
        raise SystemExit(f"zip 파일을 열 수 없다: {newest}")


def resolve_map(arg: str) -> Path:
    """명령줄의 맵 인자 -> 맵 폴더. 맵 폴더, 맵 이름, 받은 zip, 그 zip 을 푼 폴더를 받는다. ~ 와 %USERPROFILE% 는 여기서 풀어 준다."""
    p = Path(os.path.expandvars(os.path.expanduser(str(arg).strip().strip('"'))))
    if p.suffix.lower() == ".zip":
        return import_zip(p)
    if (p / "maps").is_dir() and p.resolve() != HERE:              # zip 을 '압축 풀기'로 푼 폴더 (그 안에 maps/<이름>/)
        return _install({f.relative_to(p).as_posix(): f.read_bytes for f in (p / "maps").rglob("*") if f.is_file()}, f"폴더 {p}")
    for d in (p, HERE / p, HERE / "maps" / p.name):
        if _is_map(d):
            return d.resolve()
    have = ", ".join(map_names()) or "없음"
    raise SystemExit(f"맵을 찾지 못했다: {arg}\n  지금 있는 맵: {have}\n  명령의 이름은 도로 만들기 화면의 '맵 이름'과 같아야 한다 (예: python drive_road.py maps/my_road).\n"
                     f"  화면에서 받은 zip 은 풀지 않고 그대로 넣으면 된다 (예: python drive_road.py ~/Downloads/my_road.zip).")


def map_arg(tr_dir: Path) -> str:
    """이 맵을 다시 부를 때 명령에 적는 말: 저장소의 maps/ 안이면 maps/<이름>, 아니면 폴더 경로."""
    d = Path(tr_dir).resolve()
    return f"maps/{d.name}" if d.parent == HERE / "maps" else f'"{d}"'


def load_scene(map_dir):
    """맵 -> (트랙, Scene). 실제 흙은 항상 real 이고 숨은 효과(오른쪽 궤도 마모 등)가 있다."""
    from vsim.track.track import Track
    from vsim.tracked.offroad import Hidden, OffroadPlant, Scene
    from vsim.tracked.params import tracked_medium
    d = resolve_map(map_dir)
    tr, p = Track.load(str(d)), tracked_medium()
    tr.call = map_arg(d)                                           # 안내 문구에 쓰는, 이 맵을 다시 부르는 말
    print(f"{tr.name}: 길이 {tr.length:.1f} m, 최대 경사 {100 * np.max(np.abs(np.tan(tr._grade))):.1f} %, "
          f"최소 폭 {2 * tr.half_width_min:.1f} m, 최소 반지름 {1 / max(np.max(np.abs(tr.kappa_grid)), 1e-9):.1f} m")
    return tr, Scene(tr, p, tr.grade, OffroadPlant(p, "real", tr.grade, Hidden()))


def make_plan(scene, mdl, lim):
    """최소 시간 계획. 출발 추정이 나빠 실패하면 평지부터 풀고 경사를 조금씩 올린다."""
    from vsim.plan.tracked_mintime import plan_tracked
    pl = plan_tracked(scene, mdl, lim)
    if pl.ok:
        return pl
    W, grade = None, scene.grade
    for k in (0.0, 0.25, 0.5, 0.75, 1.0):
        sc = replace(scene, grade=lambda s, k=k: np.arctan(k * np.tan(grade(s))))
        pl = plan_tracked(sc, mdl, lim, W0=W)
        if not pl.ok:
            print(f"경사를 {100 * k:.0f} %만 넣은 문제에서 멈췄다.")
            break
        W = pl.W
    return pl


class Recorder:
    """제어기를 그대로 부르면서 매 주기의 예측 구간(호라이즌) x_pred 의 (s, ey, epsi) 를 적어 둔다."""

    def __init__(self, ctrl):
        self.ctrl, self.N, self.dt, self.pred = ctrl, ctrl.N, ctrl.dt, []

    def reset(self):
        self.ctrl.reset()
        self.pred = []

    def compute(self, x0, ref, u_prev):
        u, info = self.ctrl.compute(x0, ref, u_prev)
        self.pred.append(np.array(info["x_pred"])[:, :3])
        return u, info


EDGE_BUFFER = 0.1          # 제어기가 차체 옆면과 도로 가장자리 사이에 남기려는 거리 [m]


def run_lap(scene, mdl, pl, edge_buffer=EDGE_BUFFER, plan_start=True):
    """한 바퀴. 결과의 pred (주기 수, N+1, 3) 는 그 순간 제어기가 예측한 앞으로 N dt 초의 (s, ey, epsi).
    제어기는 예측 단계마다 그 자리의 도로 폭을 안다 (edge_buffer=None 이면 가장 좁은 폭 하나만 아는 이전 방식)."""
    from vsim.plan.tracked_mintime import to_reference
    from vsim.tracked.offroad import drive, make_controller
    rec = Recorder(make_controller(scene, mdl, local_width=edge_buffer is not None))
    W = getattr(pl, "W", None) if plan_start else None                           # 최소 시간 계획이면 출발선의 (vy, r, uL, uR) 도 계획대로
    r = drive(scene, to_reference(scene, pl), rec, t_max=3.0 * pl.lap_time + 20.0, edge_buffer=edge_buffer,
              start=None if W is None else W[0, 3:7])
    r.pred, r.pred_dt = np.array(rec.pred)[:len(r.log["t"])], rec.dt
    return r


def lap_text(m):
    s = f"완주 {m['lap_time']:.1f} s" if m["status"] == "completed" else \
        ("도로를 벗어나 중단" if m["status"] == "off track" else "시간 초과")
    return f"{s}, 계획에서 최대 {m['dev_max']:.2f} m 벗어남, 가장자리 여유 최소 {m['edge_margin_min']:.2f} m"


def record(tr, model, pl, r, label):
    """화면이 읽는 주행 기록 한 개."""
    num = lambda v: v if isinstance(v, str) else (float(v) if np.isfinite(v) else None)  # noqa: E731
    return dict(kind="vsim_road_drive", map=tr.name, model=model, label=label, length=tr.length, plan_time=pl.lap_time,
                metrics={k: num(v) for k, v in r.metrics.items()},
                plan=dict(s=[round(float(v), 2) for v in pl.s], ey=[round(float(v), 2) for v in pl.col("ey")],
                          vx=[round(float(v), 2) for v in pl.col("vx")]),
                horizon=dict(dt=r.pred_dt, s=np.round(r.pred[:, :, 0], 2).tolist(), ey=np.round(r.pred[:, :, 1], 2).tolist(),
                             ep_end=np.round(r.pred[:, -1, 2], 3).tolist()),
                log={k: [round(float(v), 3) for v in r.log[k]] for k in ("t", "s", "ey", "epsi", "vx", "uL", "uR")})


def boot_payload(tr, data):
    """3D 화면이 읽는 꾸러미: 도로 모양(1 m 쯤 간격)과 주행 기록."""
    n = int(np.clip(round(tr.length), 200, 1000))
    s = np.arange(n) * tr.length / n
    xy, r = tr.xy(s), lambda a, k=4: [round(float(v), k) for v in a]
    road = dict(L=tr.length, x=r(xy[:, 0], 6), y=r(xy[:, 1], 6), z=r(tr.z(s)), bank=r(tr.bank(s), 5), hw=r(tr.half_width(s)))
    return dict(name=tr.name, road=road, data=data)


def save_and_show(tr, data, stem, show=True):
    """runs/<stem>.json 과, 도로와 주행을 넣은 runs/<stem>.html 을 쓴다."""
    os.makedirs("runs", exist_ok=True)
    out = Path("runs") / f"{stem}.json"
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("저장:", out)
    page = HERE / "viewer" / "road_view.html"
    if not page.exists():
        print("viewer/road_view.html 이 없어 3D 화면은 만들지 못했다. 위 json 을 도로 만들기 화면의 '불러오기'에 넣으면 보인다.")
        return
    boot = json.dumps(boot_payload(tr, data), ensure_ascii=False).replace("<", "\\u003c")
    html = page.read_text(encoding="utf-8").replace("<!--BOOT-->", f"<script>window.ROAD_BOOT={boot}</script>", 1)
    view = out.with_suffix(".html")
    view.write_text(html, encoding="utf-8")
    print("3D 화면:", view.resolve(), "(탐색기에서 더블클릭해도 열린다)")
    if show:
        webbrowser.open(view.resolve().as_uri())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir", metavar="맵", help="맵 폴더(maps/my_road), 맵 이름(my_road), 또는 도로 만들기 화면에서 받은 zip")
    ap.add_argument("--model", choices=("real", "theory"), default="real", help="계획과 제어가 믿는 흙 (실제 흙은 항상 real)")
    ap.add_argument("--vmax", type=float, default=6.0, help="계획 최고 속도 [m/s]")
    ap.add_argument("--eta", type=float, default=0.8, help="계획이 써도 되는 추진력 비율 (0~1)")
    ap.add_argument("--no-open", action="store_true", help="끝나고 브라우저를 열지 않는다")
    a = ap.parse_args(argv)

    from vsim.plan.tracked_mintime import TrackedPlanLimits
    from vsim.tracked.offroad import Hidden, LearnedModel
    from vsim.tracked.params import SOILS
    tr, scene = load_scene(a.map_dir)
    mdl = LearnedModel(SOILS[a.model], None, a.model, Hidden().wear_R if a.model == "real" else 0.0)
    pl = make_plan(scene, mdl, TrackedPlanLimits(v_max=a.vmax, eta=a.eta))
    print(f"계획: {pl.status}, 한 바퀴 {pl.lap_time:.1f} s")
    if not pl.ok:
        print("계획을 찾지 못했다. 달릴 수 없는 도로이거나 풀이가 실패한 것이다. 급커브에 걸린 오르막을 낮추거나 커브를 넓혀 본다.")
        return 1
    r = run_lap(scene, mdl, pl)
    print("주행:", lap_text(r.metrics))
    label = "흙을 정확히 알 때" if a.model == "real" else "흙을 잘못 알 때"
    save_and_show(tr, record(tr, a.model, pl, r, label), f"road_{tr.name}_{a.model}", not a.no_open)
    print(f"다음: python learn_road.py {tr.call}          학습 5번 (끝에 --bo 를 붙이면 베이지안 최적화로 계획을 고른다)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
