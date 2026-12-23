"""도로 만들기 화면에서 받은 맵(또는 maps/ 의 아무 맵)을 궤도 차량으로 한 바퀴 달리고, 도는 모습을 3D 로 연다.

    python drive_road.py maps/my_road                  흙을 정확히 아는 모델로 계획하고 제어
    python drive_road.py maps/my_road --model theory   흙을 잘못 안 모델(theory)로 계획하고 제어

저장소 폴더(vsim 이 있는 곳)에서 실행한다. 경사는 road3d.txt 의 grade 열을 그대로 쓴다.
궤도 차량 모델에는 뱅크 항이 없어서 뱅크는 무시된다. 차와 흙의 값은 모두 가정값이다 (vsim/tracked/params.py).
끝나면 runs/ 에 json 과 html 을 쓰고 브라우저로 html 을 연다 (--no-open 이면 열지 않는다). 학습은 learn_road.py.
"""
import argparse
import json
import os
import webbrowser
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_scene(map_dir):
    """맵 -> (트랙, Scene). 실제 흙은 항상 real 이고 숨은 효과(오른쪽 궤도 마모 등)가 있다."""
    from vsim.track.track import Track
    from vsim.tracked.offroad import Hidden, OffroadPlant, Scene
    from vsim.tracked.params import tracked_medium
    tr, p = Track.load(map_dir), tracked_medium()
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


def run_lap(scene, mdl, pl):
    """한 바퀴. 결과의 pred (주기 수, N+1, 3) 는 그 순간 제어기가 예측한 앞으로 N dt 초의 (s, ey, epsi)."""
    from vsim.plan.tracked_mintime import to_reference
    from vsim.tracked.offroad import drive, make_controller
    rec = Recorder(make_controller(scene, mdl))
    r = drive(scene, to_reference(scene, pl), rec, t_max=3.0 * pl.lap_time + 20.0)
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
                plan=dict(s=[round(float(v), 2) for v in pl.s], ey=[round(float(v), 2) for v in pl.col("ey")]),
                horizon=dict(dt=r.pred_dt, s=np.round(r.pred[:, :, 0], 2).tolist(), ey=np.round(r.pred[:, :, 1], 2).tolist(),
                             ep_end=np.round(r.pred[:, -1, 2], 3).tolist()),
                log={k: [round(float(v), 3) for v in r.log[k]] for k in ("t", "s", "ey", "epsi", "vx", "uL", "uR")})


def save_and_show(tr, data, stem, show=True):
    """runs/<stem>.json 과, 도로와 주행을 넣은 runs/<stem>.html 을 쓴다."""
    os.makedirs("runs", exist_ok=True)
    out = Path("runs") / f"{stem}.json"
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print("저장:", out)
    page = HERE / "viewer" / "road_view.html"
    if not page.exists():
        print("road_view.html 이 없어 3D 화면은 만들지 못했다. 위 json 을 도로 만들기 화면의 '불러오기'에 넣으면 보인다.")
        return
    n = int(np.clip(round(tr.length), 200, 1000))
    s = np.arange(n) * tr.length / n
    xy, r = tr.xy(s), lambda a, k=4: [round(float(v), k) for v in a]
    road = dict(L=tr.length, x=r(xy[:, 0], 6), y=r(xy[:, 1], 6), z=r(tr.z(s)), bank=r(tr.bank(s), 5), hw=r(tr.half_width(s)))
    boot = json.dumps(dict(name=tr.name, road=road, data=data), ensure_ascii=False).replace("<", "\\u003c")
    html = page.read_text(encoding="utf-8").replace("<!--BOOT-->", f"<script>window.ROAD_BOOT={boot}</script>", 1)
    view = out.with_suffix(".html")
    view.write_text(html, encoding="utf-8")
    print("3D 화면:", view, "(더블클릭해도 열린다)")
    if show:
        webbrowser.open(view.resolve().as_uri())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir")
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
