"""내 도로에서 달리며 배운다: 흙을 잘못 안 채로 한 바퀴 -> 그 자료로 흙과 궤도 마모 추정 -> 고친 모델로 다시 계획하고 주행.

    python learn_road.py maps/my_road              6 바퀴 (학습 전 1, 학습 5번)
    python learn_road.py maps/my_road --laps 4     바퀴 수 바꾸기
    python learn_road.py maps/my_road --bo         배운 모델로 가상 주행을 70번씩 해 보고 계획을 고른다 (베이지안 최적화, bo_road.py)
    python learn_road.py maps/my_road --gp         추정으로 설명되지 않는 오차를 GP 로도 배운다 (검증을 통과한 항만 쓴다)

첫 바퀴의 모델은 'theory' 흙, 실제 차가 달리는 흙은 'real' 이다. 학습에는 정답(real 의 값)을 쓰지 않고 측정한
속도만 쓴다 (측정 잡음을 넣는다). 학습 뒤에도 가장자리를 넘으면 다음 계획의 여유(옆 거리, 추진력)를 늘린다. 도로를 벗어나 중단된 바퀴의 자료도 그때까지의 것을 쓴다.
끝나면 학습 전후의 차가 함께 달리는 3D 화면이 열린다. 차와 흙의 값은 모두 가정값이다.
저장소 폴더(vsim 이 있는 곳)에서 실행한다.
"""
import argparse
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from dataclasses import replace

import numpy as np

from drive_road import lap_text, load_scene, make_plan, record, run_lap, save_and_show


def f_max(p, soil):
    """평지에서 궤도 한 줄이 낼 수 있는 최대 추진력 [kN]. 자료로는 c 와 phi 를 따로 못 가르고 이 값만 보인다."""
    return 1e-3 * (p.A * soil.c + p.W_track * np.tan(soil.phi))


def show_values(p, soil, wear):
    return dict(F_max=f_max(p, soil), mu_t=soil.mu_t, K=soil.K, f_r=soil.f_r, wear=wear)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir", metavar="맵", help="맵 폴더(maps/my_road), 맵 이름(my_road), 또는 도로 만들기 화면에서 받은 zip")
    ap.add_argument("--laps", type=int, default=6, help="전체 바퀴 수 (첫 바퀴는 학습 전)")
    ap.add_argument("--bo", nargs="?", type=int, const=70, default=0, metavar="횟수",
                    help="계획을 베이지안 최적화로 고른다. 횟수 = 학습 한 번마다 해 볼 가상 주행 수 (기본 70, 그중 20번은 고르게 뿌림)")
    ap.add_argument("--gp", action="store_true", help="남은 오차를 GP 로도 배운다")
    ap.add_argument("--vmax", type=float, default=6.0, help="계획 최고 속도 [m/s]")
    ap.add_argument("--eta", type=float, default=0.8, help="계획이 써도 되는 추진력 비율 (0~1)")
    ap.add_argument("--seed", type=int, default=0, help="측정 잡음의 난수")
    ap.add_argument("--no-open", action="store_true", help="끝나고 브라우저를 열지 않는다")
    a = ap.parse_args(argv)

    from vsim.plan.tracked_mintime import TrackedPlanLimits
    from vsim.tracked.offroad import Hidden, LearnedModel, Steps, fit_gated_gp, identify, one_step_rmse
    from vsim.tracked.params import SOILS
    tr, scene = load_scene(a.map_dir)
    print(f"베이지안 최적화(BO)로 계획을 고른다: 학습마다 가상 주행 {a.bo}번" if a.bo else
          f"BO 없이 학습한다. BO 로 계획을 고르려면 끝에 --bo 를 붙인다: python learn_road.py {tr.call} --bo")
    p, lim = scene.params, TrackedPlanLimits(v_max=a.vmax, eta=a.eta)
    mdl = LearnedModel(SOILS["theory"], None, "theory", 0.0)
    values = [dict(show_values(p, mdl.soil, 0.0), name="학습 전")]
    laps, data, picked, need = [], [], None, 0.2                 # need: BO 가 가상 주행에서 요구하는 가장자리 여유 [m]
    margin_max = max(lim.margin, tr.half_width_min - 0.5 * p.body_width - 0.3)
    for k in range(max(2, a.laps)):
        label = "학습 전" if k == 0 else f"학습 {k}번 후"
        pl = make_plan(scene, mdl, lim)
        if not pl.ok:
            print(f"[{label}] 계획을 찾지 못했다 ({pl.status}).")
            if not laps:
                print("급커브에 걸린 오르막을 낮추거나 커브를 넓혀 본다.")
                return 1
            break
        bo = None
        if a.bo and k > 0:
            from bo_road import choose_plan
            print(f"[{label}] 가상 주행 {a.bo}번으로 계획을 고르는 중 ...", flush=True)
            n0 = min(20, max(2, a.bo // 2))
            pl, bo = choose_plan(scene, mdl, pl, lim, picked, n_init=n0, n_trials=a.bo - n0, seed=a.seed + k, need=need)
            picked = pl
            print(f"    점수 {bo['first']:.2f} (최소 시간 계획) -> {bo['best']:.2f} ({bo['best_at']}번째 후보), {bo['wall_s']:.0f} 초 걸림")
        r = run_lap(scene, mdl, pl)
        print(f"[{label}] 계획 {pl.lap_time:.1f} s -> {lap_text(r.metrics)}")
        laps.append(record(tr, mdl.name, pl, r, label))
        if bo:
            laps[-1]["bo"] = bo
        if k == max(2, a.laps) - 1:
            break
        if len(r.steps) < 20:
            print("주행이 너무 짧아 배울 자료가 없다.")
            break
        m = r.metrics
        if k > 0 and (m["status"] != "completed" or m["edge_margin_min"] < 0.0):
            # 흙을 배운 뒤에도 가장자리를 넘었다: 모델에 없는 효과가 남아 있다는 뜻이므로 다음 계획의 여유를 늘린다
            if a.bo:                                              # BO 는 점수가 요구하는 여유만 올린다
                need = min(need + 0.2, margin_max)
                print(f"    가장자리를 넘어서 다음 가상 주행에서 요구하는 여유를 {need:.1f} m 로 늘린다")
            else:
                lim = replace(lim, margin=min(lim.margin + 0.4, margin_max), eta=lim.eta - 0.05)
                print(f"    가장자리를 넘어서 다음 계획의 여유를 늘린다: 옆 여유 {lim.margin:.1f} m, 추진력 {100 * lim.eta:.0f} %까지")
        data.append(r.steps.noisy(seed=a.seed + k))
        st = Steps.concat(data)                                  # 지금까지 달린 자료 전부
        before = one_step_rmse(st, p, mdl)
        soil, wear = identify(st, p, SOILS["theory"])
        gp, note = None, ""
        if a.gp:
            gp, info = fit_gated_gp(st, p, soil, wear)
            note = ", GP 를 쓴 항: " + (", ".join(n for n, q in zip(("vx", "vy", "r"), info["keep"]) if q) or "없음 (검증 통과 못 함)")
        mdl = LearnedModel(soil, gp, f"learned{k + 1}", wear)
        after = one_step_rmse(st, p, mdl)
        v = dict(show_values(p, soil, wear), name=f"학습 {k + 1}번 후")
        values.append(v)
        print(f"    자료 {len(st)}줄로 추정: 최대 추진력 {v['F_max']:.1f} kN, 마모 {100 * wear:.1f} %, "
              f"0.1초 뒤 속도 예측 오차 {before[0]:.3f} -> {after[0]:.3f} m/s{note}")
    truth = dict(show_values(p, SOILS["real"], Hidden().wear_R), name="실제 (정답)")
    print(f"    정답: 최대 추진력 {truth['F_max']:.1f} kN, 마모 {100 * truth['wear']:.1f} % (학습에는 쓰지 않음)")
    out = dict(kind="vsim_road_learn", map=tr.name, length=tr.length, laps=laps, values=values + [truth])
    stem = f"learn_{tr.name}" + ("_bo" if a.bo else "")
    if a.bo:
        from bo_road import save_png
        os.makedirs("runs", exist_ok=True)
        save_png(out, f"runs/{stem}.png")
        print(f"수렴 그림: runs/{stem}.png")
    save_and_show(tr, out, stem, not a.no_open)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
