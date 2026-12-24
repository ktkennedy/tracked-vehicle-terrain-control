"""내 도로에서 달리며 배운다: 흙을 잘못 안 채로 한 바퀴 -> 그 자료로 흙과 궤도 마모 추정 -> 고친 모델로 다시 계획하고 주행.

    python learn_road.py maps/my_road              6 바퀴 (학습 전 1, 학습 5번)
    python learn_road.py maps/my_road --laps 4     바퀴 수 바꾸기
    python learn_road.py maps/my_road --bo         배운 모델로 가상 주행을 70번씩 해 보고 계획을 고른다 (베이지안 최적화, bo_road.py)
    python learn_road.py maps/my_road --gp         추정으로 설명되지 않는 오차를 GP 로도 배운다 (검증을 통과한 항만 쓴다)
    python learn_road.py maps/my_road --no-tune    추진력 한도를 바퀴마다 조절하지 않는다 (--eta 그대로)
    python learn_road.py maps/my_road --old-rule   이전 방식 (비교용)
    python learn_road.py maps/my_road --fixed-plan            비교용: 계획은 처음 것 그대로, 배운 모델은 제어기에만
    python learn_road.py maps/my_road --bo --basis spline     비교용: 웨이블릿 대신 제어점 5개씩의 3차 스플라인
    python learn_road.py maps/my_road --bo --non-iterative 5  비교용: 임의 궤적 5바퀴의 자료로 한 번만 배우고 한 번만 고른다

첫 바퀴의 모델은 'theory' 흙, 실제 차가 달리는 흙은 'real' 이다. 학습에는 정답(real 의 값)을 쓰지 않고 측정한
속도만 쓴다 (측정 잡음을 넣는다). 도로를 벗어나 중단된 바퀴의 자료도 그때까지의 것을 쓴다.

흙과 마모는 대개 첫 학습에서 다 배워진다 (예측 오차가 측정 잡음 수준까지 준다). 그 뒤의 바퀴는 '계획이 추진력을 최대의 몇 %
까지 쓸지'를 찾는 데 쓴다: 한 걸음 올려 보고, 나아지지 않으면 가장 좋았던 값과의 가운데로 좁힌다. 올린 계획은 실제로 달리기
전에 배운 모델 위에서 가상으로 한 바퀴 달려 보고, 거기서 벗어나면 달리지 않는다. 도로 안에서 완주한 가장 빠른 바퀴를
남겨 두고, 마지막 바퀴가 그것이 아니면 그 계획을 '최종'으로 싣는다 (결과의 best 가 그 바퀴의 번호).
끝나면 학습 전후의 차가 함께 달리는 3D 화면이 열린다. 차와 흙의 값은 모두 가정값이다.
저장소 폴더(vsim 이 있는 곳)에서 실행한다.
"""
import argparse
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from dataclasses import replace

import numpy as np

from drive_road import EDGE_BUFFER, lap_text, load_scene, make_plan, record, run_lap, save_and_show


def f_max(p, soil):
    """평지에서 궤도 한 줄이 낼 수 있는 최대 추진력 [kN]. 자료로는 c 와 phi 를 따로 못 가르고 이 값만 보인다."""
    return 1e-3 * (p.A * soil.c + p.W_track * np.tan(soil.phi))


def show_values(p, soil, wear):
    return dict(F_max=f_max(p, soil), mu_t=soil.mu_t, K=soil.K, f_r=soil.f_r, wear=wear)


def virtual_lap(scene, mdl, pl):
    """배운 모델을 차로 놓고 계획 pl 을 한 바퀴 달려 본 결과 (drive 의 metrics). 실제 흙의 값은 쓰지 않는다."""
    from bo_road import FastMPC, ModelCar
    from vsim.plan.tracked_mintime import to_reference
    from vsim.tracked.offroad import Scene, drive
    car = Scene(scene.track, scene.params, scene.grade, ModelCar(scene.params, mdl, scene.grade))
    return drive(car, to_reference(scene, pl), FastMPC(scene, mdl, edge_buffer=EDGE_BUFFER), t_max=1.6 * pl.lap_time,
                 edge_buffer=EDGE_BUFFER, start=pl.W[0, 3:7]).metrics


def plan_with(scene, mdl, lim, a, nominal, cache):
    """이번 바퀴의 (바탕) 계획. 흙을 추정하는 기본 방식은 배운 모델로 최소 시간 문제를 다시 푼다.

    --fixed-plan: 처음 믿은 모델의 계획 그대로.
    --learn gp --bo: Nam 외처럼 처음 믿은 모델의 계획을 바탕으로 두고 그 둘레를 BO 가 찾는다.
    --learn gp (BO 없음): Su 외 2023 처럼 GP 를 최적화 전에 평가해 상수로 넣는다. 먼저 바로 앞 바퀴에서 실제로 지난
        상태에서 평가해 풀고 (자료가 있는 곳이라 믿을 만하다), 그 해의 마디에서 다시 평가해 한 번 더 푼다.
    """
    from vsim.plan.tracked_mintime import plan_tracked
    gp_mode = a.learn == "gp" and mdl.gp is not None
    if not (a.fixed_plan or gp_mode):
        return make_plan(scene, mdl, lim)
    key = (lim.eta, lim.margin, lim.v_max)
    if key not in cache:
        cache[key] = make_plan(scene, nominal, lim)
    pl = cache[key]
    if a.fixed_plan or a.bo or not pl.ok:
        return pl
    lg, L = cache["log"], scene.track.length
    o = np.argsort(lg["s"])
    feat = np.column_stack([np.interp(pl.s, lg["s"][o], lg[k][o], period=L) for k in ("vx", "vy", "r", "uL", "uR")])
    first = plan_tracked(scene, mdl, lim, W0=pl.W, d_nodes=mdl.gp.predict(feat)[0])
    if not first.ok:
        return first
    q = plan_tracked(scene, mdl, lim, W0=first.W, d_nodes=mdl.gp.predict(first.W[:, 2:7])[0])
    return q if q.ok else first


def next_eta(eta, hi, a):
    """다음에 해 볼 추진력 한도. hi: 지금까지 나아지지 않은 한도 가운데 가장 낮은 것 (없으면 eta_max 보다 큼)."""
    if hi > a.eta_max:
        return min(eta + a.eta_step, a.eta_max)
    return eta if hi - eta < 0.02 else 0.5 * (eta + hi)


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
    ap.add_argument("--goal", type=float, default=0.05,
                    help="달린 뒤 차체 옆면과 가장자리 사이에 남아 있기를 바라는 거리 [m]. 제어기가 지키는 거리(drive_road.EDGE_BUFFER)보다 "
                         "작아야 한다: 크면 제어기가 가장자리에 붙어 달린 것만으로 여유가 계속 늘어난다")
    ap.add_argument("--margin-min", type=float, default=0.2, help="계획의 옆 여유를 줄일 수 있는 한계 [m]")
    ap.add_argument("--no-tune", dest="tune", action="store_false",
                    help="추진력 한도를 바퀴마다 조절하지 않는다 (--eta 값 그대로)")
    ap.add_argument("--no-screen", dest="screen", action="store_false",
                    help="한도를 올린 계획을 달리기 전에 가상 주행으로 걸러 보지 않는다")
    ap.add_argument("--eta-step", type=float, default=0.05, help="추진력 한도를 한 번에 올려 보는 폭")
    ap.add_argument("--eta-max", type=float, default=0.95, help="추진력 한도의 상한")
    ap.add_argument("--old-rule", action="store_true",
                    help="이전 방식으로 돌린다 (비교용): 제어기가 가장 좁은 폭만 알고, 가장자리를 넘으면 여유를 늘리기만 한다")
    ap.add_argument("--fixed-plan", action="store_true",
                    help="비교용: 계획은 처음 믿은 흙으로 만든 것을 끝까지 쓰고, 배운 모델은 제어기에만 넣는다")
    ap.add_argument("--learn", choices=("soil", "gp"), default="soil",
                    help="배우는 방법. soil: 흙 값 5개와 궤도 마모를 추정 (기본). gp: 비교용. 처음 믿은 흙은 그대로 두고 남는 가속도 "
                         "d(vx, vy, r, uL, uR) 를 GP 로 배운다 (Nam 외와 같은 잔차 학습, 검증으로 거르지 않는다)")
    ap.add_argument("--basis", choices=("wavelet", "spline"), default="wavelet",
                    help="--bo 가 계획을 숫자 10개로 바꾸는 방법. spline 은 비교용 (제어점 5개씩의 주기 3차 스플라인)")
    ap.add_argument("--non-iterative", type=int, default=0, metavar="바퀴",
                    help="비교용 (--bo 와 함께): 처음 믿은 모델로 임의 궤적을 이만큼 달려 자료를 모으고, 한 번만 배우고 한 번만 계획을 골라 달린다")
    ap.add_argument("--no-open", action="store_true", help="끝나고 브라우저를 열지 않는다")
    a = ap.parse_args(argv)

    from vsim.plan.tracked_mintime import TrackedPlanLimits
    from vsim.tracked.offroad import Hidden, LearnedModel, Steps, fit_disturbance_gp, fit_gated_gp, identify, one_step_rmse
    from vsim.tracked.params import SOILS
    tr, scene = load_scene(a.map_dir)
    print(f"베이지안 최적화(BO)로 계획을 고른다: 학습마다 가상 주행 {a.bo}번" if a.bo else
          f"BO 없이 학습한다. BO 로 계획을 고르려면 끝에 --bo 를 붙인다: python learn_road.py {tr.call} --bo")
    p, lim = scene.params, TrackedPlanLimits(v_max=a.vmax, eta=a.eta)
    mdl = nominal = LearnedModel(SOILS["theory"], None, "theory", 0.0)
    if a.non_iterative:
        return non_iterative(a, tr, scene, lim, nominal)
    values = [dict(show_values(p, mdl.soil, 0.0), name="학습 전")]
    cache = {}
    laps, data, picked, need = [], [], None, 0.2                 # need: BO 가 가상 주행에서 요구하는 가장자리 여유 [m]
    margin_max = max(lim.margin, tr.half_width_min - 0.5 * p.body_width - 0.3)
    ref, hi = None, a.eta_max + 1.0                             # ref: 배운 모델로 달린 가장 좋은 바퀴의 (시간, 한계)
    best, n_laps = None, max(2, a.laps)                          # best: 지금까지 도로 안에서 가장 빨랐던 바퀴의 번호
    for k in range(n_laps):
        label = "학습 전" if k == 0 else f"학습 {k}번 후"
        pl = plan_with(scene, mdl, lim, a, nominal, cache)
        if not pl.ok:
            print(f"[{label}] 계획을 찾지 못했다 ({pl.status}).")
            if not laps:
                print("급커브에 걸린 오르막을 낮추거나 커브를 넓혀 본다.")
                return 1
            if a.old_rule or lim.margin <= a.margin_min:
                break
            lim = replace(lim, margin=max(a.margin_min, lim.margin - 0.2))     # 여유가 커서 길이 없어진 것일 수 있다
            print(f"    옆 여유를 {lim.margin:.2f} m 로 줄여 다시 계획한다")
            pl = plan_with(scene, mdl, lim, a, nominal, cache)
            if not pl.ok:
                break
        # 한도를 올린 계획은 실제로 달리기 전에 배운 모델 위에서 한 바퀴 달려 본다. 거기서 벗어나면 달리지 않고 걸음을 줄인다
        while a.screen and not a.old_rule and not a.bo and not a.fixed_plan and ref is not None and lim.eta > ref[1].eta + 1e-9:
            v = virtual_lap(scene, mdl, pl)
            if v["status"] == "completed" and v["edge_margin_min"] >= a.goal:
                break
            hi = min(hi, lim.eta)
            eta = next_eta(ref[1].eta, hi, a)
            print(f"    추진력 {100 * lim.eta:.1f} % 계획은 가상 주행에서 " + ("도로를 벗어났다" if v["status"] != "completed" else
                  f"가장자리 여유가 {v['edge_margin_min']:.2f} m 였다") + f": 달리지 않고 {100 * eta:.1f} % 로 다시 계획한다")
            lim = replace(ref[1], eta=eta)
            pl = make_plan(scene, mdl, lim)
            if not pl.ok:
                lim = ref[1]
                pl = make_plan(scene, mdl, lim)
                break
        if not pl.ok:
            print(f"[{label}] 계획을 찾지 못했다 ({pl.status}).")
            break
        bo = None
        if a.bo and k > 0:
            from bo_road import choose_plan
            print(f"[{label}] 가상 주행 {a.bo}번으로 계획을 고르는 중 ...", flush=True)
            n0 = min(20, max(2, a.bo // 2))
            pl, bo = choose_plan(scene, mdl, pl, lim, picked, n_init=n0, n_trials=a.bo - n0, seed=a.seed + k, need=need, basis=a.basis,
                                  edge_buffer=None if a.old_rule else EDGE_BUFFER)
            picked = pl
            print(f"    점수 {bo['first']:.2f} (최소 시간 계획) -> {bo['best']:.2f} ({bo['best_at']}번째 후보), {bo['wall_s']:.0f} 초 걸림")
        r = run_lap(scene, mdl, pl, None if a.old_rule else EDGE_BUFFER, not a.old_rule)
        print(f"[{label}] 계획 {pl.lap_time:.1f} s -> {lap_text(r.metrics)}", flush=True)
        laps.append(record(tr, mdl.name, pl, r, label))
        if bo:
            laps[-1]["bo"] = bo
        m = r.metrics
        safe = m["status"] == "completed" and m["edge_margin_min"] >= 0.0
        if safe and (best is None or m["lap_time"] < laps[best]["metrics"]["lap_time"]):
            best = k
        if k == n_laps - 1:
            break
        if len(r.steps) < 20:
            print("주행이 너무 짧아 배울 자료가 없다.")
            break
        if a.old_rule:
            if k > 0 and not safe:
                # 이전 규칙: 가장자리를 넘을 때마다 여유를 늘리기만 하고 되돌리지 않는다
                if a.bo:
                    need = min(need + 0.2, margin_max)
                    print(f"    가장자리를 넘어서 다음 가상 주행에서 요구하는 여유를 {need:.1f} m 로 늘린다")
                else:
                    lim = replace(lim, margin=min(lim.margin + 0.4, margin_max), eta=lim.eta - 0.05)
                    print(f"    가장자리를 넘어서 다음 계획의 여유를 늘린다: 옆 여유 {lim.margin:.1f} m, 추진력 {100 * lim.eta:.0f} %까지")
        elif k > 0 and not a.fixed_plan:
            # 흙을 배운 뒤의 바퀴만 본다 (학습 전 바퀴가 벗어난 것은 흙을 잘못 알아서다). 추진력 한도(eta)를 낮추는 일은 없다:
            # 낮추면 오르막 선회에서 계획 속도가 무너지고 더 못 따라간다 (비포장 순환로에서 70 % 로 낮추자 도로를 벗어났다)
            short = a.goal - m["edge_margin_min"]
            short = 0.0 if abs(short) < 0.05 else short           # 이만한 차이는 바퀴마다 생긴다
            if a.bo:
                new = float(np.clip(need + (short if short > 0 else 0.5 * short), a.margin_min, margin_max))
                if abs(new - need) > 0.02:
                    print(f"    잰 가장자리 여유 {m['edge_margin_min']:.2f} m (목표 {a.goal:.2f} m): 가상 주행에서 요구하는 여유 {need:.2f} -> {new:.2f} m")
                need = new
            else:
                # 배운 모델로 달린 바퀴 가운데 가장 좋았던 것(ref)을 기준으로 추진력 한도를 한 걸음씩 올려 본다.
                # 나아지지 않은 한도는 위쪽 끝(hi)으로 적어 두고, 그 뒤로는 기준과 hi 의 가운데를 해 본다 (1차원 탐색)
                if safe and (ref is None or m["lap_time"] < ref[0]):
                    ref = (m["lap_time"], lim)
                elif ref is not None and lim.eta > ref[1].eta:
                    hi = min(hi, lim.eta)
                if ref is None:                                   # 아직 도로 안에서 완주한 적이 없다: 옆 여유부터 맞춘다
                    new = float(np.clip(lim.margin + max(short, 0.0), a.margin_min, margin_max))
                    print(f"    잰 가장자리 여유 {m['edge_margin_min']:.2f} m: 다음 계획의 옆 여유 {lim.margin:.2f} -> {new:.2f} m")
                    lim = replace(lim, margin=new)
                else:
                    eta = next_eta(ref[1].eta, hi, a) if a.tune and not a.fixed_plan else ref[1].eta
                    if abs(eta - lim.eta) > 1e-9 or lim.margin != ref[1].margin:
                        print(f"    다음 계획: 추진력 {100 * eta:.1f} %까지 (지금까지 가장 좋았던 것은 {100 * ref[1].eta:.1f} %, {ref[0]:.1f} s)")
                    lim = replace(ref[1], eta=eta)
        cache["log"] = r.log
        data.append(r.steps.noisy(seed=a.seed + k))
        st = Steps.concat(data)                                  # 지금까지 달린 자료 전부
        before = one_step_rmse(st, p, mdl)
        gp, note = None, ""
        if a.learn == "gp":
            soil, wear = SOILS["theory"], 0.0
            gp = fit_disturbance_gp(st, p, soil, wear, n_inducing=80, seed=a.seed)
            note = ", GP 잔차 (흙 값은 처음 그대로)"
        else:
            soil, wear = identify(st, p, SOILS["theory"])
        if a.gp and a.learn == "soil":
            gp, info = fit_gated_gp(st, p, soil, wear)
            note = ", GP 를 쓴 항: " + (", ".join(n for n, q in zip(("vx", "vy", "r"), info["keep"]) if q) or "없음 (검증 통과 못 함)")
        mdl = LearnedModel(soil, gp, f"learned{k + 1}", wear)
        after = one_step_rmse(st, p, mdl)
        v = dict(show_values(p, soil, wear), name=f"학습 {k + 1}번 후")
        values.append(v)
        print(f"    자료 {len(st)}줄로 추정: 최대 추진력 {v['F_max']:.1f} kN, 마모 {100 * wear:.1f} %, "
              f"0.1초 뒤 속도 예측 오차 {before[0]:.3f} -> {after[0]:.3f} m/s{note}")
        if k > 0 and after[0] > 0.97 * before[0]:
            print("    예측 오차가 더 줄지 않는다: 모델은 다 배웠고, 남은 바퀴는 계획과 여유를 고르는 데 쓰인다")
    best_k = None if best is None else best
    if best is None:
        print("    도로 안에서 완주한 바퀴가 없다.")
    else:
        q = laps[best]
        print(f"    가장 좋았던 바퀴: {q['label']}, {q['metrics']['lap_time']:.1f} s (도로 안에서 완주한 바퀴 가운데 가장 빠름)")
        if best != len(laps) - 1 and not a.old_rule:
            # 다음에 달릴 때 쓸 것은 마지막 계획이 아니라 가장 좋았던 계획이다. 같은 계획과 모델이면 같은 주행이라 기록을 다시 싣는다
            laps.append(dict(q, label=f"최종 ({q['label']}의 계획)"))
    truth = dict(show_values(p, SOILS["real"], Hidden().wear_R), name="실제 (정답)")
    print(f"    정답: 최대 추진력 {truth['F_max']:.1f} kN, 마모 {100 * truth['wear']:.1f} % (학습에는 쓰지 않음)")
    out = dict(kind="vsim_road_learn", map=tr.name, length=tr.length, laps=laps, values=values + [truth], best=best_k)
    return finish(a, tr, out)


def non_iterative(a, tr, scene, lim, nominal):
    """비교용 (Nam 외의 ablation 2): 임의 궤적으로 자료를 먼저 모으고, 한 번만 배우고, 한 번만 BO 로 계획을 골라 달린다.

    임의 궤적은 처음 믿은 모델의 최소 시간 계획에서 옆 위치를 +-1 m, 속도를 0 ~ -2 m/s 무작위로 옮긴 것이고 (BO 와 같은
    웨이블릿 계수 10개), 처음 믿은 모델의 제어기로 달린다. 반복 학습의 마지막 모델과 같은 바퀴 수의 자료를 쓴다.
    """
    from types import SimpleNamespace
    from bo_road import BOPlan, choose_plan
    from vsim.plan.bo_traj import CandidateTraj, TrajBasis
    from vsim.tracked.offroad import Hidden, LearnedModel, Steps, identify, one_step_rmse
    from vsim.tracked.params import SOILS
    if not a.bo:
        raise SystemExit("--non-iterative 는 --bo 와 함께 쓴다.")
    p, rng = scene.params, np.random.default_rng(1000 + a.seed)
    base = make_plan(scene, nominal, lim)
    if not base.ok:
        print(f"계획을 찾지 못했다 ({base.status}).")
        return 1
    b = SimpleNamespace(s=base.s, n=base.col("ey"), v=base.col("vx"), xi=base.col("epsi"))
    cand = CandidateTraj(tr, b, TrajBasis(tr.length), lambda s: np.asarray(tr.half_width(s), float) - 0.5 * p.body_width - lim.margin,
                         lim.v_min, lim.v_max)
    laps, data = [], []
    for j in range(a.non_iterative):
        th = np.concatenate([rng.uniform(-1.0, 1.0, 5), rng.uniform(-2.0, 0.0, 5)])
        c = cand.plan(th)
        pl = BOPlan(c, c.lap_time)
        r = run_lap(scene, nominal, pl)
        label = f"자료 수집 {j + 1}"
        print(f"[{label}] 계획 {pl.lap_time:.1f} s -> {lap_text(r.metrics)}", flush=True)
        laps.append(record(tr, nominal.name, pl, r, label))
        if len(r.steps) >= 20:
            data.append(r.steps.noisy(seed=a.seed + j))
    st = Steps.concat(data)
    before = one_step_rmse(st, p, nominal)
    if a.learn == "gp":
        from vsim.tracked.offroad import fit_disturbance_gp
        soil, wear = SOILS["theory"], 0.0
        mdl = LearnedModel(soil, fit_disturbance_gp(st, p, soil, wear, n_inducing=80, seed=a.seed), "learned", wear)
    else:
        soil, wear = identify(st, p, SOILS["theory"])
        mdl = LearnedModel(soil, None, "learned", wear)
    v = dict(show_values(p, soil, wear), name="한 번 학습")
    print(f"    자료 {len(st)}줄로 추정: 최대 추진력 {v['F_max']:.1f} kN, 마모 {100 * wear:.1f} %, "
          f"0.1초 뒤 속도 예측 오차 {before[0]:.3f} -> {one_step_rmse(st, p, mdl)[0]:.3f} m/s")
    pl = base if a.learn == "gp" else make_plan(scene, mdl, lim)
    if not pl.ok:
        print(f"계획을 찾지 못했다 ({pl.status}).")
        return 1
    n0 = min(20, max(2, a.bo // 2))
    pl, bo = choose_plan(scene, mdl, pl, lim, None, n_init=n0, n_trials=a.bo - n0, seed=a.seed + 1, basis=a.basis)
    print(f"    점수 {bo['first']:.2f} (최소 시간 계획) -> {bo['best']:.2f} ({bo['best_at']}번째 후보), {bo['wall_s']:.0f} 초 걸림")
    r = run_lap(scene, mdl, pl)
    label = "한 번 학습 후"
    print(f"[{label}] 계획 {pl.lap_time:.1f} s -> {lap_text(r.metrics)}", flush=True)
    laps.append(dict(record(tr, mdl.name, pl, r, label), bo=bo))
    truth = dict(show_values(p, SOILS["real"], Hidden().wear_R), name="실제 (정답)")
    m = r.metrics
    ok = m["status"] == "completed" and m["edge_margin_min"] >= 0.0
    out = dict(kind="vsim_road_learn", map=tr.name, length=tr.length, laps=laps, best=len(laps) - 1 if ok else None,
               values=[dict(show_values(p, nominal.soil, 0.0), name="학습 전"), v, truth])
    return finish(a, tr, out)


def finish(a, tr, out):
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
