"""계획을 베이지안 최적화(BO)로 고른다: 배운 모델로 가상 주행을 여러 바퀴 해 보고 가장 좋았던 기준선을 쓴다.

learn_road.py --bo 가 부른다. 순서는 Nam 외 "Track-centric Iterative Learning" 을 따른다 (README 참고 문헌).
  1. 기준 계획의 옆 위치 ey(s) 와 속도 v(s) 를 db4 웨이블릿으로 나누고 가장 거친 계수 5개씩, 모두 10개만 움직인다
  2. 후보마다 '배운 모델'을 차로 놓고 MPC 로 한 바퀴 가상 주행한다. 점수 = 바퀴 시간 + 벌점
  3. 처음 20번은 고르게 뿌리고, 그 뒤는 점수를 흉내 내는 GP 의 신뢰 하한이 가장 낮은 후보를 다음에 달려 본다
실제 흙의 값은 여기서 쓰지 않는다. 가상 주행의 MPC 는 매 주기 2차 계획(QP)을 두 번만 풀어 빠르게 한 것이고,
실제 주행은 원래 MPC(IPOPT)가 한다.
"""
import time
from types import SimpleNamespace

import casadi as ca
import numpy as np

from drive_road import EDGE_BUFFER
from vsim.plan.bo_traj import BASES, CandidateTraj, minimize_lcb
from vsim.tracked.qp import QPTracker
from vsim.tracked import model as M
from vsim.tracked.offroad import Scene, drive, effective_input, make_offroad_step, model_accel
from vsim.tracked.mpc import TrackedWeights


class ModelCar:
    """배운 모델로 움직이는 가상의 차. OffroadPlant 와 같은 자리에 끼운다 (전역 좌표, 주기 동안 입력과 경사 고정)."""

    def __init__(self, params, mdl, grade, T=0.1, n=5):
        self.params, self.soil, self.grade, self.T = params, mdl.soil, grade, T
        x, u, th, pr = ca.SX.sym("x", 6), ca.SX.sym("u", 2), ca.SX.sym("th"), ca.SX.sym("pr")
        fn = mdl.disturbance_ca()
        d = None if fn is None else fn(ca.horzcat(x[3], x[4], x[5], u[0], u[1]))
        ue = effective_input(u, mdl.wear, M.CA)

        def f(z):
            a = model_accel(z[3], z[4], z[5], ue[0], ue[1], th, z[2] - pr, params, mdl.soil, d, M.CA)
            c, s = ca.cos(z[2]), ca.sin(z[2])
            return ca.vertcat(z[3] * c - z[4] * s, z[3] * s + z[4] * c, z[5], *a)

        z = x
        for _ in range(n):
            z = M._rk4(f, z, T / n)
        self._f = ca.Function("model_car", [x, u, th, pr], [z])

    def step(self, x, u, T, s, psi_road):
        return np.asarray(self._f(x, u, float(self.grade(s)), psi_road)).ravel()


class FastMPC:
    """make_controller 의 MPC 와 같은 비용과 예측 모델을 QP 로 푸는 제어기. drive() 가 부르는 꼴에 맞춘다."""

    def __init__(self, scene, mdl, N=12, dt=0.1, edge_buffer=None):
        """edge_buffer [m] 를 주면 실제 주행의 제어기처럼 단계마다 그 자리의 도로 폭을 쓴다 (drive_road.EDGE_BUFFER)."""
        p = scene.params
        self.track, self.free = scene.track, None if edge_buffer is None else 0.5 * p.body_width + edge_buffer
        w = TrackedWeights(q_ey=3.0, q_epsi=20.0, q_v=2.0, r_du=4.0)             # make_controller 의 기본값
        step = make_offroad_step(mdl, p, dt, 5)
        x, u, k, t = ca.SX.sym("x", 6), ca.SX.sym("u", 2), ca.SX.sym("k"), ca.SX.sym("t", 3)
        fake = SimpleNamespace(
            ltr_max=None, N=N, dt=dt, width_scale=0.8, vy_max=5.0, _step_fn=ca.Function("st", [x, u, k, t], [step(x, u, k, t[0])]),
            weights=SimpleNamespace(q_ey=w.q_ey, q_epsi=w.q_epsi, q_v=w.q_v, slack_lin=w.slack_lin, slack_quad=w.slack_quad,
                                    r_a=0.0, r_da=w.r_du, r_delta=0.0, r_ddelta=w.r_du),
            params=SimpleNamespace(vx_max=p.u_max, act=SimpleNamespace(accel_min=-p.u_max, accel_max=p.u_max, steer_max=p.u_max)))
        self.N, self.dt, self.qp = N, dt, QPTracker(fake, n_sqp=2)
        self.hw = np.full(N + 1, scene.track.half_width_min)

    def reset(self):
        self.qp.reset()

    def compute(self, x0, ref, u_prev):
        self.qp.u_last = np.asarray(u_prev, float)
        terr = np.zeros((self.N + 1, 3))
        terr[:, 0] = ref["soil"]
        n0 = self.qp.n_fail
        hw = self.hw
        if self.free is not None:                                # QP 의 한계는 width_scale x hw 이므로 미리 나눠 둔다
            hw = np.maximum(np.asarray(self.track.half_width(ref["s"]), float) - self.free, 0.0) / self.qp.mpc.width_scale
        u = self.qp.solve(x0, ref, terr, hw)
        return u, dict(solve_time_ms=0.0, fallback=self.qp.n_fail > n0)


class BOPlan:
    """BO 가 고른 계획. 최소 시간 계획(TrackedPlan)과 같은 이름(s, col, lap_time)으로 읽는다."""

    def __init__(self, c, lap_time):
        self.s, self.lap_time = c.s, lap_time                    # 바퀴 시간은 가상 주행의 값
        self.n, self.v, self._col = c.n, c.v, dict(ey=c.n, epsi=c.xi, vx=c.v)

    def col(self, name):
        return self._col[name]


def choose_plan(scene, mdl, base, lim, prev=None, n_init=20, n_trials=50, seed=0, dn=1.0, dv=1.0, need=0.2, w_out=0.05, w_edge=5.0,
                dev_ok=0.5, w_dev=1.0, edge_buffer=EDGE_BUFFER, basis="wavelet"):
    """최소 시간 계획 base 근처에서 가상 주행 점수가 가장 좋은 계획을 찾는다. 반환 (계획, 기록).

    점수 = 바퀴 시간 + w_out x (가장자리 여유가 need 보다 작은 순간의 수) + w_edge x (여유가 가장 모자란 만큼 [m])
         + w_dev x (계획에서 dev_ok 를 넘게 벗어난 만큼 [m]).  뒤의 두 항은 이 저장소에서 더했다.
    basis: 'wavelet' (db4 의 가장 거친 계수) 또는 'spline' (제어점 5개씩의 주기 3차 스플라인, 비교용).
    dn [m], dv [m/s]: 계수를 움직이는 범위. prev: 지난 학습에서 고른 계획 (있으면 base 와 함께 가장 먼저 달려 본다).
    """
    tr, p = scene.track, scene.params
    b = SimpleNamespace(s=base.s, n=base.col("ey"), v=base.col("vx"), xi=base.col("epsi"))
    basis = BASES[basis](tr.length)
    cand = CandidateTraj(tr, b, basis, lambda s: np.asarray(tr.half_width(s), float) - 0.5 * p.body_width - lim.margin,
                         lim.v_min, lim.v_max)
    car = Scene(tr, p, scene.grade, ModelCar(p, mdl, scene.grade))
    ctrl = FastMPC(scene, mdl, edge_buffer=edge_buffer)
    x0 = [np.zeros(10)]
    if prev is not None:
        f = lambda s, a: basis.coeffs(np.interp(basis.s, s, a, period=tr.length))  # noqa: E731
        x0.append(np.concatenate([f(prev.s, prev.n) - basis.coeffs(cand.nb), f(prev.s, prev.v) - basis.coeffs(cand.vb)]))
    fail, runs, last = 2.0 * base.lap_time, [], {}

    def score(th):
        ref = _reference(tr, cand.profile(th), basis.s)
        r = drive(car, ref, ctrl, t_max=1.6 * base.lap_time)
        short = need - (np.asarray(tr.half_width(r.log["s"])) - np.abs(r.log["ey"]) - 0.5 * p.body_width)
        lap = r.metrics["lap_time"]
        done = r.metrics["status"] == "completed"
        # 완주하지 못하면 멀리 간 후보일수록 덜 나쁘게
        if done:
            y = (lap + w_out * np.sum(short > 0) + w_edge * max(short.max(), 0.0)
                 + w_dev * max(r.metrics["dev_max"] - dev_ok, 0.0))
        else:
            y = fail - 0.5 * base.lap_time * r.log["s"][-1] / tr.length
        runs.append((float(lap) if done else None, float(need - short.max())))
        last["log"] = r.log
        return float(min(y, fail))

    t0 = time.perf_counter()
    box = np.repeat([dn, dv], 5)
    o = minimize_lcb(score, -box, box, np.array(x0), n_init=n_init, n_trials=n_trials, seed=seed, tau=0.02 * base.lap_time)
    i = int(np.argmin(o.Y))
    info = dict(n_init=n_init, y=[round(float(v), 3) for v in o.Y], done=[q[0] is not None for q in runs], first=float(o.Y[0]),
                best=float(o.y), best_at=i + 1, lap_base=runs[0][0], lap_best=runs[i][0], margin_best=runs[i][1],
                theta=[round(float(v), 3) for v in o.x], wall_s=time.perf_counter() - t0)
    score(o.x)                                                   # 고른 후보의 가상 주행 경로를 그림용으로 남긴다 (같은 계산의 반복)
    info["virtual"] = {k: [round(float(v), 2) for v in last["log"][k][::2]] for k in ("s", "ey", "vx")}
    return BOPlan(cand.plan(o.x), runs[i][0] or base.lap_time), info


def _reference(tr, prof, s):
    from vsim.track.reference import Reference
    n, xi, v = (np.interp(tr.s, s, a, period=tr.length) for a in prof)
    return Reference(tr, tr.curve, v, n, xi, v.copy(), name="bo")


def save_png(data, path):
    """수렴 그림: 왼쪽은 학습마다의 실제 한 바퀴, 오른쪽은 학습마다 가상 주행 번호에 따른 가장 좋은 점수."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR") if n in have), None)
    T = (("한 바퀴 시간 [s]", "학습 횟수", "이탈", "가장 좋은 점수 [s]", "가상 주행 번호", "학습 {}") if font else
         ("Lap time [s]", "Learning iteration", "off track", "Best score so far [s]", "Virtual lap", "iter {}"))
    rc = {"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False}
    if font:
        rc["font.family"] = font
    laps = data["laps"]
    with plt.rc_context(rc):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        y = [q["metrics"]["lap_time"] if q["metrics"]["status"] == "completed" else np.nan for q in laps]
        a.plot(y, "-o", color="#9a4f1d", lw=2, ms=7)
        for k, v in enumerate(y):
            if np.isfinite(v):
                a.annotate(f"{v:.1f}", (k, v), (0, 9), textcoords="offset points", ha="center")
            else:
                a.text(k, 0.96, "x " + T[2], transform=a.get_xaxis_transform(), ha="center", color="#d13a12")
        a.margins(y=0.2)
        a.set(xticks=range(len(y)), xlim=(-0.4, len(y) - 0.6), xlabel=T[1], ylabel=T[0])
        runs = [(k, q["bo"]) for k, q in enumerate(laps) if q.get("bo")]
        for j, (k, o) in enumerate(runs):                         # 학습이 늘수록 진하게
            b.step(np.arange(1, len(o["y"]) + 1), np.minimum.accumulate(o["y"]), where="post", lw=2,
                   color=plt.cm.YlOrBr(0.4 + 0.55 * (j + 1) / len(runs)), label=T[5].format(k))
        if runs:
            lo = min(o["best"] for _, o in runs)
            b.set_ylim(lo - 0.02 * lo, min(max(o["y"][0] for _, o in runs), 1.3 * lo) + 0.02 * lo)
            b.axvline(runs[0][1]["n_init"] + 0.5, color="#b9ab98", lw=1, ls=":")
            b.legend(frameon=False)
        b.set(xlabel=T[4], ylabel=T[3])
        for x in (a, b):
            x.grid(axis="y", color="#e8e0d4")
        fig.savefig(path, dpi=200)
        plt.close(fig)
