"""Dallas 외 2021 (IEEE T-VT 70(11), "Terrain Adaptive Trajectory Planning and Tracking on Deformable Terrains") 의 비교를
이 저장소의 궤도 차량으로 옮긴 실험.

    python -m vsim.experiments.papers.dallas           27 쌍, 약 40분 (4코어)

논문이 한 일      바퀴 차량(자전거 모델 + 신경망 지반 모델)에서 UKF 로 침하 지수 하나를 주행 중에 추정하고, 그 값을 계획과 추종을
                  한 번에 푸는 MPC 의 모델에 0.5 초마다 넣는다. 처음 추정값을 끝까지 쓰는 MPC(IG-MPC)와 27 쌍으로 비교한다
                  (장애물 위치와 처음 추정값을 라틴 방격으로 뽑음). 통계 검정으로 차이를 본다.
여기서 한 일      궤도 차량에서 UKF 로 흙 값 넷과 오른쪽 궤도 편차를 주행 중에 추정한다. 세 가지를 같은 조건 27 개에서 비교한다.
                    ig        처음 추정값으로 계획하고 끝까지 그 값으로 제어 (논문의 IG-MPC)
                    ukf_ctrl  UKF 추정값을 0.5 초마다 제어기 모델에 넣는다. 계획은 처음 것 그대로
                    ukf_plan  위에 더해, 추정값으로 계획도 다시 푼다 (출발 뒤 정해진 시각마다)
논문과 다른 점    - 논문은 계획과 추종이 한 MPC 라서 추정값이 둘에 함께 들어간다. 이 저장소는 한 바퀴 최소 시간 계획과 추종 MPC 가
                    나뉘어 있어서, 제어에만 넣는 경우와 계획에도 넣는 경우를 따로 보았다.
                  - 논문은 값 하나(침하 지수), 여기는 다섯(최대 추진력 배율 kF, K, mu_t, f_r, 오른쪽 궤도 편차).
                  - 논문의 조건 변화는 장애물과 처음 추정값, 여기는 코스 경사율(3~12 %)과 처음 추정값.
                  - 논문은 위치·자세·속도를 모두 잡음 있는 측정으로 받는다. 여기서는 UKF 만 잡음 있는 속도 측정을 쓰고
                    제어기는 참 상태를 받는다 (저장소의 다른 실험과 같게).
                  - 다시 계획하기는 실시간이 아니다 (한 번에 수 초). 시뮬레이션 시간을 멈추고 푼다.
모든 차량·흙·경사·잡음 값은 가정값이다.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import casadi as ca
import numpy as np

from vsim.plan.tracked_mintime import TrackedPlanLimits, plan_tracked, to_reference
from vsim.tracked import model as M
from vsim.tracked.mpc import NU, NX, SOLVER_OPTS, TrackedWeights, shift_warm_start
from vsim.tracked.offroad import ROOT, LearnedModel, drive, make_scene, offroad_step
from vsim.tracked.params import SOILS, SoilParams

OUT = Path(ROOT) / "results" / "papers" / "dallas.json"
ARMS = ("ig", "ukf_ctrl", "ukf_plan")
N_RUNS = 27
Q_NAMES = ("kF", "K", "mu_t", "f_r", "wear")
Q_SCALE = np.array([1.0, 0.03, 0.5, 0.05, 0.05])
Q_LO = np.array([0.3, 0.2, 0.2, 0.1, -3.0]) * 1.0          # 척도로 나눈 값의 한계
Q_HI = np.array([3.0, 5.0, 2.5, 4.0, 3.0])
NOISE = np.array([0.02, 0.02, 0.01])                        # 속도 측정 잡음 (vx, vy, r) 표준편차
EDGE_BUFFER = 0.1
UPDATE_EVERY = 5                                            # 제어 주기 수: 0.5 초마다 제어기 모델을 바꾼다 (논문과 같게)
REPLAN_AT = (4.0, 10.0, 18.0, 28.0)                         # 다시 계획하는 시각 [s]
BASE = SOILS["real"]                                        # kF = 1 의 기준 (c, phi)


def soil_from_q(q, op=M.NP) -> SoilParams:
    """q = (kF, K, mu_t, f_r, wear) 의 앞 넷으로 흙을 만든다. kF 는 최대 전단 응력(c 와 tan(phi))에 함께 곱한다."""
    atan = np.arctan if op is M.NP else ca.atan
    return SoilParams("q", BASE.c * q[0], atan(np.tan(BASE.phi) * q[0]), q[1], q[2], q[3])


def q_of(soil: SoilParams, wear: float = 0.0) -> np.ndarray:
    """흙 -> q. c 와 phi 는 평지 최대 추진력이 같아지는 kF 하나로 줄인다."""
    from vsim.tracked.params import tracked_medium
    p = tracked_medium()
    f = lambda s: p.A * s.c + p.W_track * np.tan(s.phi)  # noqa: E731
    return np.array([f(soil) / f(BASE), soil.K, soil.mu_t, soil.f_r, wear])


# ---------------------------------------------------------------------------- 흙 값을 매개변수로 받는 MPC
class AdaptiveMPC:
    """vsim.tracked.mpc 의 NLP 와 같은 비용·제약 (단계마다 도로 폭을 아는 꼴) 에 흙 값 q (5) 를 매개변수로 더했다."""

    def __init__(self, params, half_width: float, q0, N: int = 12, dt: float = 0.1, substeps: int = 5,
                 weights: TrackedWeights = TrackedWeights()):
        self.params, self.N, self.dt, self.q = params, int(N), float(dt), np.asarray(q0, float).copy()
        p, w8 = params, weights
        x, u, k, th, q = (ca.SX.sym(n, d) for n, d in (("x", NX), ("u", NU), ("k", 1), ("th", 1), ("q", 5)))
        ue = ca.vertcat(u[0], (1.0 - q[4]) * u[1])
        step = ca.Function("step", [x, u, k, th, q], [offroad_step(x, ue, k, th, p, soil_from_q(q, M.CA), dt, substeps, None, M.CA)])
        self._step = step
        X, U, E = ca.SX.sym("X", NX, N + 1), ca.SX.sym("U", NU, N), ca.SX.sym("eps", N)
        P_ey, P_epsi, P_v, P_k, P_th, P_w = (ca.SX.sym(n, N + 1) for n in ("ey", "epsi", "v", "kappa", "theta", "ey_max"))
        P_up, P_q = ca.SX.sym("u_prev", NU), ca.SX.sym("q", 5)
        g_dyn = [X[:, i + 1] - step(X[:, i], U[:, i], P_k[i], P_th[i], P_q) for i in range(N)]
        ey = X[1, 1:].T
        dU = ca.horzcat(U[:, 0] - P_up, U[:, 1:] - U[:, :-1])
        J = w8.q_ey * ca.sumsqr(ey - P_ey[1:]) + w8.q_epsi * ca.sumsqr(X[2, 1:].T - P_epsi[1:]) \
            + w8.q_v * ca.sumsqr(X[3, 1:].T - P_v[1:]) + w8.r_du * ca.sumsqr(dU) \
            + w8.slack_lin * ca.sum1(E) + w8.slack_quad * ca.sumsqr(E)
        g = ca.vertcat(*g_dyn, ey - E - P_w[1:], ey + E + P_w[1:], ca.vec(dU))
        self._solver = ca.nlpsol("adaptive_mpc", "ipopt", {"x": ca.vertcat(ca.vec(X), ca.vec(U), E), "f": J, "g": g,
                                                          "p": ca.vertcat(P_ey, P_epsi, P_v, P_k, P_th, P_w, P_up, P_q)},
                                 dict(SOLVER_OPTS))
        self._lbw = np.concatenate([np.full(NX * (N + 1), -np.inf), np.full(NU * N, -p.u_max), np.zeros(N)])
        self._ubw = np.concatenate([np.full(NX * (N + 1), np.inf), np.full(NU * N, p.u_max), np.full(N, np.inf)])
        d = p.du_max * dt
        self._lbg = np.concatenate([np.zeros(NX * N), np.full(N, -np.inf), np.zeros(N), np.full(NU * N, -d)])
        self._ubg = np.concatenate([np.zeros(NX * N), np.zeros(N), np.full(N, np.inf), np.full(NU * N, d)])
        self.half_width = half_width
        self.reset()

    def reset(self) -> None:
        self._w = None

    def compute(self, x0, ref, u_prev):
        N = self.N
        if self._w is None:
            X = np.zeros((N + 1, NX))
            X[0] = x0
            U = np.tile(np.asarray(u_prev, float), (N, 1))
            for i in range(N):
                X[i + 1] = np.asarray(self._step(X[i], U[i], ref["kappa"][i], ref["soil"][i], self.q)).ravel()
            w0 = np.concatenate([X.ravel(), U.ravel(), np.zeros(N)])
        else:
            w0 = shift_warm_start(self._w, N, x0)
        lbw, ubw = self._lbw.copy(), self._ubw.copy()
        lbw[:NX] = ubw[:NX] = x0
        pv = np.concatenate([ref["ey"], ref["epsi"], ref["v"], ref["kappa"], ref["soil"], ref["ey_max"],
                             np.asarray(u_prev, float), self.q])
        t0 = time.perf_counter()
        sol = self._solver(x0=w0, p=pv, lbx=lbw, ubx=ubw, lbg=self._lbg, ubg=self._ubg)
        ok = self._solver.stats()["return_status"] in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
        w = np.asarray(sol["x"]).ravel()
        ok = ok and bool(np.all(np.isfinite(w)))
        self._w = w if ok else w0
        U = self._w[NX * (N + 1):NX * (N + 1) + NU * N].reshape(N, NU)
        return U[0].copy(), dict(solve_time_ms=1e3 * (time.perf_counter() - t0), success=ok, fallback=not ok,
                                 x_pred=self._w[:NX * (N + 1)].reshape(N + 1, NX).copy())


# ---------------------------------------------------------------------------- UKF
class SoilUKF:
    """상태 z = [vx, vy, r, q / Q_SCALE (5)]. 속도는 모델(offroad_step)로 한 주기 예측하고 q 는 느린 무작위 걸음으로 둔다.
    측정은 (vx, vy, r). 위치와 자세(epsi), 곡률, 경사는 안다고 본다."""

    def __init__(self, params, q0, v0, p_q=(0.3, 0.5, 0.3, 0.5, 0.6), walk=2e-3, dt: float = 0.1):
        self.p, self.dt = params, dt
        self.z = np.concatenate([v0, np.asarray(q0, float) / Q_SCALE])
        self.P = np.diag(np.concatenate([NOISE ** 2, (np.asarray(p_q) * np.abs(self.z[3:]).clip(0.2)) ** 2]))
        self.Qn = np.diag(np.concatenate([(2.0 * NOISE) ** 2, np.full(5, walk ** 2)]))
        self.Rn = np.diag(NOISE ** 2)
        n = 8
        self.lam = 1.0                                       # 시그마 점 퍼짐: n + lam = 9, 가중치는 모두 양수
        self.Wm = np.full(2 * n + 1, 0.5 / (n + self.lam))
        self.Wm[0] = self.lam / (n + self.lam)
        self.Wc = self.Wm.copy()

    @property
    def q(self) -> np.ndarray:
        return self.z[3:] * Q_SCALE

    def _sigma(self):
        n = 8
        S = np.linalg.cholesky((n + self.lam) * (self.P + 1e-12 * np.eye(n)))
        return np.vstack([self.z, self.z + S.T, self.z - S.T])

    def step(self, xF_prev, u_prev, kappa, theta, y) -> None:
        """xF_prev: 앞 주기의 Frenet 상태 (위치·자세만 쓴다), u_prev: 그 주기에 건 입력, y: 지금 잰 (vx, vy, r)."""
        Z = self._sigma()
        Z[:, 3:] = np.clip(Z[:, 3:], Q_LO, Q_HI)
        q = Z[:, 3:] * Q_SCALE
        x = np.column_stack([np.full(len(Z), xF_prev[0]), np.full(len(Z), xF_prev[1]), np.full(len(Z), xF_prev[2]), Z[:, :3]])
        u = np.column_stack([np.full(len(Z), u_prev[0]), (1.0 - q[:, 4]) * u_prev[1]])
        xn = offroad_step(x, u, kappa, theta, self.p, soil_from_q(q.T), self.dt, 4)
        Zp = np.column_stack([xn[:, 3:], Z[:, 3:]])
        zm = self.Wm @ Zp
        dZ = Zp - zm
        Pp = (self.Wc[:, None] * dZ).T @ dZ + self.Qn
        dY = dZ[:, :3]
        S = (self.Wc[:, None] * dY).T @ dY + self.Rn
        K = np.linalg.solve(S, ((self.Wc[:, None] * dZ).T @ dY).T).T
        self.z = zm + K @ (np.asarray(y, float) - zm[:3])
        self.z[3:] = np.clip(self.z[3:], Q_LO, Q_HI)
        P = Pp - K @ S @ K.T
        self.P = 0.5 * (P + P.T)


class Estimating:
    """제어기 + UKF. drive() 가 부르는 compute 안에서 추정하고, 정해진 주기마다 제어기 모델과 (있으면) 계획을 바꾼다."""

    def __init__(self, scene, ctrl: AdaptiveMPC, q0, seed: int, adapt: bool, replan=None):
        self.scene, self.ctrl, self.N, self.dt = scene, ctrl, ctrl.N, ctrl.dt
        self.q0, self.adapt, self.replan = np.asarray(q0, float), adapt, replan
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> None:
        self.ctrl.reset()
        self.ctrl.q = self.q0.copy()
        self.ukf, self.prev, self.k, self.hist, self.replans = None, None, 0, [], []

    def compute(self, x0, ref, u_prev):
        y = x0[3:] + self.rng.normal(size=3) * NOISE
        if self.ukf is None:
            self.ukf = SoilUKF(self.scene.params, self.q0, y, dt=self.dt)
        else:
            xp, kap, th = self.prev
            self.ukf.step(xp, u_prev, kap, th, y)
        if self.adapt and self.k % UPDATE_EVERY == 0 and self.k > 0:
            self.ctrl.q = self.ukf.q.copy()
        if self.replan is not None:
            self.replan(self, self.k * self.dt)
        self.hist.append(self.ukf.q.copy())
        self.prev = (np.asarray(x0, float).copy(), float(ref["kappa"][0]), float(ref["soil"][0]))
        self.k += 1
        return self.ctrl.compute(x0, ref, u_prev)


# ---------------------------------------------------------------------------- 한 조건
def design(n: int = N_RUNS, seed: int = 7):
    """라틴 방격: 처음 추정값의 참값 대비 배율 넷과 코스 경사율."""
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=5, seed=seed).random(n)
    lo = np.array([0.7, 0.4, 0.6, 0.5, 0.03])
    hi = np.array([1.8, 1.6, 1.4, 1.6, 0.12])
    return lo + u * (hi - lo)


def plan_for(scene, q, W0=None):
    mdl = LearnedModel(soil_from_q(np.asarray(q, float)), None, "q", float(q[4]))
    lim = TrackedPlanLimits()
    pl = plan_tracked(scene, mdl, lim, W0=W0)
    if not pl.ok and W0 is not None:
        pl = plan_tracked(scene, mdl, lim)
    return pl


def run_pair(args):
    idx, row = args
    q_true = q_of(BASE, 0.0)
    q0 = np.array([row[0] * q_true[0], row[1] * q_true[1], row[2] * q_true[2], row[3] * q_true[3], 0.0])
    g = float(row[4])
    scene = make_scene(zones=((52.0, 108.0, g), (162.0, 218.0, -g)))
    out = dict(idx=idx, grade=g, q0=q0.tolist(), factors=row[:4].tolist(), arms={})
    t0 = time.perf_counter()
    pl0 = plan_for(scene, q0)
    if not pl0.ok:
        out["plan_failed"] = pl0.status
        print(f"[{idx:02d}] 처음 계획 실패 ({pl0.status})", flush=True)
        return out
    for arm in ARMS:
        ref = to_reference(scene, pl0)
        ctrl = AdaptiveMPC(scene.params, scene.track.half_width_min, q0)
        replan = None
        if arm == "ukf_plan":
            state = dict(W=pl0.W, done=0)

            def replan(est, t, ref=ref, state=state):
                if state["done"] < len(REPLAN_AT) and t >= REPLAN_AT[state["done"]]:
                    state["done"] += 1
                    pl = plan_for(scene, est.ukf.q, W0=state["W"])
                    if pl.ok:
                        new = to_reference(scene, pl)
                        for n in ("ey_c", "epsi_c", "v_c", "v_path", "a_path"):
                            getattr(ref, n)[:] = getattr(new, n)
                        state["W"] = pl.W
                    est.replans.append(dict(t=t, ok=bool(pl.ok), lap_plan=float(pl.lap_time), solve_s=float(pl.solve_s)))
        est = Estimating(scene, ctrl, q0, seed=1000 + idx, adapt=arm != "ig", replan=replan)
        r = drive(scene, ref, est, t_max=120.0, edge_buffer=EDGE_BUFFER, start=pl0.W[0, 3:7])
        lg, m = r.log, r.metrics
        dev = lg["ey"] - lg["ey_ref"]
        H = np.array(est.hist)
        qf = H[-1]
        out["arms"][arm] = dict(
            status=m["status"], lap_time=m["lap_time"], dev_int=float(np.sum(np.abs(dev)) * 0.1), dev_max=m["dev_max"],
            dev_rms=m["dev_rms"], edge_margin_min=m["edge_margin_min"], solve_ms=m["solve_ms_mean"], fallbacks=m["fallbacks"],
            du_int=float(np.sum(np.abs(np.diff(lg["uL"])) + np.abs(np.diff(lg["uR"])))), plan_lap=float(pl0.lap_time),
            q_final=qf.tolist(), q_rel_err=((qf[:4] - q_true[:4]) / q_true[:4]).tolist(), replans=est.replans,
            q_hist=np.round(H[::5], 4).tolist(), t=np.round(lg["t"][::5], 2).tolist(),
            trace={k: np.round(lg[k][::3], 3).tolist() for k in ("s", "ey", "ey_ref", "vx")})
        a = out["arms"][arm]
        print(f"[{idx:02d}] 경사 {100 * g:4.1f} % 배율 {np.round(row[:4], 2)} {arm:8s} {a['status']:9s} 바퀴 {a['lap_time']:5.1f} s "
              f"벗어남 적분 {a['dev_int']:6.1f} m s 최대 {a['dev_max']:.2f} m 여유 {a['edge_margin_min']:+.2f} m "
              f"q 오차 {np.round(100 * np.array(a['q_rel_err'])).astype(int)} %", flush=True)
    out["wall_s"] = time.perf_counter() - t0
    return out


def summarize(runs):
    from scipy import stats
    ok = [r for r in runs if "arms" in r and len(r["arms"]) == len(ARMS)]
    res = dict(n_pairs=len(ok), n_plan_failed=len(runs) - len(ok))
    for arm in ARMS:
        A = [r["arms"][arm] for r in ok]
        res[arm] = dict(completed=sum(a["status"] == "completed" for a in A),
                        on_road=sum(a["status"] == "completed" and a["edge_margin_min"] >= 0.0 for a in A),
                        **{k: float(np.nanmean([a[k] for a in A])) for k in ("lap_time", "dev_int", "dev_max", "edge_margin_min", "du_int")})
        if arm != "ig":
            E = np.abs(np.array([a["q_rel_err"] for a in A]))
            res[arm]["converged_all"] = int(np.sum(np.all(E < 0.10, axis=1)))
            res[arm]["converged_each"] = {n: int(np.sum(E[:, j] < 0.10)) for j, n in enumerate(Q_NAMES[:4])}
    both = [r for r in ok if all(r["arms"][a]["status"] == "completed" for a in ARMS)]
    res["n_all_completed"] = len(both)
    res["tests"] = {}
    for arm in ARMS[1:]:
        for k in ("dev_int", "dev_max", "edge_margin_min", "lap_time", "du_int"):
            a = np.array([r["arms"]["ig"][k] for r in both])
            b = np.array([r["arms"][arm][k] for r in both])
            t = stats.ttest_rel(b, a) if len(both) > 2 else None
            res["tests"][f"{arm}:{k}"] = dict(mean_ig=float(a.mean()), mean_arm=float(b.mean()),
                                             p=float(t.pvalue) if t is not None else float("nan"))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--runs", type=int, default=N_RUNS)
    a = ap.parse_args(argv)
    D = design(N_RUNS)[:a.runs]
    with ProcessPoolExecutor(a.jobs) as ex:
        runs = list(ex.map(run_pair, enumerate(D)))
    summ = summarize(runs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(note="가정값 시뮬레이션. 참 흙은 real + 숨은 효과.", q_names=Q_NAMES, q_true=q_of(BASE).tolist(),
                                   replan_at=REPLAN_AT, summary=summ, runs=runs), ensure_ascii=False))
    print(json.dumps({k: v for k, v in summ.items() if k != "tests"}, ensure_ascii=False, indent=1))
    for k, v in summ["tests"].items():
        print(f"{k:28s} IG {v['mean_ig']:8.3f}  방법 {v['mean_arm']:8.3f}  p = {v['p']:.4f}")
    print("저장:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
