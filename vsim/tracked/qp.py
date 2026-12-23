"""MPC 를 순차 2차 계획(SQP, Gauss-Newton)으로 빠르게 푸는 제어기. 베이지안 최적화의 가상 주행에만 쓴다.

비용이 상태와 입력의 2차식이라 Gauss-Newton 이 버리는 항은 동역학의 곡률뿐이다. 매 주기 n_sqp 번만 돈다 (둘째 풀이부터
반 걸음). 실제 주행은 vsim.tracked.mpc 의 IPOPT 가 한다.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import casadi as ca
import numpy as np

_NX, _NU = 6, 2
_NXA = _NX + _NU + 1           # 상태 + 직전 입력 + 폭 제약의 여유 변수 (비용과 제약을 단계별로 나누려고)
_NUA = _NU + 1                 # 입력 + 다음 단계의 여유 변수


def _pick_qp_solver() -> str:
    for name in ("hpipm", "qrqp"):
        if ca.has_conic(name):
            return name
    raise RuntimeError("casadi 에 쓸 수 있는 QP 풀이기가 없다")


class QPTracker:
    """비용, 제약, 예측 모델을 담은 mpc 를 받아 같은 문제를 SQP 로 푼다 (bo_road.FastMPC 참고). 입력 이름 a, delta 자리에는 uL, uR 이 온다."""

    def __init__(self, mpc, n_sqp: int = 2, solver: Optional[str] = None):
        if mpc.ltr_max is not None:
            raise ValueError("QPTracker 는 전복(LTR) 제약을 지원하지 않는다")
        self.mpc = mpc
        self.N, self.dt = mpc.N, mpc.dt
        self.n_sqp = int(n_sqp)
        self.solver_name = solver or _pick_qp_solver()
        N = self.N
        x, u, k, t = ca.SX.sym("x", _NX), ca.SX.sym("u", _NU), ca.SX.sym("k"), ca.SX.sym("t", 3)
        xn = mpc._step_fn(x, u, k, t)
        J = ca.jacobian(xn, ca.vertcat(x, u))
        self._lin = ca.Function("lin", [x, u, k, t], [xn, ca.densify(J)]).map(N)
        self._build_qp()
        self.reset()

    def reset(self) -> None:
        self.X = None
        self.U = None
        self.u_last = np.zeros(_NU)
        self.n_fail = 0             # 유한한 답이 없던 주기 수
        self.n_qp = self.n_qp_fail = 0   # QP 풀이 수, 수렴 표시가 없던 수

    # ------------------------------------------------------------------ QP structure
    def _build_qp(self) -> None:
        """변수 [xa_0, ua_0 | xa_1, ua_1 | ... | xa_N]. xa = [x, 직전 입력, 여유 e], ua = [a, delta, 다음 단계의 e].

        단계마다 상태·입력만 얽히는 꼴(블록 대각 비용, 이웃 단계만 잇는 등식)이라 HPIPM 같은 구조 활용 QP 풀이기를 쓸 수 있다.
        """
        N, w, p = self.N, self.mpc.weights, self.mpc.params
        nx, nu, ng = [_NXA] * (N + 1), [_NUA] * N + [0], [0] + [2] * N
        off = np.concatenate([[0], np.cumsum([a + b for a, b in zip(nx, nu)])])
        nv = int(off[-1])
        self._ix = np.array([off[k] for k in range(N + 1)])                      # xa_k 시작
        self._iu = np.array([off[k] + _NXA for k in range(N)])                   # ua_k 시작
        H = np.zeros((nv, nv))
        for k in range(1, N + 1):
            for c, q in ((1, w.q_ey), (2, w.q_epsi), (3, w.q_v), (_NXA - 1, w.slack_quad)):
                H[self._ix[k] + c, self._ix[k] + c] += 2 * q
        for k in range(N):
            for j, (ru, rdu) in enumerate(((w.r_a, w.r_da), (w.r_delta, w.r_ddelta))):
                iu, ip = self._iu[k] + j, self._ix[k] + _NX + j
                H[iu, iu] += 2 * (ru + rdu)
                H[ip, ip] += 2 * rdu
                H[iu, ip] -= 2 * rdu
                H[ip, iu] -= 2 * rdu
        nc = N * _NXA + 2 * N
        SH, SA = np.zeros((nv, nv), bool), np.zeros((nc, nv), bool)
        A, lba, uba = np.zeros((nc, nv)), np.zeros(nc), np.zeros(nc)
        self._row_dyn, self._row_path = [], []
        r = 0
        for k in range(N + 1):
            SH[off[k]:off[k + 1], off[k]:off[k + 1]] = True
            if k < N:                                                            # xa_{k+1} = [f(x, u), u, e]
                self._row_dyn.append(r)
                SA[r:r + _NXA, off[k]:off[k + 1]] = True
                for i in range(_NXA):
                    A[r + i, self._ix[k + 1] + i] = -1.0
                    SA[r + i, self._ix[k + 1] + i] = True
                for j in range(_NUA):
                    A[r + _NX + j, self._iu[k] + j] = 1.0
                r += _NXA
            if ng[k]:
                self._row_path.append(r)
                SA[r:r + 2, off[k]:off[k] + _NXA] = True
                A[r, self._ix[k] + 1], A[r, self._ix[k] + _NXA - 1] = 1.0, -1.0           # ey - e <= wmax
                A[r + 1, self._ix[k] + 1], A[r + 1, self._ix[k] + _NXA - 1] = 1.0, 1.0    # ey + e >= -wmax
                lba[r], uba[r + 1] = -100.0, 100.0
                r += 2
        self._SH = ca.sparsify(ca.DM(SH.astype(float))).sparsity()
        self._SA = ca.sparsify(ca.DM(SA.astype(float))).sparsity()
        cr, cc = self._SA.get_triplet()
        self._A_rc = (np.array(cr), np.array(cc))
        hr, hc = self._SH.get_triplet()
        self._H_nz = ca.DM(self._SH, H[np.array(hr), np.array(hc)])
        self._A, self._lba, self._uba = A, lba, uba
        opts: Dict[str, Any] = {"print_time": False, "error_on_fail": False}
        if self.solver_name == "hpipm":
            opts.update({"N": N, "nx": nx, "nu": nu, "ng": ng,
                         "hpipm": {"iter_max": 60, "res_g_max": 1e-5, "res_b_max": 1e-8, "res_d_max": 1e-7,
                                                                         "res_m_max": 1e-6}})
        elif self.solver_name == "qrqp":
            opts.update({"print_iter": False, "print_header": False, "print_info": False})
        self._qp = ca.conic("qpt", self.solver_name, {"h": self._SH, "a": self._SA}, opts)
        # 모든 변수에 유한한 범위를 준다: 내부점 QP 풀이기는 '무한대' 를 큰 수로 바꿔 넣어 수렴하지 못한다
        big = np.array([5.0 * p.vx_max * N * self.dt + 10.0, 30.0, 3.0, p.vx_max, self.mpc.vy_max, 30.0,
                        2.0 * max(abs(p.act.accel_min), abs(p.act.accel_max)) + 1.0, 2.0 * p.act.steer_max + 0.1, 30.0])
        lbx, ubx = np.zeros(nv), np.zeros(nv)
        for k in range(N + 1):
            lbx[self._ix[k]:self._ix[k] + _NXA], ubx[self._ix[k]:self._ix[k] + _NXA] = -big, big
            lbx[self._ix[k] + 3] = 0.0
        for k in range(N):
            lbx[self._iu[k]:self._iu[k] + 3] = p.act.accel_min, -p.act.steer_max, 0.0
            ubx[self._iu[k]:self._iu[k] + 3] = p.act.accel_max, p.act.steer_max, 25.0
        self._lbx, self._ubx, self._nv = lbx, ubx, nv

    # ------------------------------------------------------------------ one period
    def solve(self, x0: np.ndarray, ref: Dict[str, np.ndarray], terr: np.ndarray, hw: np.ndarray) -> np.ndarray:
        """ref: horizon 이 주는 ey, epsi, v, kappa (각 N+1), terr (N+1, 3), hw (N+1). 첫 입력 [a, delta] 를 돌려준다."""
        N, w = self.N, self.mpc.weights
        x0 = np.array(x0, float)
        x0[0] = 0.0                              # s 는 kappa, terr 로만 쓰이므로 0 에서 시작하게 옮겨 푼다
        if self.X is None:
            X, U = np.zeros((N + 1, _NX)), np.zeros((N, _NU))
            X[0] = x0
            for k in range(N):
                X[k + 1] = np.asarray(self.mpc._step_fn(X[k], U[k], ref["kappa"][k], terr[k]), float).ravel()
        else:
            X = np.vstack([self.X[1:], self.X[-1:]])
            U = np.vstack([self.U[1:], self.U[-1:]])
            X[:, 0] += x0[0] - X[0, 0]
            X[0] = x0
        ix, iu = self._ix, self._iu
        g = np.zeros(self._nv)
        g[ix[1:] + 1] = -2 * w.q_ey * ref["ey"][1:]
        g[ix[1:] + 2] = -2 * w.q_epsi * ref["epsi"][1:]
        g[ix[1:] + 3] = -2 * w.q_v * ref["v"][1:]
        g[ix[1:] + _NXA - 1] = w.slack_lin
        lbx, ubx = self._lbx.copy(), self._ubx.copy()
        xa0 = np.concatenate([x0, self.u_last, [0.0]])
        lbx[ix[0]:ix[0] + _NXA] = xa0
        ubx[ix[0]:ix[0] + _NXA] = xa0
        lba, uba = self._lba.copy(), self._uba.copy()
        wmax = self.mpc.width_scale * hw
        rp = np.array(self._row_path)
        uba[rp] = wmax[1:]
        lba[rp + 1] = -wmax[1:]
        kap, Tt = ref["kappa"][:N].reshape(1, -1), terr[:N].T
        ok = True
        for it in range(self.n_sqp if self.X is not None else max(self.n_sqp, 8)):
            Xn, JJ = self._lin(X[:N].T, U.T, kap, Tt)
            Xn = np.asarray(Xn).T
            JJ = np.asarray(JJ).T.reshape(N, _NX + _NU, _NX).transpose(0, 2, 1)
            A = self._A
            for k in range(N):
                r = self._row_dyn[k]
                A[r:r + _NX, ix[k]:ix[k] + _NX] = JJ[k][:, :_NX]
                A[r:r + _NX, iu[k]:iu[k] + _NU] = JJ[k][:, _NX:]
                b = JJ[k][:, :_NX] @ X[k] + JJ[k][:, _NX:] @ U[k] - Xn[k]
                lba[r:r + _NX] = b
                uba[r:r + _NX] = b
            sol = self._qp(h=self._H_nz, g=g, a=ca.DM(self._SA, A[self._A_rc]), lbx=lbx, ubx=ubx, lba=lba, uba=uba)
            z = np.asarray(sol["x"]).ravel()
            self.n_qp += 1
            if not np.all(np.isfinite(z)):
                ok = False
                break
            if not self._qp.stats().get("success", True):
                self.n_qp_fail += 1
            Xq, Uq = z[ix[:, None] + np.arange(_NX)], z[iu[:, None] + np.arange(_NU)]
            # 큰 미끄럼에서 전체 걸음만 쓰면 두 점 사이를 번갈아 넘는다 (배율 약 -0.9). 둘째 풀이부터 반 걸음 = 앞 해와 평균.
            al = 1.0 if it == 0 else 0.5
            X = X + al * (Xq - X)
            U = U + al * (Uq - U)
        if not ok:
            self.n_fail += 1
        self.X, self.U = X, U
        act = self.mpc.params.act
        u = np.clip(U[0], [act.accel_min, -act.steer_max], [act.accel_max, act.steer_max])
        self.u_last = u.copy()
        return u
