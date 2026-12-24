"""논문 비교 실험(vsim.experiments.papers)의 부품 시험."""
import numpy as np

from vsim.tracked.coupled import CoupledPlant, coupled_forces
from vsim.tracked.params import SOILS, tracked_medium


def test_coupled_straight_has_no_side_force():
    p, soil = tracked_medium(), SOILS["real"]
    Fx, Fy, Mz, Mr = coupled_forces(3.0, 0.0, 0.0, 3.3, 3.3, p, soil)
    assert Fx > 0.0 and abs(Fy) < 1e-6 and abs(Mz) < 1e-6 and abs(Mr) < 1e-6


def test_coupled_turn_resists_yaw_and_slip_lowers_it():
    p, soil = tracked_medium(), SOILS["real"]
    Mr = coupled_forces(2.5, 0.0, 0.25, 2.0, 3.2, p, soil)[3]
    Mr_noslip = coupled_forces(2.5, 0.0, 0.25, 2.0, 3.2, p, soil, couple=False)[3]
    assert Mr < 0.0 and Mr_noslip < 0.0            # 좌선회(r > 0)를 막는 방향
    assert abs(Mr) < abs(Mr_noslip)                # 종 미끄럼이 있으면 같은 전단 응력을 나눠 쓰므로 선회 저항이 작다


def test_coupled_plant_turns_left_when_right_track_is_faster():
    plant = CoupledPlant(tracked_medium(), SOILS["real"])
    x = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0])
    for _ in range(30):
        x = plant.step(x, np.array([1.6, 2.8]), 0.1)
    assert x[5] > 0.05 and np.all(np.isfinite(x))


def test_ukf_moves_soil_estimate_toward_the_plant():
    from vsim.experiments.papers.dallas import NOISE, SoilUKF, q_of, soil_from_q
    from vsim.tracked.offroad import offroad_step
    p = tracked_medium()
    q_true = q_of(SOILS["real"])
    q0 = q_true * np.array([1.5, 0.6, 1.3, 1.0, 1.0])
    rng = np.random.default_rng(0)
    x = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0])
    ukf = SoilUKF(p, q0, x[3:])
    for k in range(300):
        u = np.array([2.5 + 1.2 * np.sin(0.05 * k) - 0.8 * np.sin(0.21 * k), 2.5 + 1.2 * np.sin(0.05 * k) + 0.8 * np.sin(0.21 * k)])
        xn = offroad_step(x, u, 0.0, 0.0, p, soil_from_q(q_true), 0.1, 4)
        ukf.step(x, u, 0.0, 0.0, xn[3:] + rng.normal(size=3) * NOISE)
        x = np.array([0.0, 0.0, 0.0, *xn[3:]])
    e0, e1 = np.abs(q0[:3] / q_true[:3] - 1.0), np.abs(ukf.q[:3] / q_true[:3] - 1.0)
    assert np.all(e1 < 0.5 * e0)
