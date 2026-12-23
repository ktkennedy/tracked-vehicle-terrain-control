"""python -m pytest -q      (약 1분)"""
import numpy as np
import pytest

from vsim.plan.tracked_mintime import TrackedPlanLimits, ground_losses, plan_tracked, thrust_use, to_reference
from vsim.tracked import model as M
from vsim.tracked.offroad import (NO_HIDDEN, Hidden, LearnedModel, Steps, drive, identify, invert_disturbance,
                                  make_controller, make_scene, model_accel, plant_accel, predict_steps)
from vsim.tracked.params import SOILS, tracked_medium

P, REAL, THEORY = tracked_medium(), SOILS["real"], SOILS["theory"]


def random_steps(n=200, seed=0):
    """코스와 무관한 상태·입력 표본. x_next 는 real 흙과 오른쪽 마모 3 % 의 모델이 만든다."""
    r = np.random.default_rng(seed)
    vx, yaw = r.uniform(2, 5, n), r.uniform(-0.3, 0.3, n)
    x = np.column_stack([np.zeros((n, 2)), r.uniform(-0.1, 0.1, n), vx, r.uniform(-0.05, 0.05, n), yaw])
    slip = r.uniform(-0.05, 0.15, (n, 2))
    u = np.column_stack([vx - 0.5 * P.B * yaw, vx + 0.5 * P.B * yaw]) * (1 + slip)
    st = Steps(x, u, np.zeros(n), r.uniform(-0.08, 0.08, n), x)
    st.x_next = predict_steps(st, P, REAL, None, 0.03)
    return st


def test_kinematics_round_trip():
    assert np.allclose(M.skid_steer_kinematics(*M.track_speeds_for(4.0, 0.25, P.B), P.B), (4.0, 0.25))


def test_thrust_matches_numerical_integral_of_shear_stress():
    i = 0.08
    x = (np.arange(20000) + 0.5) * P.L / 20000                       # 접지 앞끝에서 잰 거리, 전단 변위 j = i x
    tau = (REAL.c + P.p_mean * np.tan(REAL.phi)) * (1 - np.exp(-i * x / REAL.K))
    assert M.track_thrust(i, P.W_track, P, REAL) == pytest.approx(P.b * np.sum(tau) * P.L / 20000, rel=1e-6)


def test_casadi_equals_numpy():
    x, u = np.array([0.0, 0.2, 0.05, 4.0, -0.03, 0.2]), np.array([3.9, 4.6])
    f = M.step_function("dyn", P, REAL, 0.1, 5)
    assert np.allclose(np.array(f(x, u, 0.05)).ravel(), M.frenet_step_dyn(x, u, 0.05, P, REAL, 0.1, 5))


def test_plant_without_hidden_effects_equals_model():
    a = (4.0, 0.05, 0.2, 3.8, 4.6, 0.06, 0.03)
    assert np.allclose(plant_accel(*a, P, REAL, NO_HIDDEN), model_accel(*a, P, REAL))
    assert not np.allclose(plant_accel(*a, P, REAL, Hidden()), model_accel(*a, P, REAL))


def test_power_balance():
    """구동 일률 = 손실 + 운동 에너지 변화율 (평지)."""
    vx, vy, r, uL, uR = 4.0, 0.05, 0.2, 3.8, 4.6
    ax, ay, rd = M.body_accel(vx, vy, r, uL, uR, P, REAL)
    drive_power = sum(M.track_thrust(M.slip_ratio(u, v, P.v_eps), P.W_track, P, REAL) * u
                      for u, v in ((uL, vx - 0.5 * P.B * r), (uR, vx + 0.5 * P.B * r)))
    kinetic = P.m * (vx * ax + vy * ay) + P.Iz * r * rd
    losses = ground_losses(vx, vy, r, uL, uR, P, REAL)
    assert min(losses) >= 0
    assert drive_power == pytest.approx(sum(losses) + kinetic, rel=1e-9)


def test_identification_recovers_soil_and_wear():
    soil, wear = identify(random_steps(), P, THEORY, stride=1, prior=0.01)
    f_max = lambda s: P.A * s.c + P.W_track * np.tan(s.phi)          # noqa: E731  c, phi 는 따로 구분되지 않는다
    assert f_max(soil) == pytest.approx(f_max(REAL), rel=0.02)
    assert soil.mu_t == pytest.approx(REAL.mu_t, rel=0.03)
    assert wear == pytest.approx(0.03, abs=0.003)


def test_inverted_disturbance_reproduces_measurement():
    st = random_steps(50)
    d = invert_disturbance(st, P, THEORY)
    assert np.allclose(predict_steps(st, P, THEORY, d)[:, 3:], st.x_next[:, 3:], atol=1e-8)


@pytest.fixture(scope="module")
def lap():
    scene = make_scene()
    mdl = LearnedModel(REAL, None, "real", Hidden().wear_R)
    lim = TrackedPlanLimits()
    plan = plan_tracked(scene, mdl, lim)
    return scene, mdl, lim, plan


def test_plan_respects_limits(lap):
    scene, mdl, lim, plan = lap
    assert plan.ok
    uR = (1 - mdl.wear) * plan.col("uR")
    use = np.array(thrust_use(plan.col("vx"), plan.col("r"), plan.col("uL"), uR, P, REAL))
    assert np.max(np.abs(use)) <= lim.eta + 1e-4
    room = scene.track.half_width(plan.s) - 0.5 * P.body_width - np.abs(plan.col("ey"))
    assert np.min(room) >= lim.margin - 1e-4


def test_closed_loop_lap(lap):
    scene, mdl, _, plan = lap
    m = drive(scene, to_reference(scene, plan), make_controller(scene, mdl)).metrics
    assert m["status"] == "completed" and m["edge_margin_min"] > 0 and m["fallbacks"] == 0


def test_wavelet_basis():
    from vsim.plan.bo_traj import TrajBasis, dwt_periodic, idwt_periodic
    y = np.random.default_rng(0).standard_normal(320)
    assert np.allclose(idwt_periodic(dwt_periodic(y, 6)), y)
    b = TrajBasis(220.0)
    c = np.array([1.0, -0.5, 0.2, 0.0, 0.7])
    assert np.allclose(b.phi.sum(axis=1), 1.0) and np.allclose(b.coeffs(b.phi @ c), c)


def test_bayesian_optimisation_finds_minimum():
    from vsim.plan.bo_traj import minimize_lcb
    o = minimize_lcb(lambda x: float(np.sum((x - 0.3) ** 2)), -np.ones(3), np.ones(3), np.zeros(3), n_init=8, n_trials=17)
    assert len(o.Y) == 25 and o.Y[0] == pytest.approx(0.27) and o.y < 0.01


def test_fast_mpc_matches_ipopt(lap):
    """가상 주행의 QP 제어기가 원래 MPC 와 거의 같은 한 바퀴를 만든다."""
    from bo_road import FastMPC
    scene, mdl, _, plan = lap
    a, b = (drive(scene, to_reference(scene, plan), c).metrics for c in (make_controller(scene, mdl), FastMPC(scene, mdl)))
    assert b["status"] == "completed" and b["fallbacks"] == 0
    assert b["lap_time"] == pytest.approx(a["lap_time"], abs=0.3) and b["dev_max"] == pytest.approx(a["dev_max"], abs=0.1)


def test_controller_keeps_the_body_on_the_road_when_it_knows_the_width(lap):
    """흙을 잘못 안 계획을 따라갈 때: 그 자리의 폭을 아는 제어기는 차체를 도로 안에 두고, 폭 하나만 아는 제어기는 벗어난다."""
    lim = lap[2]
    scene = make_scene(zones=((52.0, 108.0, 0.12), (162.0, 218.0, -0.12)))      # 오르막 12 %
    wrong = LearnedModel(THEORY, None, "theory", 0.0)
    ref = to_reference(scene, plan_tracked(scene, wrong, lim))
    old = drive(scene, ref, make_controller(scene, wrong)).metrics
    new = drive(scene, ref, make_controller(scene, wrong, local_width=True), edge_buffer=0.1).metrics
    assert old["edge_margin_min"] < 0.0
    assert new["status"] == "completed" and new["edge_margin_min"] > 0.0


def test_experiments_drive_with_the_controller_of_the_scripts():
    """--edge 로 돌린 실험의 제어기가 drive_road.py, learn_road.py 의 제어기와 같은 거리를 가장자리에 남긴다."""
    import drive_road
    from vsim.experiments import tracked_plan_control
    assert tracked_plan_control.EDGE_BUFFER == drive_road.EDGE_BUFFER


def test_next_thrust_budget():
    """추진력 한도 탐색: 실패가 없으면 한 걸음 올리고, 있으면 기준과 실패한 값의 가운데, 충분히 좁혀지면 멈춘다."""
    from types import SimpleNamespace
    from learn_road import next_eta
    a = SimpleNamespace(eta_step=0.05, eta_max=0.95)
    assert next_eta(0.80, 1.95, a) == pytest.approx(0.85)
    assert next_eta(0.93, 1.95, a) == pytest.approx(0.95)
    assert next_eta(0.85, 0.90, a) == pytest.approx(0.875)
    assert next_eta(0.875, 0.89, a) == pytest.approx(0.875)


def _zip_of(src_map, name, path, extra=()):
    """맵 폴더를 도로 만들기 화면이 주는 모양(maps/<이름>/...)의 zip 으로 만든다."""
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        for f in sorted(src_map.rglob("*")):
            if f.is_file():
                z.write(f, f"maps/{name}/{f.relative_to(src_map).as_posix()}")
        for n in extra:
            z.writestr(n, "x")


def test_map_argument(tmp_path, monkeypatch, capsys):
    """맵 인자: 폴더, 이름, 받은 zip, zip 을 푼 폴더. 기본 맵의 이름은 덮어쓰지 않는다."""
    import os
    import shutil
    import zipfile

    import drive_road as D
    src = D.HERE / "maps" / "tracked_hill6"
    assert D.resolve_map("maps/tracked_hill6") == D.resolve_map("tracked_hill6") == src
    with pytest.raises(SystemExit, match="tracked_hill12"):                    # 없는 이름이면 지금 있는 맵을 알려 준다
        D.resolve_map("maps/no_such_road")

    repo, down = tmp_path / "repo", tmp_path / "Downloads"
    (repo / "maps").mkdir(parents=True)
    down.mkdir()
    monkeypatch.setattr(D, "HERE", repo)
    monkeypatch.chdir(tmp_path)                                                 # 진짜 저장소의 maps/ 를 보지 않게
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _zip_of(src, "my_road", down / "my_road.zip", extra=("drive_road.py", "maps/my_road/../../evil.txt"))
    d = D.resolve_map("~/Downloads/my_road.zip")                                # ~ 는 파이썬이 푼다 (cmd, PowerShell 공통)
    assert d == repo / "maps" / "my_road" and D._is_map(d) and D.map_arg(d) == "maps/my_road"
    assert sorted(f.name for f in repo.iterdir()) == ["maps"]                    # 맵 파일만 푼다
    assert D.resolve_map("my_road") == D.resolve_map("maps/my_road") == d

    # 같은 이름으로 다시 받으면 브라우저가 번호를 붙인다. 가장 나중에 받은 것을 쓴다.
    two = tmp_path / "two"
    shutil.copytree(src, two)
    (two / "meta.yaml").write_text("friction: 0.5\n", encoding="utf-8")
    _zip_of(two, "my_road", down / "my_road (1).zip")
    os.utime(down / "my_road.zip", (1e9, 1e9))
    D.resolve_map(str(down / "my_road.zip"))
    assert (d / "meta.yaml").read_text(encoding="utf-8") == "friction: 0.5\n" and "my_road (1).zip" in capsys.readouterr().out

    _zip_of(src, "tracked_hill12", down / "tracked_hill12.zip")
    with pytest.raises(SystemExit, match="기본 맵"):
        D.resolve_map(str(down / "tracked_hill12.zip"))
    assert not (repo / "maps" / "tracked_hill12").exists()

    with zipfile.ZipFile(down / "my_road.zip") as z:                             # '압축 풀기'로 푼 폴더를 줘도 된다
        z.extractall(down / "unzipped")
    shutil.rmtree(d)
    assert D.resolve_map(str(down / "unzipped")) == d and D._is_map(d)
    with pytest.raises(SystemExit, match="zip 파일이 없다"):
        D.resolve_map(str(down / "nothing.zip"))


def test_readme_tables_match_results():
    """README 의 결과 표가 results/ 의 json 과 같은가. 다르면 python -m vsim.experiments.tables 로 고친다."""
    from vsim.experiments import tables
    assert tables.main(["--check"]) == 0
