"""Nam 외(arXiv:2601.21027)의 비교와 ablation 구성을 궤도 차량에서 같은 제어기, 같은 조건으로 돌린다.

    python -m vsim.experiments.ablation                       12 % 코스, 방법 5 x 학습 2 x 잡음 2 = learn_road.py 20번 (4코어에서 약 1시간)
    python -m vsim.experiments.ablation --roads tracked_hill12 offroad_loop --seeds 0

방법 (모두 도로 폭을 아는 제어기, 학습 전 1바퀴 + 학습 5번):
  track     학습 모델을 제어기에만 (계획은 처음 것 그대로)             Nam 외의 GP-Track
  opt       학습 모델을 계획과 제어기에 (추진력 예산 80 % 고정)        Nam 외의 GP-Opt+Track
  spline    BO, 웨이블릿 대신 제어점 5개씩의 3차 스플라인              ablation 1
  noniter   임의 궤적 5바퀴로 한 번만 배우고 한 번만 BO              ablation 2
  proposed  BO, 웨이블릿, 반복 학습                                 제안 방법
학습 (--learn):
  gp        처음 믿은 흙은 그대로 두고 남는 가속도를 GP 로 배운다 (Nam 외와 같은 잔차 학습)
  soil      흙 값 5개와 궤도 마모를 추정한다 (이 저장소의 기본)
'Nominal' 은 모든 실행의 첫 바퀴 (학습 전) 이다.

조건마다 runs/ablation/<도로>_<학습>_<방법>_<잡음>/ 에서 돌리고 results/ablation/ablation.json 과 log.txt 에 모은다.
이미 끝난 조건은 다시 돌리지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from vsim.tracked.offroad import ROOT

ROOT = Path(ROOT)
METHODS = {"track": ("--fixed-plan",), "opt": ("--no-tune",), "spline": ("--bo", "--basis", "spline"),
           "noniter": ("--bo", "--non-iterative", "5"), "proposed": ("--bo",)}
LEARN = ("gp", "soil")
WORK = ROOT / "runs" / "ablation"
OUT = ROOT / "results" / "ablation" / "ablation.json"


def result_file(road, learn, method, seed) -> Path:
    return WORK / f"{road}_{learn}_{method}_{seed}" / "runs" / (f"learn_{road}" + ("_bo" if "--bo" in METHODS[method] else "") + ".json")


def run(case) -> None:
    road, learn, method, seed = case
    f = result_file(*case)
    if f.exists():
        return
    cwd = f.parent.parent
    cwd.mkdir(parents=True, exist_ok=True)
    with open(cwd / "log.txt", "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(ROOT / "learn_road.py"), str(ROOT / "maps" / road), "--learn", learn, *METHODS[method],
                        "--seed", str(seed), "--no-open"], cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("끝:", *case, flush=True)


def compact(case) -> dict:
    """표와 그림에 쓰는 값. 마지막으로 달린 바퀴는 경로(계획, BO 가상 주행, 실제 주행)도 남긴다."""
    f = result_file(*case)
    row = dict(road=case[0], learn=case[1], method=case[2], seed=case[3])
    if not f.exists():
        return dict(row, laps=[], best=None, failed=True)
    d = json.loads(f.read_text(encoding="utf-8"))
    laps = []
    for q in d["laps"]:
        if q["label"].startswith("최종"):
            continue
        m = q["metrics"]
        done = m["status"] == "completed"
        r = dict(label=q["label"], plan_time=q["plan_time"], completed=done, success=bool(done and m["edge_margin_min"] >= 0),
                 lap_time=m["lap_time"] if done else None, dev_max=m["dev_max"], edge_margin_min=m["edge_margin_min"])
        if "bo" in q:
            r["bo"] = {k: q["bo"][k] for k in ("first", "best", "best_at", "lap_best", "wall_s")}
        laps.append(r)
    q = [q for q in d["laps"] if not q["label"].startswith("최종")][-1]
    path = dict(plan=q["plan"], log={k: q["log"][k][::2] for k in ("s", "ey", "vx")})
    if "bo" in q and "virtual" in q["bo"]:
        path["virtual"] = q["bo"]["virtual"]
    row = dict(row, laps=laps, best=d.get("best"), path=path)
    if case[2] == "track":                                 # 학습 전 바퀴 (Nominal) 의 경로는 한 번만 싣는다
        q0 = d["laps"][0]
        row["path0"] = dict(plan=q0["plan"], log={k: q0["log"][k][::2] for k in ("s", "ey", "vx")})
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roads", nargs="+", default=["tracked_hill12"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--learn", nargs="+", choices=LEARN, default=list(LEARN))
    ap.add_argument("--jobs", type=int, default=4, help="동시에 돌리는 수 (코어 수 이하)")
    ap.add_argument("--collect", action="store_true", help="새로 돌리지 않고 이미 끝난 조건만 모은다")
    a = ap.parse_args()
    cases = [(r, ln, m, s) for s in a.seeds for r in a.roads for ln in a.learn for m in METHODS]
    if not a.collect:
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, cases))
    done = [tuple(d.name.rsplit("_", 3)) for d in WORK.iterdir() if d.is_dir()] if WORK.is_dir() else []
    allc = sorted({(r, ln, m, int(s)) for r, ln, m, s in done if ln in LEARN and m in METHODS} | (set() if a.collect else set(cases)))
    allc = [c for c in allc if result_file(*c).exists() or not a.collect]
    rows = [compact(c) for c in allc]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    logs = []
    for c in allc:
        f = result_file(*c).parent.parent / "log.txt"
        if f.exists():
            keep = [ln for ln in f.read_text(encoding="utf-8").splitlines()
                    if not ln.startswith(("저장:", "3D 화면:", "수렴 그림:")) and str(ROOT) not in ln]
            logs.append("\n".join(["=== " + "_".join(map(str, c))] + keep) + "\n")
    OUT.with_name("log.txt").write_text("\n".join(logs), encoding="utf-8", newline="\n")
    for r in rows:
        print(f"{r['road']:15s} {r['learn']:4s} {r['method']:8s} seed {r['seed']}: " + ", ".join(
            (f"{q['lap_time']:.1f}" if q["completed"] else "이탈") + ("" if q["success"] or not q["completed"] else "*") for q in r["laps"]))
    print("* 완주했지만 가장자리를 넘음")


if __name__ == "__main__":
    main()
