"""같은 도로에서 학습을 5번 반복할 때, 계획을 베이지안 최적화로 고르는 것과 고르지 않는 것의 비교.

    python -m vsim.experiments.learning                 도로 3 x 방법 2 x 잡음 2 = learn_road.py 12번 (4코어에서 약 40분)
    python -m vsim.experiments.learning --jobs 1        한 번에 하나씩

learn_road.py 를 조건마다 runs/learning/<도로>_<방법>_<잡음>/ 에서 돌리고 results/learning/ 의 learning.json 과 log.txt 에 모은다.
이미 끝난 조건은 다시 돌리지 않는다 (다시 하려면 그 폴더를 지운다).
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
ROADS = ("tracked_hill6", "tracked_hill12", "offroad_loop")
METHODS = {"plain": (), "bo": ("--bo",)}
SEEDS = (0, 1)
WORK = ROOT / "runs" / "learning"
OUT = ROOT / "results" / "learning" / "learning.json"


def result_file(road: str, method: str, seed: int) -> Path:
    return WORK / f"{road}_{method}_{seed}" / "runs" / (f"learn_{road}" + ("_bo" if method == "bo" else "") + ".json")


def run(case) -> None:
    road, method, seed = case
    f = result_file(*case)
    if f.exists():
        return
    cwd = f.parent.parent
    cwd.mkdir(parents=True, exist_ok=True)
    with open(cwd / "log.txt", "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, str(ROOT / "learn_road.py"), str(ROOT / "maps" / road), *METHODS[method], "--seed", str(seed), "--no-open"],
                       cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    print("끝:", *case, flush=True)


def compact(case) -> dict:
    """그림과 표에 쓰는 값만 남긴다."""
    d = json.loads(result_file(*case).read_text(encoding="utf-8"))
    laps = []
    for q in d["laps"]:
        if q["label"].startswith("최종"):             # 가장 좋았던 바퀴를 다시 실은 것 (learn_road.py). 번호는 d["best"]
            continue
        m = q["metrics"]
        done = m["status"] == "completed"
        r = dict(completed=done, success=bool(done and m["edge_margin_min"] >= 0), lap_time=m["lap_time"] if done else None,
                 dev_max=m["dev_max"], edge_margin_min=m["edge_margin_min"])
        if "bo" in q:
            r["bo"] = {k: q["bo"][k] for k in ("n_init", "y", "first", "best", "best_at", "lap_best", "wall_s")}
        laps.append(r)
    return dict(road=case[0], method=case[1], seed=case[2], laps=laps, best=d.get("best"))


def combined_log(case) -> str:
    """조건 하나의 화면 출력. 파일 위치를 알리는 줄은 뺀다 (공개하는 기록에 내 컴퓨터의 폴더 이름이 들어가지 않게)."""
    text = (result_file(*case).parent.parent / "log.txt").read_text(encoding="utf-8")
    keep = [ln for ln in text.splitlines() if not ln.startswith(("저장:", "3D 화면:", "수렴 그림:")) and str(ROOT) not in ln]
    return "\n".join(["=== " + "_".join(map(str, case))] + keep) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4, help="동시에 돌리는 수 (코어 수 이하)")
    a = ap.parse_args()
    cases = [(r, m, s) for r in ROADS for m in METHODS for s in SEEDS]
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(run, cases))
    rows = [compact(c) for c in cases]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    OUT.with_name("log.txt").write_text("\n".join(combined_log(c) for c in sorted(cases, key=lambda c: "_".join(map(str, c)))),
                                        encoding="utf-8", newline="\n")
    for r in rows:
        print(f"{r['road']:15s} {r['method']:5s} seed {r['seed']}: " + ", ".join(
            (f"{q['lap_time']:.1f}" if q["completed"] else "이탈") + ("" if q["success"] or not q["completed"] else "*") for q in r["laps"]))
    print("* 완주했지만 가장자리를 넘음")


if __name__ == "__main__":
    main()
