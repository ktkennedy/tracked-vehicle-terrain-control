"""README 의 결과 표를 results/ 의 json 에서 다시 만든다.

    python -m vsim.experiments.tables            README.md 와 README.ko.md 의 표를 고쳐 쓰고, 문장에 쓰인 수치를 출력한다
    python -m vsim.experiments.tables --check    표가 results/ 와 다르면 1 로 끝난다 (파일은 그대로 둔다)

표는 README 안의 <!-- table:이름 --> 과 <!-- /table:이름 --> 사이에 있다. 그 사이는 손으로 고치지 않는다.
표 밖의 문장에 쓰인 수치(예: '34.4 s')는 고쳐 주지 않는다. 대신 끝에 그 값들을 다시 계산해 보여 주므로,
결과가 바뀌면 그 목록과 README 의 문장을 맞춰 본다.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from vsim.tracked.offroad import ROOT

ROOT = Path(ROOT)
READMES = {"en": ROOT / "README.md", "ko": ROOT / "README.ko.md"}
ROADS = {"tracked_hill6": ("6 % course", "6 % 코스"), "tracked_hill12": ("12 % course", "12 % 코스"),
         "offroad_loop": ("Off-road loop, up to 15 %", "비포장 순환로, 최대 15 %")}


def load(*parts):
    return json.loads((ROOT / "results").joinpath(*parts).read_text(encoding="utf-8"))


def md(head, align, rows) -> str:
    line = lambda c: "| " + " | ".join(c) + " |"  # noqa: E731
    return "\n".join([line(head), "|" + "|".join(align) + "|"] + [line(r) for r in rows])


def sec(v: float, ko: bool) -> str:
    return f"{v:.1f}초" if ko else f"{v:.1f} s"


def table_grade(ko: bool, name: str = "grade.json", lap: bool = False) -> str:
    """경사 x (계획, 제어) 조합: 성공 수 / 주행 수, (lap 이면 한 바퀴 시간의 평균,) 그 주행들의 최대 이탈.
    grade.json 은 도로 한계가 작동하지 않는 제어기, grade_edge.json 은 그 자리의 도로 폭을 아는 제어기 (--edge)."""
    rows = load("plan_control", name)
    cases = (("nominal", "nominal"), ("nominal", "learned"), ("learned", "nominal"), ("learned", "learned"))
    out = []
    for g in sorted({r["grade"] for r in rows}):
        cells = []
        for a, b in cases:
            rs = [r for r in rows if r["grade"] == g and (r["plan"], r["control"]) == (a, b)]
            t = [r["lap_time"] for r in rs if r["status"] == "completed"]
            mid = f"{sec(float(np.mean(t)), ko)}, " if lap and len(t) == len(rs) else ("- , " if lap else "")
            c = f"{sum(r['success'] for r in rs)}/{len(rs)}, {mid}{max(r['dev_max'] for r in rs):.2f} m"
            cells.append(f"**{c}**" if (a, b) == cases[-1] else c)
        out.append([f"{100 * g:.0f} %"] + cells)
    head = ["경사", "넣지 않음", "제어기만", "계획만", "계획과 제어기"] if ko else \
        ["Grade", "Neither", "Controller only", "Planner only", "Planner and controller"]
    return md(head, ["---:"] + [":---:"] * 4, out)


def table_learning(ko: bool) -> str:
    """도로 x 난수: 학습 전, 마지막 학습 뒤의 한 바퀴, 남긴 바퀴 (최소 시간 계획 / BO).
    남긴 바퀴 = 도로 안에서 완주한 바퀴 가운데 가장 빠른 것 (learn_road.py 가 최종 계획으로 남긴다). 괄호는 그 바퀴가 학습 몇 번 뒤였는지."""
    rows = load("learning", "learning.json")
    n = len(rows[0]["laps"]) - 1

    def cell(q) -> str:
        if not q["completed"]:
            return "도로 이탈" if ko else "left the road"
        return sec(q["lap_time"], ko) + ("" if q["success"] else (" (가장자리 넘음)" if ko else " (crossed the edge)"))

    def kept(r, bold: bool) -> str:
        k = r.get("best")
        if k is None:
            return "없음" if ko else "none"
        t = sec(r["laps"][k]["lap_time"], ko)
        return (f"**{t}**" if bold else t) + f" ({k})"

    out = []
    for road, names in ROADS.items():
        for i, seed in enumerate(sorted({r["seed"] for r in rows if r["road"] == road})):
            run = {m: next(r for r in rows if (r["road"], r["method"], r["seed"]) == (road, m, seed)) for m in ("plain", "bo")}
            t = {m: r["laps"][r["best"]]["lap_time"] for m, r in run.items() if r.get("best") is not None}
            fast = min(t.values(), default=None)                                         # 남긴 바퀴가 빠른 쪽을 굵게
            out.append([names[ko] if i == 0 else "", str(seed), cell(run["plain"]["laps"][0])] +
                       [c for m in ("plain", "bo") for c in (cell(run[m]["laps"][-1]), kept(run[m], t.get(m) == fast))])
    head = ["도로", "난수", "학습 전", f"최소 시간, {n}번 후", "최소 시간, 남긴 바퀴", f"BO, {n}번 후", "BO, 남긴 바퀴"] if ko else \
        ["Road", "Seed", "Before learning", f"Minimum time, after {n}", "Minimum time, kept", f"BO, after {n}", "BO, kept"]
    return md(head, ["---", ":---:", "---:", "---:", "---:", "---:", "---:"], out)


def table_gp(ko: bool) -> str:
    """GP 를 계획/제어 어디에 넣었나: 성공 수, 평균 한 바퀴 시간(모두 완주했을 때만), 최대 이탈."""
    rows = load("plan_control", "gp.json")
    names = (("ident", "ident", "nowhere", "없음"), ("ident", "ident+gp", "controller", "제어기"),
             ("ident+gp", "ident", "planner", "계획"), ("ident+gp", "ident+gp", "both", "둘 다"))
    out = []
    for a, b, en, kr in names:
        rs = [r for r in rows if (r["plan"], r["control"]) == (a, b)]
        done = all(r["status"] == "completed" for r in rs)
        lap = sec(float(np.mean([r["lap_time"] for r in rs])), ko) if done else ("아래 참고" if ko else "see below")
        out.append([kr if ko else en, f"{sum(r['success'] for r in rs)}/{len(rs)}", lap, f"{max(r['dev_max'] for r in rs):.2f} m"])
    head = ["GP를 쓴 곳", "성공", "한 바퀴", "최대 이탈"] if ko else ["GP used in", "Success", "Lap time", "Largest deviation"]
    return md(head, ["---", ":---:", "---:", "---:"], out)


def table_ident(ko: bool) -> str:
    """추정한 값: 처음 가정, 잡음 난수별 추정의 범위, 가상 실차의 값."""
    rows = load("plan_control", "ident.json")
    first, plant = (next(r for r in rows if r["name"] == n) for n in ("first guess", "plant"))
    est = [r for r in rows if r["name"] == "identified"]
    to = "~" if ko else " to "

    def line(name, key, fmt, unit="", scale=1.0, fmt0="g"):
        lo, hi = (scale * f(r[key] for r in est) for f in (min, max))
        return [name, f"{scale * first[key]:{fmt0}}{unit}", f"{lo:{fmt}}{to}{hi:{fmt}}{unit}", f"{scale * plant[key]:{fmt0}}{unit}"]

    out = [line("궤도 한 줄의 최대 추진력" if ko else "Thrust limit of one track", "F_max", ".1f", " kN", fmt0=".1f"),
           line("선회 저항 $\\mu_t$" if ko else "Turning resistance $\\mu_t$", "mu_t", ".2f"),
           line("주행 저항 $f_r$" if ko else "Rolling resistance $f_r$", "f_r", ".3f"),
           line("오른쪽 궤도 마모" if ko else "Right-track wear", "wear", ".1f", " %", 100.0)]
    head = ["", "처음 추측", f"추정 (잡음 {len(est)}가지)", "가상 실차"] if ko else ["", "First guess", f"Identified ({len(est)} seeds)", "Plant"]
    return md(head, ["---", "---:", "---:", "---:"], out)


TABLES = dict(grade=table_grade, grade_edge=lambda ko: table_grade(ko, "grade_edge.json", lap=True), learning=table_learning,
              gp=table_gp, ident=table_ident)


def rewrite(text: str, ko: bool) -> str:
    for name, make in TABLES.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(\n<!-- /table:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"README 에 <!-- table:{name} --> ... <!-- /table:{name} --> 자리가 없다.")
        text = pat.sub(lambda m, t=make(ko): f"{m.group(1)}\n{t}\n{m.group(2)}", text)
    return text


def prose_numbers() -> None:
    """README 의 문장에 쓰인 수치를 results/ 에서 다시 계산해 보여 준다."""
    mean = lambda v: float(np.mean(list(v)))  # noqa: E731
    g, le = load("plan_control", "grade.json"), load("learning", "learning.json")
    both = (("", "계획만 따라가는 제어기"), ("_edge", "도로 폭을 아는 제어기 (--edge)"))
    how = lambda r: "성공" if r["success"] else ("실패: 도로 이탈" if r["status"] != "completed" else  # noqa: E731
                                                f"실패: 완주 {r['lap_time']:.1f} s, 가장자리 {r['edge_margin_min']:+.2f} m")
    pick = lambda grade, a, b: [r for r in g if abs(r["grade"] - grade) < 1e-9 and (r["plan"], r["control"]) == (a, b)]  # noqa: E731
    print("\n문장에 쓰인 수치 (README 의 Results 절과 맞춰 본다)")
    print(f"  경사 6 %, 한 바퀴 평균: 제어기만 {mean(r['lap_time'] for r in pick(0.06, 'nominal', 'learned')):.1f} s, "
          f"둘 다 {mean(r['lap_time'] for r in pick(0.06, 'learned', 'learned')):.1f} s")
    ge = load("plan_control", "grade_edge.json")
    for (a, b), nm in zip((("nominal", "nominal"), ("nominal", "learned"), ("learned", "nominal"), ("learned", "learned")),
                          ("넣지 않음", "제어기만", "계획만", "둘 다")):
        rs = [r for r in ge if abs(r["grade"] - 0.12) < 1e-9 and (r["plan"], r["control"]) == (a, b)]
        print(f"  경사 12 %, 도로 폭을 아는 제어기 (--edge), {nm}: 한 바퀴 " + ", ".join(f"{r['lap_time']:.1f}" for r in rs) +
              f" s, 최대 이탈 {max(r['dev_max'] for r in rs):.2f} m, 가장자리 여유 최소 {min(r['edge_margin_min'] for r in rs):.2f} m")
    same = [abs(o["lap_time"] - r["lap_time"]) < 0.005 and abs(o["dev_max"] - r["dev_max"]) < 0.005
            for o, r in zip(g, ge) if o["status"] == "completed" and o["edge_margin_min"] > 0.15]
    print(f"  두 제어기의 결과가 같은 주행 (이전 제어기에서 가장자리 여유 0.15 m 초과로 완주한 것): {sum(same)}/{len(same)}")
    for tag, ctrl in both:
        print(f"  [{ctrl}]")
        sp, gp, en = (load(*p) for p in (("plan_control", f"speed{tag}.json"), ("plan_control", f"gp{tag}.json"), ("energy", f"energy{tag}.json")))
        slow = [r for r in sp if r.get("v_max") == 3.0]
        print("    경사 9 %, 최고 속도 3 m/s 로 낮춘 이론 계획의 최대 이탈: " + ", ".join(f"{r['control']} 제어 {r['dev_max']:.2f} m" for r in slow))
        eta = sorted((r["eta"], how(r)) for r in sp if r.get("eta") is not None)
        print("    경사 9 %, 둘 다 고침, 추진력 예산별: " + ", ".join(f"{100 * e:.0f} % {h}" for e, h in eta))
        gg = [r for r in gp if (r["plan"], r["control"]) == ("ident+gp", "ident+gp")]
        print(f"    GP 를 계획과 제어기 둘 다에: {sum(r['success'] for r in gg)}/{len(gg)} ({', '.join(how(r) for r in gg)}), "
              f"최대 이탈 {max(r['dev_max'] for r in gg):.2f} m")
        for grade in sorted({r["grade"] for r in en}):
            at = lambda lam, key: [r[key] for r in en if r["grade"] == grade and r["lam"] == lam and r["success"]]  # noqa: E731
            fail = [lam for lam in sorted({r["lam"] for r in en}) if any(not r["success"] for r in en if r["grade"] == grade and r["lam"] == lam)]
            print(f"    에너지, 경사 {100 * grade:.0f} %: lambda 3 은 0 에 비해 한 바퀴 {mean(at(3.0, 'lap_time')) - mean(at(0.0, 'lap_time')):+.2f} s, "
                  f"손실 {100 * (mean(at(3.0, 'loss')) / mean(at(0.0, 'loss')) - 1):+.1f} %, 실패가 나온 lambda: {fail or '없음'}")
    drove = [r for p in (("plan_control", "grade_edge.json"), ("plan_control", "speed_edge.json"), ("plan_control", "gp_edge.json"),
                         ("energy", "energy_edge.json")) for r in load(*p) if "edge_margin_min" in r]
    over = [r for r in drove if r["edge_margin_min"] < 0.0]
    print(f"  도로 폭을 아는 제어기 (--edge) 로 달린 {len(drove)}번 (학습 반복은 빼고) 가운데 차체가 가장자리를 넘은 것 {len(over)}번: "
          f"도로 이탈 {sum(r['status'] != 'completed' for r in over)}번, 완주한 주행에서 가장 많이 넘은 것 "
          f"{max((-r['edge_margin_min'] for r in over if r['status'] == 'completed'), default=0.0):.2f} m")
    every = [q for r in le for q in r["laps"]]
    print(f"  학습 반복: {len(every)}바퀴 가운데 도로 안에서 완주한 것 {sum(q['success'] for q in every)}바퀴, "
          f"완주한 바퀴의 가장자리 여유 최소 {min(q['edge_margin_min'] for q in every if q['completed']):.3f} m")
    for r in le:
        laps = r["laps"]
        txt = ", ".join(("이탈" if not q["completed"] else f"{q['lap_time']:.1f}" + ("" if q["success"] else "*")) for q in laps)
        extra = ""
        if r["method"] == "bo":
            at = [q["bo"]["best_at"] for q in laps if "bo" in q]
            extra = f" | 가장 좋은 후보가 나온 번째 {at}, 최대 이탈 {max(q['dev_max'] for q in laps[1:]):.1f} m, " \
                    f"가장자리 여유 최소 {min(q['edge_margin_min'] for q in laps[1:] if q['completed']):.2f} m"
        k = r.get("best")
        keep = "남긴 바퀴 없음" if k is None else f"남긴 바퀴 {k}번 후 {laps[k]['lap_time']:.1f}"
        print(f"  학습 {r['road']:15s} {r['method']:5s} 난수 {r['seed']}: {txt} | {keep}{extra}")
    print("  (* 완주했지만 가장자리를 넘음. 학습 줄은 학습 전, 1번 후, 2번 후, ... 의 한 바퀴 시간 [s]. 남긴 바퀴 = 도로 안에서 가장 빨랐던 바퀴)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="고치지 않고, 표가 results/ 와 같은지만 본다")
    a = ap.parse_args(argv)
    stale = []
    for lang, path in READMES.items():
        old = path.read_text(encoding="utf-8")
        new = rewrite(old, lang == "ko")
        if new != old:
            stale.append(path.name)
            if not a.check:
                path.write_text(new, encoding="utf-8", newline="\n")
    if a.check:
        print("표가 results/ 와 다르다: " + ", ".join(stale) + " (python -m vsim.experiments.tables 로 고친다)" if stale else "표가 results/ 와 같다.")
        return 1 if stale else 0
    print("고친 파일: " + ", ".join(stale) if stale else "표는 이미 results/ 와 같다.")
    prose_numbers()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
