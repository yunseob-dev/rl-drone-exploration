"""Graph 3 "learning curves" in two panels (video-plan.md, 2026-12-04). Owned by drone-dev3.

Left: return rate during training of the step-by-step policy (ppo_curr_16) and the frontier-point policy
(hl_curr_16), promotions marked. The two logs count different things in global_step (primitive moves vs
decisions), so the left x axis is completed episodes, which both logs have.
Right: the training window's effective coverage of sel_32's three seeds (x = decisions), the validation
checkpoint points 0 / 25 / 50 / 100% (the selection value: mean effective coverage over L0.25, L0.625, L1.0 on the
50 validation buildings, computed from the records with evaluate.summarize, x = the checkpoint's num_timesteps)
and gainlos's value on the same buildings and levels. map_32 is not drawn.
Every number that a result document gives is checked against it (EXP-05 7.3 and 7.5, the handoff of 2026-12-01
for hl_curr_16's promotion); a mismatch stops the script.
Writes scene_dir("graphs")/learning_curves/{g3_learning_curves.png, numbers.json, meta.json}.
    uv run python scripts/scene_graph3.py
"""
from __future__ import annotations

import csv
import json
import math

import scene_common as sc

from drone_rl import contract as c
from drone_rl import plots
from drone_rl.evaluate import load_records, summarize

DPI = 150
POINT_SPREAD = 0.012  # horizontal offset between the seeds' checkpoint points, as a share of the training length
LEFT_RUNS = {"한 칸씩 행동 (ppo_curr_16)": "ppo_curr_16", "탐사 지점 고르기 (hl_curr_16)": "hl_curr_16"}
RIGHT_RUNS = {"sel_32 (seed 0)": "sel_32", "sel_32_s1 (seed 1)": "sel_32_s1", "sel_32_s2 (seed 2)": "sel_32_s2"}
SELECT_LEVELS = ("L0.25", "L0.625", "L1.0")  # the selection value's levels (EXP-03 5절, EXP-05 7.5)
# Documents' values (the source of every check).
DOC_SELECT = {"sel_32": (0.8769, 0.8785, 0.8827, 0.8816), "sel_32_s1": (0.8782, 0.8779, 0.8785, 0.8826),
              "sel_32_s2": (0.8785, 0.8755, 0.8804, 0.8781)}  # EXP-05 결과 7.5, 0 / 25 / 50 / 100%
DOC_GAINLOS = {"L0.25": 0.6455, "L0.625": 0.9860, "L1.0": 0.9993}  # EXP-05 결과 7.3
DOC_HL_PROMOTION_DECISIONS = 1784  # handoff 261201 4절, EXP-04 결과 3절
SOURCES = ["EXP-05 결과 7.3·7.5", "docs/dev/handoff/261201_first-training-results.md 4절", "EXP-04 결과 3절"]


def read_log(run: str) -> list[dict]:
    with open(c.train_log_path(run), newline="") as fh:
        return list(csv.DictReader(fh))


def num(v: str) -> float:
    return math.nan if v in ("", None) else float(v)


def series(rows, xkey: str, ykey: str) -> dict:
    xs, ys, prom, prev = [], [], [], None
    for r in rows:
        if prev is not None and r["curriculum_stage"] != prev:
            prom.append(num(r[xkey]))
        prev = r["curriculum_stage"]
        y = num(r[ykey])
        if not math.isnan(y):
            xs.append(num(r[xkey]))
            ys.append(y)
    return {"x": xs, "y": ys, "promotions": prom}


def promotion_bracket(rows) -> tuple[float, float]:
    """(global_step of the last row before the first promotion, global_step of the first row after it)."""
    for a, b in zip(rows, rows[1:]):
        if a["curriculum_stage"] != b["curriculum_stage"]:
            return num(a["global_step"]), num(b["global_step"])
    raise SystemExit("no promotion in the log")


def mean_eff(base: str, level: str) -> float:
    name = c.record_name("nearest", None, "stage4", "val", level).replace("nearest", base, 1)
    return summarize([r for r in load_records(name) if r.rep == 0])["eff_coverage_mean"]


def check(what: str, got: float, want: float, digits: int = 4) -> None:
    if abs(got - want) > 0.5 * 10 ** -digits + 1e-12:
        raise SystemExit(f"{what}: computed {got:.6f} but the document says {want}; stop and tell drone-orch")


def main() -> None:
    out = sc.out_dir("graphs", fake=False) / "learning_curves"
    out.mkdir(parents=True, exist_ok=True)
    numbers = {"left": {}, "right": {}}

    left = {}
    for lab, run in LEFT_RUNS.items():
        rows = read_log(run)
        left[lab] = series(rows, "episodes", "return_rate")
        lo, hi = promotion_bracket(rows)
        numbers["left"][run] = {"promotion_episodes": left[lab]["promotions"], "promotion_global_step_between": [lo, hi],
                                "last_return_rate": left[lab]["y"][-1], "episodes": num(rows[-1]["episodes"]),
                                "global_step_last": num(rows[-1]["global_step"])}
        if run == "hl_curr_16" and not lo < DOC_HL_PROMOTION_DECISIONS <= hi:
            raise SystemExit(f"hl_curr_16 promotion between {lo} and {hi} decisions, the document says "
                             f"{DOC_HL_PROMOTION_DECISIONS}; stop and tell drone-orch")

    gl = {lv: mean_eff("gainlos", lv) for lv in SELECT_LEVELS}
    for lv, v in DOC_GAINLOS.items():
        check(f"gainlos {lv}", gl[lv], v)
    gainlos_value = sum(gl.values()) / len(gl)

    right, points = {}, {}
    total = max(json.loads(c.checkpoint_path(run, c.CHECKPOINT_PCTS[-1]).with_suffix(".json").read_text())["num_timesteps"]
                for run in RIGHT_RUNS.values())
    for i, (lab, run) in enumerate(RIGHT_RUNS.items()):
        shift = (i - (len(RIGHT_RUNS) - 1) / 2) * POINT_SPREAD * total  # seeds side by side at each checkpoint
        right[lab] = series(read_log(run), "global_step", "eff_coverage_mean")
        pts = []
        for k, pct in enumerate(c.CHECKPOINT_PCTS):
            value = sum(mean_eff(f"{run}_p{pct:03d}", lv) for lv in SELECT_LEVELS) / len(SELECT_LEVELS)
            check(f"{run} {pct}% selection value", value, DOC_SELECT[run][k])
            meta = json.loads(c.checkpoint_path(run, pct).with_suffix(".json").read_text())
            pts.append((float(meta["num_timesteps"]) + shift, value, f"{pct}%" if i == len(RIGHT_RUNS) // 2 else ""))
        points[lab] = pts
        numbers["right"][run] = {"checkpoints": [{"pct": pct, "decisions": p[0] - shift, "selection_value": p[1]}
                                                 for pct, p in zip(c.CHECKPOINT_PCTS, pts)],
                                 "window_last_eff": right[lab]["y"][-1]}
    numbers["gainlos_selection_value"] = gainlos_value
    numbers["gainlos_per_level"] = gl

    fig = plots.learning_panels(
        left, right, left_xlabel="끝난 판 수 (두 학습의 global_step 단위가 달라 판으로 맞춤)", left_ylabel="귀환 성공률 (최근 100판)",
        right_xlabel="결정 수 (학습 step)", right_ylabel="유효 탐사율",
        right_points=points, right_line=(f"gainlos 검증 값 {gainlos_value:.4f}", gainlos_value),
        left_title="귀환을 배우는가: 16칸, 학습 중 (확률적)",
        right_title="sel_32 세 seed: 선: 학습 창 (최근 100판, 확률적) / 점: 검증 체크포인트",
        note=f"점과 gainlos 선 = 검증 건물 50개, 결정적, {' · '.join(SELECT_LEVELS)} 평균 (고르기 값). "
             "선 = 학습 중 32칸, 배터리 L0.125~L0.75. 체크포인트 점은 seed끼리 조금 옆으로 띄웠다. map_32는 그리지 않는다.")
    fig.savefig(out / "g3_learning_curves.png", dpi=DPI)
    (out / "numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    c.write_run_meta(out, scene="graph3_learning_curves", left_runs=list(LEFT_RUNS.values()),
                     right_runs=list(RIGHT_RUNS.values()), select_levels=list(SELECT_LEVELS), sources=SOURCES,
                     left_x="episodes", right_x="global_step (decisions)", outputs=["g3_learning_curves.png", "numbers.json"])
    print(out)


if __name__ == "__main__":
    main()
