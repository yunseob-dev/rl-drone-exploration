"""One picture of how the policy design changed, for the video. Owned by drone-dev3.

Four stages (drone-orch, 2026-12-04): step-by-step actions -> choosing among 8 frontier candidates -> choosing
only (return by rule, sel_32) -> choosing by predicted gain (map_32 0%). Every number is computed here from the
evaluation records with evaluate.summarize (the difference against gainlos is the difference of the per-level
mean effective coverage over the same buildings, averaged over the stage's levels) and checked against the value
the result documents give (with the document as source); a value that does not round to the document's value at
the document's precision stops the script.
The stages were measured on different buildings and batteries, which the picture says under each stage.
Writes scene_dir("graphs")/design_history/{design_history.png, numbers.json, meta.json}.
    uv run python scripts/scene_design_history.py
"""
from __future__ import annotations

import json

import scene_common as sc

from drone_rl import contract as c
from drone_rl import plots
from drone_rl.evaluate import load_records, summarize

DPI = 150

# (stage, record base name of the policy, family, seed set, levels, documents' values) — documents are the source.
STAGES = [
    {"key": "stepwise", "title": "1. 한 칸씩 행동",
     "change": "정책이 6방향 이동과 착륙을 직접 고른다.\n귀환도 스스로 배워야 한다.",
     "policy": "ppo_curr_16_p100", "family": "stage2", "seedset": "val", "levels": ["L0.5", "L1.0", "L1.5"],
     "doc": {"return_rate": 0.253, "source": "handoff 261201 3절 (관문 3 불합격)"}},
    {"key": "cand8", "title": "2. 후보 8개 고르기",
     "change": "경계 후보 8개나 귀환을 고른다.\n이동은 규칙, 귀환 시점은 배운다.",
     "policy": "hl_tight_16_p100", "family": "stage2", "seedset": "val", "levels": ["L0.125", "L0.25", "L0.375"],
     "doc": {"diffs": {"L0.125": -9.2, "L0.25": -10.0, "L0.375": -6.8},
             "source": "EXP-04 결과 3절 (hl_tight_16)"}},
    {"key": "select", "title": "3. 고르기만 배움 (sel_32)",
     "change": "갔다가 돌아올 수 있는 후보 16개만 연다.\n귀환은 규칙이 보장한다 (결정 25).",
     "policy": "sel_32_p050", "family": "stage4", "seedset": "val", "levels": ["L0.125", "L0.25", "L0.375"],
     "rl_from": "sel_32_p000",
     "doc": {"mean": 1.19, "rl_from_mean": 0.02, "hyp": {"L0.125": 0.47, "L0.25": 1.56, "L0.375": 1.43},
             "source": "EXP-05 결과 4절, EXP-03 결과 3절"}},
    {"key": "map", "title": "4. 이득 예측으로 고름 (map_32 0%)",
     "change": "후보 주변 지도 조각으로 이득을 예측한다\n(지도학습). 강화학습 전 0%가 판정 대상.",
     "policy": "map_32_p000", "family": "stage4", "seedset": "val", "levels": ["L0.125", "L0.25", "L0.375"],
     "doc": {"mean": 4.35, "hyp_mean": 3.60, "rl_max": 0.48,
             "source": "EXP-07 결과 1절, EXP-03 결과 4절, EXP-08 결과 1절"}},
]


def eff_and_return(base: str, family: str, seedset: str, level: str) -> tuple[float, float, int]:
    # the record name of base (e.g. "map_32_p000") at that family, seed set and level, as contract.record_name builds it
    name = c.record_name("nearest", None, family, seedset, level).replace("nearest", base, 1)
    recs = [r for r in load_records(name) if r.rep == 0]
    s = summarize(recs)
    return s["eff_coverage_mean"], s["return_rate"], s["n"]


def diff_pp(base: str, family: str, seedset: str, level: str) -> float:
    p, _, n_p = eff_and_return(base, family, seedset, level)
    g, _, n_g = eff_and_return("gainlos", family, seedset, level)
    if n_p != n_g:
        raise SystemExit(f"{base} and gainlos have different building counts at {family} {seedset} {level}")
    return (p - g) * 100


def check(what: str, got: float, want: float, digits: int = 2) -> None:
    """got must round to the document's value at the document's precision (`digits` decimals)."""
    if abs(got - want) > 0.5 * 10 ** -digits + 1e-9:
        raise SystemExit(f"{what}: computed {got:+.3f} but the document says {want:+.{digits}f}; stop and tell drone-orch")


def main() -> None:
    out = sc.out_dir("graphs", fake=False) / "design_history"
    out.mkdir(parents=True, exist_ok=True)
    stages, numbers = [], {}
    for st in STAGES:
        fam, ss, lvls, doc = st["family"], st["seedset"], st["levels"], st["doc"]
        per = {lv: diff_pp(st["policy"], fam, ss, lv) for lv in lvls}
        rets = [eff_and_return(st["policy"], fam, ss, lv)[1] for lv in lvls]
        mean = sum(per.values()) / len(per)
        ret = sum(rets) / len(rets)
        diffs = {f"검증 {ss} 50개": mean}
        row = {"per_level_pp": per, "mean_pp": mean, "return_rate": ret, "levels": lvls, "family": fam,
               "seedset": ss, "source": doc["source"]}
        note = ""
        if st["key"] == "stepwise":
            check("stepwise return rate", ret, doc["return_rate"], digits=3)
        if st["key"] == "cand8":
            for lv, v in doc["diffs"].items():
                check(f"cand8 {lv}", per[lv], v, digits=1)
        if st["key"] == "select":
            check("select mean", mean, doc["mean"])
            rl0 = sum(diff_pp(st["rl_from"], fam, ss, lv) for lv in lvls) / len(lvls)
            check("select 0% mean", rl0, doc["rl_from_mean"])
            hyp = {lv: diff_pp(st["policy"], fam, "hyp", lv) for lv in lvls}
            for lv, v in doc["hyp"].items():
                check(f"select hyp {lv}", hyp[lv], v)
            diffs["판정 hyp 200개"] = sum(hyp.values()) / len(hyp)
            row.update(rl_from_mean_pp=rl0, hyp_per_level_pp=hyp)
            note = f"강화학습 몫: 0% {rl0:+.2f} → 50% {mean:+.2f}%p\n(검증, 보였다)"
        if st["key"] == "map":
            check("map mean", mean, doc["mean"])
            hyp = {lv: diff_pp(st["policy"], fam, "hyp", lv) for lv in lvls}
            hyp_mean = sum(hyp.values()) / len(hyp)
            check("map hyp mean", hyp_mean, doc["hyp_mean"])
            diffs["판정 hyp 200개"] = hyp_mean
            row.update(hyp_per_level_pp=hyp, rl_max_pp_doc=doc["rl_max"])
            note = f"강화학습 몫: 확인 못 함\n(EXP-08, 가장 큰 +{doc['rl_max']:.2f}%p)"
        cond = {"stage2": "16칸", "stage4": "32칸"}[fam]
        stages.append({"title": st["title"], "change": st["change"],
                       "condition": f"{cond}, 검증 건물 50개, 배터리 {' · '.join(lvls)}",
                       "source": f"출처: {doc['source']}", "return_rate": ret, "diffs": diffs, "note": note})
        numbers[st["key"]] = row
    fig = plots.design_history(stages, note="단계마다 건물 크기·배터리 수준이 다르다. 차이는 같은 단계 안에서 같은 건물의 gainlos와 비교한 값이다. "
                                            "귀환 성공률은 그 단계의 수준 평균.")
    fig.savefig(out / "design_history.png", dpi=DPI)
    (out / "numbers.json").write_text(json.dumps(numbers, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    c.write_run_meta(out, scene="design_history", stages=[s["key"] for s in STAGES], checked_against="result documents, at their stated precision",
                     outputs=["design_history.png", "numbers.json"])
    print(out)


if __name__ == "__main__":
    main()
