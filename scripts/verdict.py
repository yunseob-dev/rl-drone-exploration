"""EXP-03: the hypothesis verdict, PPO policy against the strongest rule-based baseline under a tight battery.

Design: docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md (sections 4, 9 and 10).
Results: contract.exp_dir("exp03_rl-vs-frontier") / verdict.json and diffs_<level>_<seedset>.csv; per-episode records
in eval_records_path(record_name(...)).

    uv run python scripts/verdict.py --run ppo_curr_32 --pct 100 --workers 4
    uv run python scripts/verdict.py --report     # markdown tables for the results document (summary.md)

Default levels (design section 5, decision 18): the verdict at the tight levels L0.125, L0.25, L0.375 (one verdict
per level), and the same set of methods at L0.5, L0.75, L1.0 for the battery curve only (no verdict).

Rules this script enforces:
- It refuses to run unless the design document's "고정 상태" line carries a fixing date and commit.
- The hypothesis seeds are measured once: a batch whose records already exist is read back, never rolled again or
  overwritten. A crashed run can therefore be restarted without measuring anything twice.
- Round 1 uses `hyp` (200 buildings). Only a "deferred" verdict triggers round 2, on `hypx` (800 buildings) alone,
  never pooled with round 1; if round 2 is deferred too, the result is "not_confirmed" (design 10.1).
- conditions (design 10.2) come from: EXP-02 headroom.csv (headroom_ok), the gate-4 validation records of the chosen
  checkpoint (policy_return_ok), and the rule-based records measured here (rule_return_ok).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from drone_rl import contract as c
from drone_rl import evaluate as ev

EXP = "exp03_rl-vs-frontier"
EXP02 = "exp02_baseline-headroom"
FAMILY = "stage4"
HEADROOM_MIN = 0.05  # design 10.2 row 1: some EXP-02 level with headroom >= 5%p
POLICY_RETURN_MIN = 0.8  # design 10.2 row 2: validation return rate of the chosen checkpoint at stage 4
ROUND_SEEDSETS = ("hyp", "hypx")  # design 10.1: round 1, and round 2 only after "deferred"
VERDICT_LEVELS = ("L0.125", "L0.25", "L0.375")  # design section 5: "빠듯한 조건", judged one by one
CURVE_LEVELS = ("L0.5", "L0.75", "L1.0")  # design section 5: the rest of the curve, measured but never judged
NOT_CONFIRMED = "not_confirmed"  # round 2 deferred as well: "차이를 확인하지 못했다"


def design_path() -> Path:
    from drone_rl.core import repo_root

    return repo_root() / "docs/research/03.Experiments/EXP-03_rl-vs-frontier/00_실험_설계.md"


def fixed_state(path: Path) -> tuple[bool, str]:
    """(fixed, the line). Fixed means the "고정 상태" line is not a draft and names a date and a commit."""
    line = next((ln for ln in path.read_text(encoding="utf-8").splitlines() if "고정 상태" in ln), "")
    has_date = re.search(r"\d{4}-\d{2}-\d{2}", line) is not None
    has_commit = re.search(r"`[0-9a-f]{7,40}`", line) is not None
    return has_date and has_commit and "초안" not in line, line.strip()


def stage4_levels() -> tuple[float, float, float]:
    lo, hi = c.stage(4)["levels"]
    return lo, (lo + hi) / 2, hi


def level_tag(spec: str) -> str:
    """'L0.25' -> 'L0250', the battery part of record_name."""
    return c.record_name("nearest", None, FAMILY, "hyp", spec).rsplit("_", 1)[-1]


# --- conditions (design 10.2)

def headroom_condition() -> tuple[bool, dict]:
    path = c.exp_dir(EXP02) / "headroom.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["family"] == FAMILY]
    if not rows:
        raise RuntimeError(f"no {FAMILY} rows in {path}")
    best = max(rows, key=lambda r: float(r["mean_diff"]))
    return float(best["mean_diff"]) >= HEADROOM_MIN, {
        "source": str(path.relative_to(c.OUTPUT_ROOT)),
        "max_mean_diff": float(best["mean_diff"]), "at_level": float(best["level"]), "threshold": HEADROOM_MIN}


def strongest_rule(level: float) -> str:
    path = c.exp_dir(EXP02) / "headroom.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["family"] == FAMILY and abs(float(r["level"]) - level) < 1e-9:
                return r["strongest_rule"]
    raise RuntimeError(f"EXP-02 has no {FAMILY} headroom row at level {level}")


def policy_return_condition(run: str, pct: int) -> tuple[bool, dict]:
    """Gate 4: return rate of ppo:<run>:<pct> on the val buildings of stage 4, mean over the three stage-4 levels."""
    rates, names = [], []
    for level in stage4_levels():
        name = c.record_name("ppo", run, FAMILY, "val", f"L{level:g}", pct=pct)
        path = c.eval_records_path(name)
        if not path.exists():
            raise RuntimeError(f"gate-4 validation records are missing: {path}")
        rates.append(ev.summarize(ev.load_records(name))["return_rate"])
        names.append(name)
    mean = sum(rates) / len(rates)
    return mean >= POLICY_RETURN_MIN, {"records": names, "return_rates": rates, "mean": mean,
                                       "threshold": POLICY_RETURN_MIN}


def rule_return_condition(rule_records: dict[str, list[c.EpisodeRecord]]) -> tuple[bool, dict]:
    rates = {name: ev.summarize(recs)["return_rate"] for name, recs in sorted(rule_records.items())}
    return all(r == 1.0 for r in rates.values()), {"return_rates": rates}


# --- measurement

def get_or_roll(spec: str, seedset: str, battery: str, workers: int, base: dict) -> tuple[str, list[c.EpisodeRecord]]:
    """Records of one batch: read back if they already exist (measured once), else rolled and saved."""
    method, run, pct = ev.parse_policy_spec(spec)
    name = c.record_name(method, run, FAMILY, seedset, battery, pct=pct)
    if c.eval_records_path(name).exists():
        print(f"reading {name} (already measured)")
        return name, ev.load_records(name)
    print(f"rolling {name}")
    recs = ev.run_batch(spec, FAMILY, seedset, battery, workers=workers)
    ev.save_batch(recs, spec, FAMILY, seedset, battery, meta_base=base, workers=workers, experiment=EXP)
    return name, recs


def round_entry(seedset: str, verdict: dict) -> dict:
    return {"seedset": seedset, **{k: v for k, v in verdict.items() if k != "diffs"}}


def decide_level(fetch, rule: str, policy_spec: str, conditions_fn, *, min_diff: float, alpha: float) -> dict:
    """Design 10.1 for one level. fetch(spec, seedset) -> records; conditions_fn() -> the conditions dict (read
    after the rule records of the round exist). Returns {"rule", "rounds", "final", "diffs": {seedset: diffs}}."""
    rounds, diffs = [], {}
    for seedset in ROUND_SEEDSETS:
        policy = fetch(policy_spec, seedset)
        rule_recs = fetch(rule, seedset)
        v = ev.paired_verdict(policy, rule_recs, min_diff=min_diff, alpha=alpha, conditions=conditions_fn())
        rounds.append(round_entry(seedset, v))
        diffs[seedset] = v["diffs"]
        if v["verdict"] != "deferred":
            return {"rule": rule, "rounds": rounds, "final": v["verdict"], "diffs": diffs}
    return {"rule": rule, "rounds": rounds, "final": NOT_CONFIRMED, "diffs": diffs}


def section4_specs(policy_spec: str, shield_spec: str, rule: str) -> list[str]:
    """Design section 4: policy, strongest rule, nearest (dropped when it is the rule), random, oracle, shield."""
    return list(dict.fromkeys([policy_spec, rule, "nearest", "random", "oracle", shield_spec]))


def run_verdict(run: str, pct: int, levels=VERDICT_LEVELS, *, curve_levels=CURVE_LEVELS, workers: int = 4,
                rules: dict | None = None, min_diff: float = 0.03, alpha: float = 0.05,
                design: Path | None = None) -> dict:
    fixed, line = fixed_state(design or design_path())
    if not fixed:
        raise RuntimeError(f"EXP-03 criteria are not fixed yet (design doc line: {line!r}); nothing is measured")
    base = c.run_meta()
    if base["dirty"]:
        raise RuntimeError("code differs from the commit (dirty): commit first, the hypothesis seeds are measured once")
    policy_spec, shield_spec = f"ppo:{run}:{pct}", f"ppo+shield:{run}:{pct}"
    headroom_ok, headroom_src = headroom_condition()
    policy_ok, policy_src = policy_return_condition(run, pct)
    rule_records: dict[str, list[c.EpisodeRecord]] = {}

    def fetch(spec: str, seedset: str, battery: str) -> list[c.EpisodeRecord]:
        name, recs = get_or_roll(spec, seedset, battery, workers, base)
        if ev.parse_policy_spec(spec)[0] in ev.RULE_METHODS:
            rule_records[name] = recs
        return recs

    def conditions() -> dict:
        rule_ok, _ = rule_return_condition(rule_records)
        return {"headroom_ok": headroom_ok, "policy_return_ok": policy_ok, "rule_return_ok": rule_ok}

    out = {"commit": base["commit"], "levels": {}, "criteria": {"min_diff": min_diff, "alpha": alpha,
                                                                "design_fixed": line}}
    all_diffs = {}
    for battery in levels:
        level = float(battery[1:])
        rule = (rules or {}).get(battery) or strongest_rule(level)
        # design section 4: the whole set on hyp (only the policy and the rule are needed for the verdict)
        for spec in section4_specs(policy_spec, shield_spec, rule):
            fetch(spec, "hyp", battery)
        res = decide_level(lambda spec, ss: fetch(spec, ss, battery), rule, policy_spec, conditions,
                           min_diff=min_diff, alpha=alpha)
        tag = level_tag(battery)
        all_diffs[tag] = res.pop("diffs")
        out["levels"][tag] = res
    curve = {}
    for battery in curve_levels:  # the battery curve: measured on hyp, never judged
        rule = (rules or {}).get(battery) or strongest_rule(float(battery[1:]))
        names = []
        for spec in section4_specs(policy_spec, shield_spec, rule):
            fetch(spec, "hyp", battery)
            method, run_, pct_ = ev.parse_policy_spec(spec)
            names.append(c.record_name(method, run_, FAMILY, "hyp", battery, pct=pct_))
        curve[level_tag(battery)] = names
    out["curve"] = curve
    rule_ok, rule_src = rule_return_condition(rule_records)
    out["conditions"] = {"headroom_ok": headroom_ok, "policy_return_ok": policy_ok, "rule_return_ok": rule_ok,
                         "sources": {"headroom_ok": headroom_src, "policy_return_ok": policy_src,
                                     "rule_return_ok": rule_src}}
    out = {k: out[k] for k in ("commit", "conditions", "levels", "criteria", "curve")}  # design 9.7 order first
    d = c.exp_dir(EXP)
    d.mkdir(parents=True, exist_ok=True)
    for tag, by_set in all_diffs.items():
        for seedset, diffs in by_set.items():
            with (d / f"diffs_{tag}_{seedset}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(("seed", "diff"))
                w.writerows(diffs)
    (d / "verdict.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (d / "meta.json").write_text(json.dumps({**base, "run": run, "pct": pct, "levels": list(levels),
                                             "curve_levels": list(curve_levels), "workers": workers,
                                             "min_diff": min_diff, "alpha": alpha}, ensure_ascii=False, indent=2,
                                            default=str) + "\n", encoding="utf-8")
    return out


# --- report: verdict.json + hyp records -> markdown tables for the results document

METHOD_LABEL = {"ppo": "정책 (PPO)", "ppo+shield": "정책 + 귀환 마스크", "random": "무작위", "nearest": "가까운 경계",
                "gain": "이득 ÷ 거리", "gainlos": "이득 ÷ 거리 (가림)", "oracle": "지도를 아는 탐욕"}


def _f(v, fmt=".4f") -> str:
    return "-" if v is None else format(v, fmt)


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
        ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def report_markdown() -> str:
    """Markdown tables for EXP-03 01_결과_및_결정사항.md from exp_dir/verdict.json, meta.json and the hyp records."""
    d = c.exp_dir(EXP)
    v = json.loads((d / "verdict.json").read_text(encoding="utf-8"))
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    run, pct = meta["run"], meta["pct"]
    lines = [f"측정 커밋 `{v['commit'][:7]}`, 정책 `ppo:{run}:{pct}`, 건물 묶음 `{FAMILY}`. "
             f"판정 기준: min_diff {v['criteria']['min_diff']}, alpha {v['criteria']['alpha']}.", "",
             "### 판정", ""]
    rows = []
    for tag, lv in v["levels"].items():
        for r in lv["rounds"]:
            rows.append((tag, lv["rule"], r["seedset"], r["n"], _f(r["mean_policy"]), _f(r["mean_rule"]),
                         _f(r["mean_diff"], "+.4f"), f"{r['n_pos']} / {r['n_neg']} / {r['n_tie']}", _f(r["p"], ".4g"),
                         r["verdict"], lv["final"]))
    lines += _table(("수준", "규칙 (강)", "seed 묶음", "n", "정책", "규칙", "차이", "이김 / 짐 / 같음", "p", "판정",
                     "최종"), rows)
    cond, src = v["conditions"], v["conditions"]["sources"]
    lines += ["", "### 판정의 조건 (10.2)", ""]
    lines += _table(("조건", "값", "근거"), [
        ("넘을 여지 5%p 이상 (EXP-02)", cond["headroom_ok"],
         f"최대 {src['headroom_ok']['max_mean_diff']:.4f} (L{src['headroom_ok']['at_level']:g})"),
        ("정책 검증 귀환 성공률 80% 이상 (관문 4)", cond["policy_return_ok"],
         f"평균 {src['policy_return_ok']['mean']:.3f} ("
         + ", ".join(f"{x:.3f}" for x in src["policy_return_ok"]["return_rates"]) + ")"),
        ("규칙 기반 귀환 성공률 100%", cond["rule_return_ok"],
         f"{sum(1 for x in src['rule_return_ok']['return_rates'].values() if x == 1.0)} / "
         f"{len(src['rule_return_ok']['return_rates'])} 묶음 100%"),
    ])
    lines += ["", "### 방법별 성적 (가설 판정 seed `hyp`)", ""]
    rows = []
    tags = list(v["levels"]) + list(v.get("curve", {}))
    for tag in tags:
        rule = v["levels"][tag]["rule"] if tag in v["levels"] else None
        names = v.get("curve", {}).get(tag) or [
            c.record_name(*ev.parse_policy_spec(spec)[:2], FAMILY, "hyp", f"L{int(tag[1:]) / 1000:g}",
                          pct=ev.parse_policy_spec(spec)[2])
            for spec in section4_specs(f"ppo:{run}:{pct}", f"ppo+shield:{run}:{pct}", rule)]
        for name in names:
            recs = ev.load_records(name)
            s = ev.summarize(recs)
            method = recs[0].method
            rows.append((tag, METHOD_LABEL.get(method, method) + (" ← 비교 상대" if method == rule else ""),
                         s["n"], _f(s["eff_coverage_mean"]),
                         f"{s['return_rate']:.3f} [{s['return_ci_low']:.3f}, {s['return_ci_high']:.3f}]",
                         _f(s["coverage_success_mean"]), _f(s["battery_left_median"], ".1f"),
                         f"{s['fail_returning']} / {s['fail_exploring']}"))
    lines += _table(("수준", "방법", "판 수", "유효 탐사율", "귀환 성공률 [95% CI]", "돌아온 판 탐사율",
                     "남은 배터리 중앙값", "실패: 돌아오다 / 탐사하다"), rows)
    lines += ["", "판정 수준 밖의 수준(곡선)은 판정하지 않는다. 값은 `verdict.json`과 "
              "`outputs/eval/*_stage4_hyp_*`에서 만든 것이다 (측정)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="training run of the chosen checkpoint")
    ap.add_argument("--pct", type=int, help="checkpoint percent chosen on val (design section 5)")
    ap.add_argument("--report", action="store_true",
                    help="measure nothing: print markdown tables from verdict.json and the records, write summary.md")
    ap.add_argument("--levels", nargs="+", default=list(VERDICT_LEVELS),
                    help="tight battery levels, one verdict each (default: design section 5)")
    ap.add_argument("--curve-levels", nargs="*", default=list(CURVE_LEVELS),
                    help="levels measured for the battery curve only, never judged (default: design section 5)")
    ap.add_argument("--rule", nargs="*", default=[], metavar="LEVEL=METHOD",
                    help="override the comparison rule per level (default: EXP-02 strongest_rule)")
    ap.add_argument("--min-diff", type=float, default=0.03, help="design 10.1 (use the fixed value)")
    ap.add_argument("--alpha", type=float, default=0.05, help="design 10.1 (use the fixed value)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.report:
        text = report_markdown()
        (c.exp_dir(EXP) / "summary.md").write_text(text, encoding="utf-8")
        print(text)
        return 0
    if args.run is None or args.pct is None:
        ap.error("--run and --pct are required unless --report")
    rules = dict(r.split("=", 1) for r in args.rule)
    try:
        out = run_verdict(args.run, args.pct, args.levels, curve_levels=args.curve_levels, workers=args.workers,
                          rules=rules, min_diff=args.min_diff, alpha=args.alpha)
    except RuntimeError as e:
        print(f"verdict.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps({"conditions": {k: v for k, v in out["conditions"].items() if k != "sources"},
                      "levels": {t: {"rule": l["rule"], "final": l["final"],
                                     "rounds": [(r["seedset"], r["verdict"], round(r["mean_diff"], 4), r["p"])
                                                for r in l["rounds"]]}
                                 for t, l in out["levels"].items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
