"""Evaluation: spec parsers, batch evaluation, records, summaries and the paired verdict. Owned by dev2.

Contract: docs/dev/02-contracts.md, sections 9 (specs, paths) and 11 (evaluation and verdict). This is the only
parser of the spec strings; scene scripts use it too. Learned policies are imported lazily (`ppo:` specs only),
so rule-based evaluation runs without torch.
"""
from __future__ import annotations

import csv
import json
import math
import re
import statistics
from pathlib import Path

from . import contract as c
from .contract import Building, EpisodeRecord, EpisodeTrace, Policy
from .frontier import make_frontier_policy
from .rollout import run_episode

__all__ = [
    "RULE_METHODS", "TIE_EPS", "buildings", "evaluate", "load_records", "make_policy", "paired_verdict",
    "parse_battery", "parse_building_spec", "parse_family", "parse_policy_spec", "run_batch", "save_batch",
    "save_records", "sign_test_p", "summarize", "to_record",
]

RULE_METHODS = ("random", "nearest", "gain", "gainlos", "oracle",
                "oracle_cand8", "oracle_cand16",  # oracle_cand<K>: EXP-04 check 1
                "hl_first_a", "hl_first_b")  # EXP-05 stage 0
TIE_EPS = 1e-12  # |d| <= TIE_EPS is a tie in paired_verdict (02-contracts.md, section 11)
_WILSON_Z = statistics.NormalDist().inv_cdf(0.975)  # two-sided 95%

_PPO_RE = re.compile(r"^(ppo|ppo\+shield):([^:]+):(\d+)$")
_STAGE_RE = re.compile(r"^stage(\d+)$")
_BUILDING_RE = re.compile(r"^stage(\d+):(\d+)$")
_LEVEL_RE = re.compile(r"^L(\d+(?:\.\d*)?|\.\d+)$")
_MOVES_RE = re.compile(r"^B(\d+)$")


# --- Spec parsers (section 9).

def parse_policy_spec(spec: str) -> tuple[str, str | None, int | None]:
    """`random` | `nearest` | `gain` | `gainlos` | `oracle` | `oracle_cand8` | `oracle_cand16` | `ppo:<run>:<pct>` |
    `ppo+shield:<run>:<pct>`
    -> (method, run, pct). run and pct are None for rule-based methods."""
    if spec in RULE_METHODS:
        return spec, None, None
    m = _PPO_RE.match(spec)
    if not m:
        raise ValueError(f"bad policy spec {spec!r}")
    return m.group(1), m.group(2), int(m.group(3))


def make_policy(spec: str, seed: int = 0, *, sensor_radius: int | None = None) -> Policy:
    """The policy named by `spec`. Only `random` uses `seed`; `sensor_radius` is for measurements only."""
    method, run, pct = parse_policy_spec(spec)
    if method in RULE_METHODS:
        return make_frontier_policy(method, seed, sensor_radius=sensor_radius)
    from .ppo import load_policy  # late import: rule-based evaluation must not need torch

    if method == "ppo+shield":  # a high-level model filters its candidates; a primitive one is shielded by the env
        return load_policy(c.checkpoint_path(run, pct), shield=True)
    return load_policy(c.checkpoint_path(run, pct))


def _stage_building(k: int, seed: int) -> Building:
    from .building import stage_building  # dev1; imported where needed so this module loads before it is merged

    return stage_building(k, seed)


def _make_env(shield: bool, sensor_radius: int | None):
    from .env import DroneExploreEnv

    return DroneExploreEnv(shield=shield, sensor_radius=sensor_radius)


def parse_family(family: str) -> int:
    """`stage<k>` -> k (the stage must exist)."""
    m = _STAGE_RE.match(family)
    if not m:
        raise ValueError(f"bad building family {family!r}")
    k = int(m.group(1))
    try:
        c.stage(k)
    except KeyError:
        raise ValueError(f"no stage {k} in {family!r}") from None
    return k


def parse_building_spec(spec: str) -> Building:
    """`fixture` | `stage<k>:<seed>` -> one Building."""
    if spec == "fixture":
        return c.fixture_building()
    m = _BUILDING_RE.match(spec)
    if not m:
        raise ValueError(f"bad building spec {spec!r}")
    k = parse_family(f"stage{m.group(1)}")
    return _stage_building(k, int(m.group(2)))


def buildings(family: str, seedset: str) -> list[Building]:
    """Every building of a family (`stage<k>`) and seed set (`eval`, `val`, `hyp`, `hypx`, `pre`), smallest seed first."""
    k = parse_family(family)
    if seedset not in c.SEED_SETS:
        raise ValueError(f"unknown seed set {seedset!r}")
    return [_stage_building(k, s) for s in sorted(c.SEED_SETS[seedset])]


def parse_battery(spec: str, building: Building) -> tuple[int, float | None]:
    """`L<level>` (multiple of the reference battery) -> (battery_for(building, level), level);
    `B<moves>` -> (moves, None)."""
    m = _LEVEL_RE.match(spec)
    if m:
        level = float(m.group(1))
        if not level > 0:
            raise ValueError(f"battery level must be positive: {spec!r}")
        return c.battery_for(building, level), level
    m = _MOVES_RE.match(spec)
    if m:
        return int(m.group(1)), None
    raise ValueError(f"bad battery spec {spec!r}")


# --- Batch evaluation (section 11, flow 8).

def to_record(trace: EpisodeTrace, *, method: str, run: str, pct: int | None, family: str, level: float | None,
              rep: int, sensor_radius: int) -> EpisodeRecord:
    """One CSV row from one finished episode."""
    b = trace.building
    left, home = trace.battery, trace.dist_home
    returning = None if trace.success else bool(home[-1] < home[max(0, len(home) - 6)])
    neg = next((t for t, (bt, h) in enumerate(zip(left, home)) if bt - h < 0), None)
    return EpisodeRecord(
        method=method, run=run, pct=pct, family=family, seed=b.seed, size=b.size, height=b.height, level=level,
        battery0=trace.battery0, rep=rep, sensor_radius=sensor_radius, success=trace.success,
        fail_reason=trace.fail_reason, steps=len(trace.cells) - 1, coverage=float(trace.coverage[-1]),
        eff_coverage=float(trace.coverage[-1]) if trace.success else 0.0, battery_left=int(left[-1]),
        n_reachable=b.n_reachable, floor_cells=b.floor_cells, home_dist_end=int(home[-1]),
        returning_at_end=returning, neg_margin_step=neg,
        mean_z=float(sum(cell[0] for cell in trace.cells) / len(trace.cells)), decide_ms=float(trace.decide_ms),
        actions=[int(a) for a in trace.actions],
    )


_WORKER_POLICIES: dict | None = None  # set in worker processes only: one policy per (spec, radius) per process


def _worker_init(learned: bool) -> None:
    """Pool initializer. Workers keep their policies (a checkpoint is loaded once per process, not per building);
    a learned policy gets one torch thread per worker so that the workers do not fight over the CPUs."""
    global _WORKER_POLICIES
    _WORKER_POLICIES = {}
    if learned:
        import torch

        torch.set_num_threads(1)


def _policy_for(policy_spec: str, sensor_radius: int | None) -> Policy:
    if _WORKER_POLICIES is None:
        return make_policy(policy_spec, sensor_radius=sensor_radius)
    key = (policy_spec, sensor_radius)
    if key not in _WORKER_POLICIES:  # deterministic policies keep no state across episodes, so one can be reused
        _WORKER_POLICIES[key] = make_policy(policy_spec, sensor_radius=sensor_radius)
    return _WORKER_POLICIES[key]


def _roll_building(job: tuple) -> list[EpisodeRecord]:
    """Every rep of one building: the unit of work of run_batch (picklable, one per worker task)."""
    policy_spec, family, k, seed, battery_spec, reps, sensor_radius = job
    method, run, pct = parse_policy_spec(policy_spec)
    radius = c.SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)
    env = _make_env(method == "ppo+shield", sensor_radius)
    policy = None if method == "random" else _policy_for(policy_spec, sensor_radius)
    building = _stage_building(k, seed)
    battery, level = parse_battery(battery_spec, building)
    out = []
    for rep in range(reps):
        if method == "random":
            policy = make_policy(policy_spec, seed=building.seed * 1000 + rep, sensor_radius=sensor_radius)
        trace = run_episode(env, policy, building, battery)
        out.append(to_record(trace, method=method, run=run or method, pct=pct, family=family, level=level, rep=rep,
                             sensor_radius=radius))
    return out


def run_batch(policy_spec: str, family: str, seedset: str, battery_spec: str, *, reps: int = 1,
              sensor_radius: int | None = None, workers: int = 1) -> list[EpisodeRecord]:
    """The records of evaluate(...) without saving them, optionally split by building over `workers` processes.

    Every building is rolled the same way whatever the number of workers (policies keep no state across episodes,
    `random` is seeded per episode), and the records come back in (seed, rep) order, so the result is the same
    as with one process except for the timing column decide_ms.

    Rule-based policies use `fork` workers. Learned policies (`ppo:`, `ppo+shield:`) use `spawn` workers: torch
    does not survive a fork once the parent has loaded it (the workers hang), and each worker loads the
    checkpoint once with one torch thread.
    """
    method = parse_policy_spec(policy_spec)[0]
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    k = parse_family(family)
    if seedset not in c.SEED_SETS:
        raise ValueError(f"unknown seed set {seedset!r}")
    jobs = [(policy_spec, family, k, s, battery_spec, reps, sensor_radius) for s in sorted(c.SEED_SETS[seedset])]
    if workers == 1:
        chunks = [_roll_building(j) for j in jobs]
    else:
        import multiprocessing as mp

        learned = method not in RULE_METHODS
        ctx = mp.get_context("spawn" if learned else "fork")
        with ctx.Pool(workers, initializer=_worker_init, initargs=(learned,)) as pool:
            chunks = pool.map(_roll_building, jobs, chunksize=1)
    return [r for chunk in chunks for r in chunk]


def evaluate(policy_spec: str, family: str, seedset: str, battery_spec: str, *, reps: int = 1,
             name: str | None = None, sensor_radius: int | None = None) -> list[EpisodeRecord]:
    """Roll `policy_spec` `reps` times on every building of (family, seedset); save and return one record each.

    `random` gets a new policy per episode, seeded building.seed * 1000 + rep; every other policy is built once
    per building (the same thing: policies keep no state across episodes). `sensor_radius` goes to both the
    environment and the policy (measurements only). The records go to eval_records_path(name) with a meta.json
    (contract.write_run_meta) beside them.
    """
    records = run_batch(policy_spec, family, seedset, battery_spec, reps=reps, sensor_radius=sensor_radius)
    save_batch(records, policy_spec, family, seedset, battery_spec, reps=reps, name=name, sensor_radius=sensor_radius)
    return records


def save_batch(records: list[EpisodeRecord], policy_spec: str, family: str, seedset: str, battery_spec: str, *,
               reps: int = 1, name: str | None = None, sensor_radius: int | None = None, meta_base: dict | None = None,
               **meta) -> str:
    """Save the records of one batch under `name` (default record_name(...)) with its meta.json; return the name.

    `meta_base` is a contract.run_meta() taken before the measurement started writing anything: a measurement that
    saves many batches passes the same one to all of them, so that its own output files written earlier in the
    run do not show up as `dirty`. Without it, run_meta() is taken now.
    """
    method, run, pct = parse_policy_spec(policy_spec)
    name = name or c.record_name(method, run, family, seedset, battery_spec, pct=pct, sensor_radius=sensor_radius)
    radius = c.SENSOR_RADIUS if sensor_radius is None else int(sensor_radius)
    path = save_records(records, name)
    extra = dict(policy=policy_spec, family=family, seedset=seedset, battery=battery_spec, reps=reps,
                 sensor_radius=radius, name=name, **meta)
    if meta_base is None:
        c.write_run_meta(path.parent, **extra)
    else:
        (path.parent / "meta.json").write_text(
            json.dumps({**meta_base, **extra}, ensure_ascii=False, indent=2, default=str) + "\n")
    return name


def save_records(records: list[EpisodeRecord], name: str) -> Path:
    """Write records to eval_records_path(name) in EVAL_RECORD_COLUMNS order."""
    path = c.eval_records_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=c.EVAL_RECORD_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow({k: ("" if v is None else v) for k, v in rec.to_row().items()})
    return path


def load_records(name: str) -> list[EpisodeRecord]:
    path = c.eval_records_path(name)
    with path.open(newline="", encoding="utf-8") as fh:
        return [EpisodeRecord.from_row(row) for row in csv.DictReader(fh)]


# --- Summary and verdict (section 11, flow 9).

def _wilson(k: int, n: int) -> tuple[float, float]:
    z = _WILSON_Z
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z / den * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, mid - half), min(1.0, mid + half)


def _mean(xs) -> float | None:
    xs = list(xs)
    return float(sum(xs) / len(xs)) if xs else None


def _median(xs) -> float | None:
    xs = list(xs)
    return float(statistics.median(xs)) if xs else None


def summarize(records: list[EpisodeRecord]) -> dict:
    """Summary of a batch, keyed by contract.SUMMARY_KEYS. Values over successful episodes are None without any."""
    n = len(records)
    ok = [r for r in records if r.success]
    lo, hi = _wilson(len(ok), n) if n else (None, None)
    out = {
        "n": n,
        "n_success": len(ok),
        "return_rate": len(ok) / n if n else None,
        "return_ci_low": lo,
        "return_ci_high": hi,
        "eff_coverage_mean": _mean(r.eff_coverage for r in records),
        "coverage_mean": _mean(r.coverage for r in records),
        "coverage_success_mean": _mean(r.coverage for r in ok),
        "steps_median": _median(r.steps for r in records),
        "battery_left_median": _median(r.battery_left for r in ok),
        "fail_returning": sum(1 for r in records if not r.success and r.returning_at_end is True),
        "fail_exploring": sum(1 for r in records if not r.success and r.returning_at_end is False),
    }
    assert tuple(out) == c.SUMMARY_KEYS
    return out


def sign_test_p(n_pos: int, n_neg: int) -> float:
    """Two-sided exact binomial (sign) test: min(1, 2 * sum_{i <= k} C(n, i) / 2^n), k = min(n_pos, n_neg)."""
    if n_pos < 0 or n_neg < 0:
        raise ValueError("counts must be >= 0")
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / 2 ** n)


def _single(records: list[EpisodeRecord], attr: str) -> None:
    values = {getattr(r, attr) for r in records}
    if len(values) != 1:
        raise ValueError(f"paired_verdict wants one {attr}, got {sorted(values, key=repr)}")


def _by_seed(records: list[EpisodeRecord], label: str) -> dict[int, EpisodeRecord]:
    out: dict[int, EpisodeRecord] = {}
    for r in records:
        if r.seed in out:
            raise ValueError(f"{label} records hold seed {r.seed} twice")
        out[r.seed] = r
    return out


def paired_verdict(policy_records: list[EpisodeRecord], rule_records: list[EpisodeRecord], *,
                   min_diff: float = 0.03, alpha: float = 0.05, conditions: dict | None = None) -> dict:
    """Paired comparison by seed of effective coverage, keyed by contract.VERDICT_KEYS.

    Both batches must share one family, one level and one sensor_radius, hold only rep == 0 rows and the very same
    seeds; anything else raises ValueError. verdict: "undecidable" if any condition is False, else "rejected" when
    mean_diff <= 0, "supported" when mean_diff >= min_diff, n_pos > n_neg and p < alpha, "deferred" otherwise.
    """
    both = list(policy_records) + list(rule_records)
    if not policy_records or not rule_records:
        raise ValueError("paired_verdict needs records on both sides")
    for attr in ("family", "level", "sensor_radius"):
        _single(both, attr)
    if any(r.rep != 0 for r in both):
        raise ValueError("paired_verdict takes rep == 0 rows only")
    pol, rule = _by_seed(policy_records, "policy"), _by_seed(rule_records, "rule")
    if set(pol) != set(rule):
        raise ValueError(f"seed sets differ: {len(set(pol) ^ set(rule))} seeds are on one side only")
    seeds = sorted(pol)
    diffs = [(s, pol[s].eff_coverage - rule[s].eff_coverage) for s in seeds]
    n_pos = sum(1 for _, d in diffs if d > TIE_EPS)
    n_neg = sum(1 for _, d in diffs if d < -TIE_EPS)
    n = len(seeds)
    mean_diff = sum(d for _, d in diffs) / n
    p = sign_test_p(n_pos, n_neg)
    if conditions is not None and not all(bool(v) for v in conditions.values()):
        verdict = "undecidable"
    elif mean_diff <= 0:
        verdict = "rejected"
    elif mean_diff >= min_diff and n_pos > n_neg and p < alpha:
        verdict = "supported"
    else:
        verdict = "deferred"
    out = {
        "n": n,
        "mean_policy": sum(pol[s].eff_coverage for s in seeds) / n,
        "mean_rule": sum(rule[s].eff_coverage for s in seeds) / n,
        "mean_diff": mean_diff,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_tie": n - n_pos - n_neg,
        "p": p,
        "verdict": verdict,
        "diffs": diffs,
    }
    assert tuple(out) == c.VERDICT_KEYS
    return out
