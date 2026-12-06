"""Shared parts of the scene scripts (scripts/scene*.py). Owned by drone-dev3.

Rules for choosing a scene's building come from docs/research/00.Background/video-plan.md ("장면 건물을 고르는
규칙"). Scenes are not measurements: they never use the eval seeds. Episodes from records are replayed with
rollout.replay(..., expect=record); a mismatch raises ValueError and the script stops (tell drone-orch).

Every scene script has --fake: it builds stand-in records from training-range buildings with rule-based methods
and writes under scene_dir("dev3_check")/<scene>/ only. Real scenes are written only from a clean checkout.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from drone_rl import contract as c
from drone_rl import record, render
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import (load_records, make_policy, parse_battery, parse_building_spec, parse_policy_spec,
                               to_record)
from drone_rl.rollout import replay, run_episode
from drone_rl.select import sel_candidates

FAMILY = "stage4"
TIGHT_LEVELS = ("L0.125", "L0.25", "L0.375")  # decision 18: the tight levels of EXP-03, each judged on its own
SCENE_LEVEL = "L0.25"  # decision 19: scene battery level (largest headroom); TIGHT_LEVELS stay for the graphs
TIGHT_DEFAULT = SCENE_LEVEL
SCENE_SEEDSET = "val"  # scenes 1-4 use the smallest validation seed
HYP_SEEDSET = "hyp"
FAKE_SEEDS = tuple(range(100, 104))  # training-range seeds for --fake stand-in records
FAKE_TAG = "FAKE"
FAKE_GIF_FRAMES = 60
TIE_DIGITS = 12  # distances equal to 1e-12 are a tie (the tie tolerance of paired_verdict)


# --- Choosing (pure functions, tested in tests/test_scene_common.py).

def median_of(values) -> float:
    """Median; with an even count the mean of the middle two (statistics.median)."""
    return float(statistics.median(values))


def closest_to_median(by_seed: dict[int, float]) -> tuple[int, float]:
    """(seed, median): the seed whose value is closest to the median of all values; ties -> smaller seed.

    Distances are compared rounded to TIE_DIGITS decimals so that float noise does not break a tie.
    """
    if not by_seed:
        raise ValueError("nothing to choose from")
    med = median_of(by_seed.values())
    seed = min(by_seed, key=lambda s: (round(abs(by_seed[s] - med), TIE_DIGITS), s))
    return seed, med


def smallest_seed(seeds) -> int | None:
    seeds = sorted(seeds)
    return seeds[0] if seeds else None


def turn_back_step(dist_home) -> int:
    """The first step after which the return distance never grows again until the end (video-plan.md, scene 6)."""
    t = len(dist_home) - 1
    while t > 0 and dist_home[t - 1] >= dist_home[t]:
        t -= 1
    return t


def middle_level(stage_k: int) -> float:
    lo, hi = c.stage(stage_k)["levels"]
    return (lo + hi) / 2


def level_spec(level: float) -> str:
    return f"L{level:g}"


def level_of(spec: str) -> float:
    return float(spec[1:])


# --- Records and episodes.

def method_of(spec: str) -> str:
    return parse_policy_spec(spec)[0]


def records_for(spec: str, battery: str, *, family: str = FAMILY, seedset: str = HYP_SEEDSET) -> list[c.EpisodeRecord]:
    method, run, pct = parse_policy_spec(spec)
    return load_records(c.record_name(method, run or method, family, seedset, battery, pct=pct))


def replay_record(rec: c.EpisodeRecord) -> c.EpisodeTrace:
    """The episode of one record, replayed and checked against it (ValueError when they differ)."""
    building = parse_building_spec(f"{rec.family}:{rec.seed}")
    radius = None if rec.sensor_radius == c.SENSOR_RADIUS else rec.sensor_radius
    env = DroneExploreEnv(shield=(rec.method == "ppo+shield"), sensor_radius=radius)
    return replay(env, building, rec.battery0, rec.actions, expect=rec)


def run_spec(policy: str, building_spec: str, battery: str, *, seed: int = 0) -> c.EpisodeTrace:
    """One fresh episode (scenes 1-4, which have no records)."""
    building = parse_building_spec(building_spec)
    bat, _ = parse_battery(battery, building)
    env = DroneExploreEnv(shield=(method_of(policy) == "ppo+shield"))
    return run_episode(env, make_policy(policy, seed), building, bat)


def fake_records(method: str, battery: str, *, seeds=FAKE_SEEDS, as_method: str | None = None) -> list[c.EpisodeRecord]:
    """Stand-in records from rule-based `method` on training-range stage-4 buildings (for --fake only).

    as_method relabels them (e.g. "ppo" for a policy stand-in); run then says which rule they came from.
    """
    env = DroneExploreEnv()
    out = []
    for s in seeds:
        building = parse_building_spec(f"{FAMILY}:{s}")
        bat, level = parse_battery(battery, building)
        tr = run_episode(env, make_policy(method, seed=s * 1000), building, bat)
        rec = to_record(tr, method=method, run=method, pct=None, family=FAMILY, level=level, rep=0,
                        sensor_radius=c.SENSOR_RADIUS)
        if as_method is not None:
            rec.method, rec.run, rec.pct = as_method, f"{FAKE_TAG}:{method}", (100 if as_method.startswith("ppo") else None)
        out.append(rec)
    return out


def fake_failure_records(battery: str, *, seeds=FAKE_SEEDS) -> list[c.EpisodeRecord]:
    """Stand-in policy records that can fail: rollout.random_policy has no return rule (for --fake only)."""
    from drone_rl.rollout import random_policy

    env = DroneExploreEnv()
    out = []
    for s in seeds:
        building = parse_building_spec(f"{FAMILY}:{s}")
        bat, level = parse_battery(battery, building)
        tr = run_episode(env, random_policy(s), building, bat)
        rec = to_record(tr, method="ppo", run=f"{FAKE_TAG}:random_policy", pct=100, family=FAMILY, level=level,
                        rep=0, sensor_radius=c.SENSOR_RADIUS)
        out.append(rec)
    return out


class DecisionRecorder:
    """Wraps a SelectPolicy and writes down, for every primitive call, the decision in effect: the candidates of
    the last decision (rank order), the chosen goal (macro.target; None = return) and its rank. It only reads the
    policy: candidates are recomputed with the same function and the same state the policy uses."""

    needs_truth = False

    def __init__(self, policy):
        self.policy = policy
        self.by_step: dict[int, dict] = {}
        self.current = None
        self.n_decisions = 0
        self.n_other = 0  # decisions for a candidate other than 0

    def __call__(self, obs, mask, state: c.ExploreState) -> int:
        if state.steps == 0:
            self.by_step, self.current, self.n_decisions, self.n_other = {}, None, 0, 0
        decided = state.steps == 0 or self.policy.macro.needs_decision(state)
        cand = sel_candidates(state, self.policy.table) if decided else None
        action = self.policy(obs, mask, state)
        if decided:
            cells = [tuple(int(v) for v in cell) for cell in cand.cells]
            goal = self.policy.macro.target
            rank = cells.index(goal) if goal is not None else None
            self.current = {"goal": goal, "cands": cells, "rank": rank}
            self.n_decisions += 1
            self.n_other += int(rank not in (0, None))
        self.by_step[state.steps] = self.current
        return action

    def choice_steps(self) -> list[int]:
        """Steps where a new decision chose a candidate other than 0."""
        out, prev = [], None
        for t in sorted(self.by_step):
            d = self.by_step[t]
            if d is not prev and d is not None and d["rank"] not in (0, None):
                out.append(t)
            prev = d
        return out

    def per_step(self, steps: int) -> list:
        out, last = [], None
        for t in range(steps + 1):
            last = self.by_step.get(t, last)
            out.append(last)
        return out


def policy_trace(rec: c.EpisodeRecord, spec: str):
    """(trace, per-step decisions or None) of a record. A candidate-choosing policy (one with .macro and .table,
    e.g. SelectPolicy, MapSelectPolicy) is rolled again inside DecisionRecorder and checked against the record
    (actions, success, steps, coverage; ValueError when they differ); anything else is replayed."""
    if spec.startswith(FAKE_TAG) or method_of(spec) not in ("ppo", "ppo+shield"):
        return replay_record(rec), None
    policy = make_policy(spec)
    if not (hasattr(policy, "macro") and hasattr(policy, "table")):
        return replay_record(rec), None
    recorder = DecisionRecorder(policy)
    building = parse_building_spec(f"{rec.family}:{rec.seed}")
    trace = run_episode(DroneExploreEnv(shield=(rec.method == "ppo+shield")), recorder, building, rec.battery0)
    got = (trace.actions, trace.success, len(trace.cells) - 1)
    if got != (rec.actions, rec.success, rec.steps) or abs(trace.coverage[-1] - rec.coverage) > 1e-9:
        raise ValueError(f"{spec} on {rec.family}:{rec.seed} differs from its record; stop and tell drone-orch")
    return trace, recorder.per_step(len(trace.cells) - 1)


# --- Output.

def is_dirty() -> bool:
    """Uncommitted changes to tracked files outside outputs/ (the outputs scripts write do not count)."""
    import subprocess

    res = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)outputs"],
                         cwd=c.repo_root(), capture_output=True, text=True, check=True)
    return bool(res.stdout.strip())


def out_dir(scene: str, *, fake: bool) -> Path:
    """scene_dir(scene) for real scenes (clean checkout only); scene_dir("dev3_check")/scene for --fake."""
    if fake:
        path = c.scene_dir("dev3_check") / scene
    elif is_dirty():
        sys.exit(f"{scene}: the checkout has uncommitted code changes; commit first (a dirty scene is not used)")
    else:
        path = c.scene_dir(scene)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_selection(directory: Path, *, rule: str, chosen: dict, n_match: int | None = None,
                    n_total: int | None = None, fake: bool = False, **extra) -> Path:
    """selection.json: the rule, what it chose, and how many of how many matched it."""
    directory.mkdir(parents=True, exist_ok=True)
    data = {"rule": rule, "chosen": chosen, "n_match": n_match, "n_total": n_total, "fake": fake, **extra}
    path = directory / "selection.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def finish(directory: Path, *, fake: bool, **extra) -> None:
    c.write_run_meta(directory, fake=fake, **extra)
    print(directory)


def write_gif(frames, path, *, fake: bool) -> Path:
    """record.write_gif; with --fake, at most about FAKE_GIF_FRAMES evenly spaced frames plus the last one
    (check GIFs are kept small in git)."""

    if fake and len(frames) > FAKE_GIF_FRAMES:
        step = -(-len(frames) // FAKE_GIF_FRAMES)
        frames = frames[::step] + ([] if (len(frames) - 1) % step == 0 else [frames[-1]])
    return record.write_gif(frames, path)


FAKE_VIDEO = {"width": 640, "height": 360, "fps": 10, "frames_per_step": 1, "hold": 1.0, "deg_per_frame": 0.75}


def video(trace, out: Path, name: str, *, what: dict, fake: bool, decisions=None, **options):
    """The 3D video of one episode (decision 20) in out/<name>/, via scripts/record_viewer.py.
    With --fake a small, fast setting (FAKE_VIDEO) is used unless options override it."""
    import record_viewer

    opts = {**(FAKE_VIDEO if fake else {}), **options}
    return record_viewer.record_trace(trace, out, name, what=what, fake=fake, decisions=decisions, **opts)


def add_video_arg(ap) -> None:
    ap.add_argument("--no-video", action="store_true", help="skip the 3D videos (decision 20)")


GOAL_RGB = (230, 184, 0)  # the policy's chosen goal (gold), as on the 3D page
CAND0_RGB = (142, 68, 173)  # candidate 0, the cell gainlos would pick (purple)


def decision_marks(decisions) -> tuple[list, list]:
    """Per-step (marks, notes) for record.trace_frames from viewer-style decisions (None entries allowed)."""
    marks, notes = [], []
    for d in decisions:
        if not d:
            marks.append([]); notes.append("")
            continue
        m = []
        if d["cands"] and d["rank"] != 0:
            m.append((d["cands"][0], CAND0_RGB))
        if d["goal"] is not None:
            m.append((d["goal"], GOAL_RGB))
        marks.append(m)
        notes.append("goal RETURN" if d["goal"] is None else
                     "goal=cand0" if d["rank"] == 0 else f"goal=cand{d['rank']}")
    return marks, notes


def pair_scene(out: Path, prefix: str, recs: dict, *, title: str, fake: bool, with_video: bool = True,
               video_options: dict | None = None, traces: dict | None = None, decisions: dict | None = None,
               footer: list[str] | None = None) -> dict:
    """Replay labelled records of one building and battery (rec.seed, rec.battery0 equal) and write
    <prefix>side_by_side.gif / _last.png (top view, in the given order), one 3D video per label and a
    side-by-side 3D video. traces: already checked traces for some labels (used instead of replaying).
    decisions: {label: per-step decisions} marked on the top view and the 3D page. footer: text lines (numbers and
    short English only) under every frame of both side-by-side outputs. Returns {label: trace}."""
    seeds = {(r.family, r.seed, r.battery0) for r in recs.values()}
    if len(seeds) != 1:
        raise ValueError(f"records are not the same building and battery: {seeds}")
    given, decisions = traces or {}, decisions or {}
    traces = {lab: given[lab] if lab in given else replay_record(r) for lab, r in recs.items()}
    labels = list(traces)  # the end (LANDED / BATTERY OUT) shows only on the last frame, as in trace_frames
    mk = {lab: decision_marks(decisions[lab]) for lab in decisions}
    frames = record.side_by_side(list(traces.values()), labels, title=tag(title, fake),
                                 marks=[mk[lab][0] if lab in mk else None for lab in traces],
                                 notes=[mk[lab][1] if lab in mk else None for lab in traces])
    if footer:
        frames = [render.caption(f, footer) for f in frames]
    write_gif(frames, out / f"{prefix}side_by_side.gif", fake=fake)
    record.write_still(frames[-1], out / f"{prefix}side_by_side_last.png")
    if with_video:
        import record_viewer

        fam, seed, _ = seeds.pop()
        mp4s = []
        # Same camera in every panel: the camera turns a fixed amount per frame, so every video gets the same
        # frame count by holding a shorter episode's last step longer.
        base = {**vars(record_viewer.parser().parse_args(["--out-dir", "."])), **(FAKE_VIDEO if fake else {}),
                **(video_options or {})}
        longest = max(len(tr.cells) for tr in traces.values())
        for lab, tr in traces.items():
            extra_frames = (longest - len(tr.cells)) * base["frames_per_step"]
            hold = {"hold": base["hold"] + extra_frames / base["fps"]}
            safe = "".join(ch if ch.isalnum() else "_" for ch in lab).strip("_")
            video_title = tag(f"{lab}  {fam}:{seed}  {title.split('  ')[-1]}", fake)  # end only on the last frame
            video(tr, out, f"{prefix}{safe}_3d", fake=fake, stills="last", title=video_title,
                  decisions=decisions.get(lab),
                               what={"label": lab, "method": recs[lab].method, "run": recs[lab].run,
                                     "pct": recs[lab].pct, "building": f"{fam}:{seed}",
                                     "battery0": recs[lab].battery0}, **{**(video_options or {}), **hold})
            mp4s.append(out / f"{prefix}{safe}_3d" / f"{prefix}{safe}_3d.mp4")
        record_viewer.hstack_videos(mp4s, out / f"{prefix}side_by_side_3d.mp4", fps=base["fps"], footer=footer,
                                    still=out / f"{prefix}side_by_side_3d_last.png")
    return traces


def tag(title: str, fake: bool) -> str:
    return f"{FAKE_TAG}  {title}" if fake else title


def add_common_args(ap) -> None:
    ap.add_argument("--fake", action="store_true",
                    help="stand-in data from rule-based methods; writes under scene_dir('dev3_check') only")
    ap.add_argument("--battery", default=TIGHT_DEFAULT, help=f"scene battery level (decision 19); default {TIGHT_DEFAULT}")
