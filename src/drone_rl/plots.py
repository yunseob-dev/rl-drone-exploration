"""Result graphs as matplotlib Figures. Owned by drone-dev3.

Contract: docs/dev/02-contracts.md, section 13; graphs 1-5 of docs/research/00.Background/video-plan.md.
Each function returns a Figure; the caller saves it (fig.savefig). Backend Agg, no window.
Verdict numbers are not recomputed here: battery_curve draws evaluate.summarize (SUMMARY_KEYS) and paired_bars
draws evaluate.paired_verdict (VERDICT_KEYS) as they are.
"""
from __future__ import annotations

import csv
import math
import warnings
from collections.abc import Callable

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import contract as c  # noqa: E402

KOREAN_FONTS = ("AppleSDGothicNeo", "NanumGothic", "Noto Sans CJK KR")  # looked up in this order
COLOURS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860", "#DA8BC3", "#8C8C8C")
POS_RGB, NEG_RGB, TIE_RGB = "#4C72B0", "#C44E52", "#8C8C8C"
VERDICT_KO = {"supported": "지지", "rejected": "기각", "deferred": "보류", "undecidable": "판정할 수 없음",
              "not_confirmed": "차이를 확인하지 못했다"}
CRITERION_RGB = "#C44E52"
PROMOTE_LINE = c.PROMOTE_RETURN_RATE  # the return-rate line of gate 3 and of promotion

_font_done = False


def _norm(name: str) -> str:
    return name.replace(" ", "").replace("-", "").lower()


def korean_font() -> str | None:
    """The first installed font of KOREAN_FONTS, or None."""
    installed = {_norm(f.name): f.name for f in font_manager.fontManager.ttflist}
    for want in KOREAN_FONTS:
        if _norm(want) in installed:
            return installed[_norm(want)]
    return None


def setup_fonts() -> str | None:
    """Use a Korean font for every figure; warn once and keep the default font when none is installed."""
    global _font_done
    name = korean_font()
    if not _font_done:
        _font_done = True
        if name is None:
            warnings.warn(f"no Korean font found ({', '.join(KOREAN_FONTS)}); Korean text may not render",
                          stacklevel=2)
    if name is not None:
        matplotlib.rcParams["font.family"] = [name]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return name


def _colour(i: int) -> str:
    return COLOURS[i % len(COLOURS)]


def _default_summarize() -> Callable:
    from .evaluate import summarize  # dev2's module; imported late so plots works before it is merged

    return summarize


# --- Graph 1: effective coverage by battery level, with return rate.

def battery_curve(records_by_label: dict, *, summarize: Callable | None = None, dashed=()) -> Figure:
    """Per label, a line of mean effective coverage against battery level, and the return rate below.

    Records with level None are left out. Each (label, level) group goes through evaluate.summarize.
    Labels in `dashed` are drawn with dashed lines (supporting measurements such as ppo+shield).
    """
    dashed = set(dashed)
    setup_fonts()
    summarize = summarize or _default_summarize()
    fig = Figure(figsize=(7.0, 6.0), constrained_layout=True)
    ax_cov, ax_ret = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for i, (label, records) in enumerate(records_by_label.items()):
        levels = sorted({r.level for r in records if r.level is not None})
        if not levels:
            continue
        sums = [summarize([r for r in records if r.level == lv]) for lv in levels]
        col = _colour(i)
        style = "o--" if label in dashed else "o-"
        ax_cov.plot(levels, [s["eff_coverage_mean"] for s in sums], style, color=col, label=label)
        ret = [s["return_rate"] for s in sums]
        lo = [r - s["return_ci_low"] for r, s in zip(ret, sums)]
        hi = [s["return_ci_high"] - r for r, s in zip(ret, sums)]
        ax_ret.errorbar(levels, ret, yerr=[lo, hi], fmt=style, color=col, capsize=3, label=label)
    ax_cov.set_ylabel("유효 탐사율 평균")
    ax_cov.set_ylim(0, 1)
    ax_cov.grid(alpha=0.3)
    ax_cov.legend(loc="best", fontsize="small")
    ax_ret.set_ylabel("귀환 성공률")
    ax_ret.set_ylim(0, 1.05)
    ax_ret.set_xlabel("배터리 수준 (기준 배터리의 배수)")
    ax_ret.grid(alpha=0.3)
    fig.suptitle("배터리 수준별 유효 탐사율과 귀환 성공률")
    return fig


# --- Graph 2: paired differences per building.

def paired_bars(verdict: dict, *, min_diff: float | None = None, title: str | None = None) -> Figure:
    """Bars of (policy - rule) effective coverage per building, from paired_verdict's "diffs", smallest first.

    min_diff (optional) draws the verdict criterion as a line; title (optional) goes before the counts.
    """
    setup_fonts()
    diffs = sorted(verdict["diffs"], key=lambda sd: (sd[1], sd[0]))
    vals = [d for _, d in diffs]
    cols = [POS_RGB if d > 1e-12 else NEG_RGB if d < -1e-12 else TIE_RGB for d in vals]
    fig = Figure(figsize=(8.0, 4.0), constrained_layout=True)
    ax = fig.subplots()
    ax.bar(range(len(vals)), vals, width=1.0, color=cols, linewidth=0)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(verdict["mean_diff"], color="black", linestyle="--", linewidth=0.8,
               label=f"평균 차이 {verdict['mean_diff']:+.3f}")
    if min_diff is not None:
        ax.axhline(min_diff, color=CRITERION_RGB, linestyle=":", linewidth=1.2,
                   label=f"판정 기준 평균 차이 ≥ {min_diff:+.2f}")
    ax.set_xlim(-0.5, max(len(vals), 1) - 0.5)
    ax.set_xticks([])
    ax.set_xlabel(f"건물 (차이 순서, {verdict['n']}개)")
    ax.set_ylabel("유효 탐사율 차이 (정책 - 규칙)")
    ax.legend(loc="upper left", fontsize="small")
    word = VERDICT_KO.get(verdict["verdict"], str(verdict["verdict"]))
    head = f"{title}   " if title else ""
    ax.set_title(f"{head}이긴 건물 {verdict['n_pos']} · 진 건물 {verdict['n_neg']} · 같음 {verdict['n_tie']}"
                 f"   부호 검정 p = {verdict['p']:.3g}   판정: {word}")
    ax.grid(axis="y", alpha=0.3)
    return fig


def verdict_summary(levels: dict, *, min_diff: float, title: str | None = None) -> Figure:
    """The verdict at each tight level as bars of the mean paired difference in %p, one bar per round
    (the first seed set solid, an extra-sample round hatched), the criterion as a line, and the final verdict
    under each level. levels: {label: {"rounds": [{"seedset", "n", "mean_diff", "n_pos", "n_neg", "p"}, ...],
    "final": verdict key}} as in EXP-03's verdict.json. Nothing is recomputed."""
    setup_fonts()
    fig = Figure(figsize=(8.5, 4.8), constrained_layout=True)
    ax = fig.subplots()
    labels = list(levels)
    width, step = 0.3, 0.46  # bar width and distance between the rounds of one level (room for their labels)
    top = max([min_diff * 100] + [r["mean_diff"] * 100 for lv in levels.values() for r in lv["rounds"]])
    for i, lab in enumerate(labels):
        rounds = levels[lab]["rounds"]
        for j, r in enumerate(rounds):
            x = i + (j - (len(rounds) - 1) / 2) * step
            v = r["mean_diff"] * 100
            ax.bar(x, v, width=width, color=POS_RGB if j == 0 else "white", edgecolor=POS_RGB,
                   hatch=None if j == 0 else "//", linewidth=1.2)
            ax.text(x, v + top * 0.02, f"{v:+.2f}%p\n{r['seedset']} {r['n']}\n{r['n_pos']}승 {r['n_neg']}패\np={r['p']:.0e}",
                    ha="center", va="bottom", fontsize=7)
    ax.axhline(min_diff * 100, color=CRITERION_RGB, linestyle=":", linewidth=1.4,
               label=f"판정 기준: 평균 차이 ≥ {min_diff * 100:+.0f}%p (그리고 승 > 패, p < 0.05)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([f"{lab}\n판정: {VERDICT_KO.get(levels[lab]['final'], levels[lab]['final'])}"
                        for lab in labels])
    ax.set_ylim(min(0.0, ax.get_ylim()[0]), top * 1.55)
    ax.set_ylabel("유효 탐사율 짝 차이 평균 (%p)")
    ax.legend(loc="upper left", fontsize="small")
    ax.grid(axis="y", alpha=0.3)
    if title:
        ax.set_title(title)
    return fig


# --- Graph 3: training curve.

def _num(v: str) -> float:
    return math.nan if v in ("", None) else float(v)


def read_train_log(run: str) -> dict[str, list[float]]:
    """Columns of train_log_path(run) as float lists (empty cells -> nan)."""
    with open(c.train_log_path(run), newline="") as fh:
        rows = list(csv.DictReader(fh))
    return {k: [_num(r[k]) for r in rows] for k in c.TRAIN_LOG_COLUMNS}


def training_curve(run: str) -> Figure:
    """global_step against return rate and effective coverage of the current stage; promotions marked."""
    setup_fonts()
    log = read_train_log(run)
    steps, stages = log["global_step"], log["curriculum_stage"]
    fig = Figure(figsize=(8.0, 5.0), constrained_layout=True)
    ax_ret, ax_cov = fig.subplots(2, 1, sharex=True)
    ax_ret.plot(steps, log["return_rate"], color=_colour(0))
    ax_ret.axhline(c.PROMOTE_RETURN_RATE, color="grey", linestyle=":", linewidth=0.8,
                   label=f"승급 귀환 성공률 {c.PROMOTE_RETURN_RATE:g}")
    ax_ret.set_ylabel("귀환 성공률")
    ax_ret.set_ylim(0, 1.05)
    ax_cov.plot(steps, log["eff_coverage_mean"], color=_colour(1), label="유효 탐사율")
    ax_cov.plot(steps, log["coverage_mean"], color=_colour(1), alpha=0.4, linestyle="--", label="탐사율")
    ax_cov.set_ylabel("탐사율 평균")
    ax_cov.set_ylim(0, 1)
    ax_cov.set_xlabel("학습 step")
    for i in range(1, len(stages)):
        if stages[i] != stages[i - 1]:
            for ax in (ax_ret, ax_cov):
                ax.axvline(steps[i], color="black", linewidth=0.8, alpha=0.6)
            ax_ret.annotate(f"{int(stages[i])}단계", (steps[i], 1.0), xytext=(3, -12),
                            textcoords="offset points", fontsize="small")
    for ax in (ax_ret, ax_cov):
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize="small")
    fig.suptitle(f"학습 곡선 ({run}), 현재 단계 최근 {c.PROMOTE_WINDOW}판 평균")
    return fig


# --- Graph 4: battery left on landing.

def margin_hist(records_by_label: dict) -> Figure:
    """Histogram of battery_left of the episodes that came back, per label."""
    setup_fonts()
    fig = Figure(figsize=(7.0, 4.0), constrained_layout=True)
    ax = fig.subplots()
    lefts = {lab: [r.battery_left for r in recs if r.success] for lab, recs in records_by_label.items()}
    top = max((max(v) for v in lefts.values() if v), default=0)
    bins = range(0, top + 2, max(1, (top + 1) // 30 + 1))
    for i, (lab, vals) in enumerate(lefts.items()):
        n = len(records_by_label[lab])
        ax.hist(vals, bins=bins, histtype="step", linewidth=1.5, color=_colour(i),
                label=f"{lab} (돌아온 판 {len(vals)}/{n})")
    ax.set_xlabel("착륙할 때 남은 배터리 (걸음)")
    ax.set_ylabel("판 수")
    ax.legend(loc="best", fontsize="small")
    ax.grid(alpha=0.3)
    ax.set_title("귀환 여유 분포 (돌아온 판만)")
    return fig


# --- Graph 5: share of steps at each height.

def height_hist(traces_by_label: dict) -> Figure:
    """Share of trace.cells at each height z, per label (traces from replayed records)."""
    setup_fonts()
    counts = {}
    top = 0
    for lab, traces in traces_by_label.items():
        zs = [int(cell[0]) for tr in traces for cell in tr.cells]
        top = max([top, *(tr.building.height for tr in traces)])
        counts[lab] = zs
    fig = Figure(figsize=(7.0, 4.0), constrained_layout=True)
    ax = fig.subplots()
    k = max(len(counts), 1)
    width = 0.8 / k
    for i, (lab, zs) in enumerate(counts.items()):
        share = [zs.count(z) / len(zs) if zs else 0.0 for z in range(top)]
        ax.bar([z - 0.4 + width * (i + 0.5) for z in range(top)], share, width=width, color=_colour(i),
               label=lab)
    ax.set_xticks(range(top))
    ax.set_xlabel("높이 z (0 = 바닥)")
    ax.set_ylabel("머문 걸음의 비율")
    ax.legend(loc="best", fontsize="small")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("고도 분포")
    return fig


# --- How the design changed (one picture for the video).

NOTE_Y = 7.5  # height (%p) of the per-stage note in design_history


def design_history(stages: list[dict], *, note: str = "", clip: float = -15.0) -> Figure:
    """One column per design stage: a text box (title, what changed, where it was measured, source), its
    return rate, and its effective-coverage difference against the strong rule in %p (one bar per building set,
    e.g. validation and verdict buildings). Bars below `clip` are cut and labelled with their value.

    stage: {"title", "change", "condition", "source", "return_rate", "diffs": {set label: %p}, "note"}.
    """
    setup_fonts()
    n = len(stages)
    fig = Figure(figsize=(12.0, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(3, n, height_ratios=[0.85, 0.8, 1.6])
    sets = list(dict.fromkeys(k for s in stages for k in s["diffs"]))
    ax_ret = fig.add_subplot(gs[1, :])
    ax_d = fig.add_subplot(gs[2, :], sharex=ax_ret)
    for i, s in enumerate(stages):
        ax_t = fig.add_subplot(gs[0, i])
        ax_t.axis("off")
        ax_t.text(0.0, 1.0, s["title"], fontsize="large", fontweight="bold", va="top", transform=ax_t.transAxes)
        ax_t.text(0.0, 0.72, s["change"], fontsize="small", va="top", transform=ax_t.transAxes)
        ax_t.text(0.0, 0.22, s["condition"], fontsize="x-small", color="#555555", va="top", transform=ax_t.transAxes)
        ax_t.text(0.0, 0.02, s["source"], fontsize="x-small", color="#555555", va="bottom", transform=ax_t.transAxes)
        ax_ret.bar(i, s["return_rate"], width=0.5, color=POS_RGB if s["return_rate"] >= 0.8 else NEG_RGB)
        ax_ret.text(i, s["return_rate"] + 0.03, f"{s['return_rate']:.2f}", ha="center", fontsize="small")
        width = 0.7 / max(len(sets), 1)
        for j, key in enumerate(sets):
            if key not in s["diffs"]:
                continue
            v = s["diffs"][key]
            x = i + (j - (len(sets) - 1) / 2) * width
            shown = max(v, clip)
            ax_d.bar(x, shown, width=width * 0.95, color=_colour(j) if v >= 0 else NEG_RGB)
            y = shown + (0.4 if v >= 0 else -0.4)
            ax_d.text(x, y, f"{v:+.2f}" + ("\n(잘림)" if v < clip else ""), ha="center",
                      va="bottom" if v >= 0 else "top", fontsize="x-small")
        if s.get("note"):
            ax_d.text(i, NOTE_Y, s["note"], ha="center", va="top", fontsize="x-small", color="#333333")
    ax_ret.axhline(0.8, color=CRITERION_RGB, linestyle=":", linewidth=1.0, label="관문 3 기준 0.8")
    ax_ret.set_ylim(0, 1.15)
    ax_ret.set_ylabel("귀환 성공률")
    ax_ret.legend(loc="lower right", fontsize="x-small")
    ax_d.axhline(0, color="black", linewidth=0.8)
    ax_d.axhline(3.0, color=CRITERION_RGB, linestyle=":", linewidth=1.0, label="판정 기준 +3%p")
    ax_d.set_ylim(clip - 2.5, 8.0)
    ax_d.set_ylabel("유효 탐사율 차이 (정책 - gainlos, %p)")
    ax_d.set_xticks(range(n))
    ax_d.set_xticklabels([s["title"] for s in stages], fontsize="small")
    ax_ret.tick_params(labelbottom=False)
    handles = [Patch(facecolor=_colour(j), label=k) for j, k in enumerate(sets)]
    ax_d.legend(handles=handles + ax_d.get_legend_handles_labels()[0], fontsize="x-small", loc="lower right")
    for ax in (ax_ret, ax_d):
        ax.grid(axis="y", alpha=0.3)
    if note:
        fig.supxlabel(note, fontsize="small", color="#444444")
    return fig


# --- Graph 3 (two panels, video-plan.md 2026-12-04).

def learning_panels(left: dict, right: dict, *, left_xlabel: str, left_ylabel: str, right_xlabel: str,
                    right_ylabel: str, right_points: dict | None = None, right_line: tuple | None = None,
                    left_title: str | None = None, right_title: str | None = None, note: str = "") -> Figure:
    """Two learning-curve panels, each with its own x unit (written on its axis).

    left / right: {label: {"x": [...], "y": [...], "promotions": [x, ...]}} — lines; promotions are drawn as
    vertical marks with "승급". right_points: {label: [(x, y, text), ...]} drawn as markers in the colour of the
    line with that label. right_line: (label, y) a horizontal reference line. Nothing is computed here.
    """
    setup_fonts()
    fig = Figure(figsize=(12.5, 4.8), constrained_layout=True)
    ax_l, ax_r = fig.subplots(1, 2)
    for i, (lab, d) in enumerate(left.items()):
        col = _colour(i)
        ax_l.plot(d["x"], d["y"], color=col, label=lab, linewidth=1.4)
        for x in d.get("promotions", []):
            ax_l.axvline(x, color=col, linestyle="--", linewidth=0.9, alpha=0.8)
            ax_l.annotate("승급", (x, 1.0), xytext=(3, -10), textcoords="offset points", fontsize="x-small", color=col)
    ax_l.axhline(PROMOTE_LINE, color="grey", linestyle=":", linewidth=0.9, label=f"관문 3 기준 {PROMOTE_LINE:g}")
    ax_l.set_ylim(0, 1.08)
    ax_l.set_xlabel(left_xlabel)
    ax_l.set_ylabel(left_ylabel)
    colours = {}
    for i, (lab, d) in enumerate(right.items()):
        col = _colour(i + len(left))
        colours[lab] = col
        ax_r.plot(d["x"], d["y"], color=col, label=lab, linewidth=1.0, alpha=0.8)
    for lab, pts in (right_points or {}).items():
        col = colours.get(lab, "black")
        ax_r.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=col, markeredgecolor="black",
                  markersize=6, zorder=5)
        for x, y, text in pts:
            if text:
                ax_r.annotate(text, (x, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6)
    if right_line is not None:
        ax_r.axhline(right_line[1], color="black", linestyle="--", linewidth=1.0, label=right_line[0])
    ax_r.set_xlabel(right_xlabel)
    ax_r.set_ylabel(right_ylabel)
    for ax, title in ((ax_l, left_title), (ax_r, right_title)):
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize="x-small")
        if title:
            ax.set_title(title, fontsize="medium")
    if note:
        fig.supxlabel(note, fontsize="small", color="#444444")
    return fig
