"""EpisodeTrace -> frames, GIFs and still pictures. Owned by drone-dev3.

Contract: docs/dev/02-contracts.md, section 13. Takes traces only; it never imports the environment. Scene
scripts get traces with rollout.replay(env, building, rec.battery0, rec.actions, expect=rec).
"""
from __future__ import annotations

from pathlib import Path

import imageio.v3 as iio
import numpy as np

from . import contract as c
from . import render

LANDED = "LANDED"
BATTERY_OUT = "BATTERY OUT"
PANEL_GAP_PX = 8


def known_at(trace: c.EpisodeTrace, t: int) -> np.ndarray:
    """The drone's map after step t, from trace.reveal_step; values come from trace.building.grid."""
    grid = trace.building.grid
    rs = trace.reveal_step
    seen = (rs >= 0) & (rs <= t)
    known = np.full(grid.shape, c.K_UNKNOWN, dtype=np.uint8)
    known[seen & (grid == c.FREE)] = c.K_FREE
    known[seen & (grid != c.FREE)] = c.K_BLOCKED
    return known


def n_steps(trace: c.EpisodeTrace) -> int:
    return len(trace.cells) - 1


def end_word(trace: c.EpisodeTrace) -> str:
    return LANDED if trace.success else BATTERY_OUT


def frame_lines(trace: c.EpisodeTrace, t: int, title: str | None = None) -> list[str]:
    """Caption lines of frame t: [title], numbers line, end line (empty until the last frame)."""
    b, home = trace.battery[t], trace.dist_home[t]
    lines = [title] if title is not None else []
    lines.append(f"step {t}  cov {trace.coverage[t]:.2f}  batt {b}  margin {b - home}")
    lines.append(end_word(trace) if t == n_steps(trace) else "")
    return lines


def _picture(trace: c.EpisodeTrace, t: int, view: str) -> np.ndarray:
    known = known_at(trace, t)
    cells = trace.cells[: t + 1]
    if view == "top":
        return render.draw_top(trace.building, known, cells, battery=trace.battery[t], battery0=trace.battery0)
    if view == "layers":
        return render.draw_layers(trace.building, known, cells)
    raise ValueError(f"view must be 'top' or 'layers', not {view!r}")


def trace_frames(trace: c.EpisodeTrace, *, view: str = "top", title: str | None = None) -> list[np.ndarray]:
    """One frame per step, steps + 1 in all (frame 0 is just after take-off)."""
    return [render.caption(_picture(trace, t, view), frame_lines(trace, t, title)) for t in range(n_steps(trace) + 1)]


def _pad_to(frame: np.ndarray, h: int, w: int) -> np.ndarray:
    if frame.shape[:2] == (h, w):
        return frame
    out = np.zeros((h, w, 3), dtype=np.uint8)
    out[: frame.shape[0], : frame.shape[1]] = frame
    return out


def side_by_side(traces, labels, *, title: str | None = None) -> list[np.ndarray]:
    """Top-view frames of several traces next to each other, as many frames as the longest trace.

    A shorter trace keeps showing its last frame. All frames have the same size.
    """
    traces, labels = list(traces), list(labels)
    if len(traces) != len(labels) or not traces:
        raise ValueError("side_by_side needs one label per trace and at least one trace")
    per = [trace_frames(tr, view="top", title=lab) for tr, lab in zip(traces, labels)]
    h = max(f[0].shape[0] for f in per)
    widths = [max(fr.shape[1] for fr in f) for f in per]
    n = max(len(f) for f in per)
    gap = np.zeros((h, PANEL_GAP_PX, 3), dtype=np.uint8)
    out = []
    for i in range(n):
        parts = []
        for k, f in enumerate(per):
            if k:
                parts.append(gap)
            parts.append(_pad_to(f[min(i, len(f) - 1)], h, widths[k]))
        frame = np.concatenate(parts, axis=1)
        out.append(render.caption(frame, [title]) if title is not None else frame)
    return out


def write_gif(frames, path, *, fps: int = 10) -> Path:
    """Write frames as a looping GIF at `fps`.

    Pillow folds a frame identical to the one before it into that frame (adding its duration), so playback time
    is kept. Frames from trace_frames / side_by_side always differ (the step number changes), so none is folded.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.asarray(f, dtype=np.uint8) for f in frames]
    if not frames:
        raise ValueError("no frames")
    shape = frames[0].shape
    if any(f.shape != shape for f in frames):
        raise ValueError("all frames must have the same size")
    iio.imwrite(path, np.stack(frames), extension=".gif", duration=1000.0 / fps, loop=0, optimize=False)
    return path


def write_still(frame, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.asarray(frame, dtype=np.uint8))
    return path
