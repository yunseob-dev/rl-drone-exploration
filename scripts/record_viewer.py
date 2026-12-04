"""Record the 3D viewer of one episode as an MP4 (main) and a GIF (preview). Owned by drone-dev3.

Decision 20: the viewer page is opened in headless Chromium (playwright); for every video frame the step slider
and the camera are set explicitly (window.drawFrame), then the page is captured. Nothing depends on animation
time, so the same commit and arguments give the same frames.

    uv run python scripts/record_viewer.py --policy nearest --building stage4:2000000 --battery L0.25 \\
        --out-dir outputs/scenes/scene1_intro --name viewer3d     # -> scene1_intro/viewer3d/
    uv run python scripts/record_viewer.py --record <eval record name> --seed 3000123 --out-dir ... --name ...

Camera: it orbits the building's centre at --elev (height of the eye) and --radius, starting at --azim degrees
and turning --deg-per-frame degrees each video frame. Each drone step lasts --frames-per-step video frames; the
last step is held for --hold seconds. Browser: playwright's default, else $DRONE_RL_CHROMIUM, else
/opt/pw-browsers/chromium-*/chrome-linux64/chrome.
"""
from __future__ import annotations

import argparse
import glob
import io
import math
import os
from pathlib import Path

import imageio.v2 as iio2
import imageio.v3 as iio
import numpy as np
from PIL import Image

import scene_common as sc

from drone_rl import contract as c
from drone_rl import render, viewer

CHROMIUM_ENV = "DRONE_RL_CHROMIUM"
CHROMIUM_GLOB = "/opt/pw-browsers/chromium-*/chrome-linux64/chrome"


def launch(pw):
    """Chromium from playwright's default location, then $DRONE_RL_CHROMIUM, then /opt/pw-browsers."""
    try:
        return pw.chromium.launch()
    except Exception as first:  # noqa: BLE001 - try the next location
        candidates = [os.environ.get(CHROMIUM_ENV)] + sorted(glob.glob(CHROMIUM_GLOB))
        for exe in filter(None, candidates):
            if Path(exe).exists():
                return pw.chromium.launch(executable_path=exe)
        raise RuntimeError(f"no Chromium found (playwright default, ${CHROMIUM_ENV}, {CHROMIUM_GLOB})") from first


def camera(i: int, *, azim: float, deg_per_frame: float, elev: float, radius: float) -> dict:
    a = math.radians(azim + deg_per_frame * i)
    return {"x": radius * math.cos(a), "y": radius * math.sin(a), "z": elev}


def frame_plan(steps: int, *, frames_per_step: int, hold_frames: int) -> list[int]:
    """The drone step shown in each video frame: every step frames_per_step times, then the last one held."""
    return [t for t in range(steps + 1) for _ in range(frames_per_step)] + [steps] * hold_frames


def capture(html_path: Path, plan: list[int], *, width: int, height: int, cam: dict) -> list[np.ndarray]:
    from playwright.sync_api import sync_playwright

    frames = []
    with sync_playwright() as pw:
        browser = launch(pw)
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(html_path.resolve().as_uri() + "#record")
            page.wait_for_function("typeof window.drawFrame === 'function'")
            for i, t in enumerate(plan):
                page.evaluate("([t, eye]) => window.drawFrame(t, eye)", [t, camera(i, **cam)])
                frames.append(iio.imread(io.BytesIO(page.screenshot(type="png")))[..., :3])
            if errors:
                raise RuntimeError(f"page errors: {errors[:3]}")
        finally:
            browser.close()
    return frames


def write_mp4(frames, path: Path, fps: int) -> Path:
    with iio2.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1,
                         ffmpeg_log_level="error") as w:
        for f in frames:
            w.append_data(f)
    return path


def preview(frames, *, every: int, width: int) -> list[np.ndarray]:
    out = []
    for f in frames[::every] + ([] if (len(frames) - 1) % every == 0 else [frames[-1]]):
        im = Image.fromarray(f)
        h = round(im.height * width / im.width)
        out.append(np.asarray(im.resize((width, h), Image.LANCZOS)))
    return out


def episode(args):
    """(trace, description dict)."""
    if args.record:
        recs = [r for r in sc.load_records(args.record) if r.seed == args.seed and r.rep == 0]
        if len(recs) != 1:
            raise SystemExit(f"record {args.record!r} has {len(recs)} rep-0 rows for seed {args.seed}")
        rec = recs[0]
        return sc.replay_record(rec), {"record": args.record, "seed": args.seed, "policy": rec.method,
                                       "run": rec.run, "pct": rec.pct, "building": f"{rec.family}:{rec.seed}",
                                       "battery0": rec.battery0}
    if not (args.policy and args.building and args.battery):
        raise SystemExit("give --record and --seed, or --policy, --building and --battery")
    return sc.run_spec(args.policy, args.building, args.battery), {
        "policy": args.policy, "building": args.building, "battery": args.battery}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy")
    ap.add_argument("--building")
    ap.add_argument("--battery")
    ap.add_argument("--record", help="evaluation record name (contract.record_name)")
    ap.add_argument("--seed", type=int, help="building seed within --record")
    ap.add_argument("--out-dir", required=True, help="scene folder; files go to <out-dir>/<name>/")
    ap.add_argument("--name", default="viewer3d")
    ap.add_argument("--title")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames-per-step", type=int, default=3, help="video frames per drone step")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds the last step is held")
    ap.add_argument("--azim", type=float, default=-130.0, help="starting camera angle (degrees)")
    ap.add_argument("--deg-per-frame", type=float, default=0.25, help="camera turn per video frame (0 = still)")
    ap.add_argument("--elev", type=float, default=1.3, help="camera eye height (plotly scene units)")
    ap.add_argument("--radius", type=float, default=2.0, help="camera eye distance in the ground plane")
    ap.add_argument("--gif-every", type=int, default=6, help="keep every n-th frame in the preview GIF")
    ap.add_argument("--gif-width", type=int, default=480)
    ap.add_argument("--stills", default="", help="comma-separated drone steps saved as PNG (e.g. 0,70,last)")
    ap.add_argument("--fake", action="store_true", help="mark the output as made from stand-in data")
    return ap


def main(argv=None) -> list[np.ndarray]:
    args = parser().parse_args(argv)

    out = Path(args.out_dir) / args.name  # its own folder, so its meta.json does not replace the scene's
    if not args.fake and not str(out.resolve()).startswith(str(c.scene_dir("dev3_check").resolve())):
        if sc.is_dirty():
            raise SystemExit("the checkout has uncommitted code changes; commit first (a dirty scene is not used)")
    trace, what = episode(args)
    return _record(trace, what, args)


def record_trace(trace: c.EpisodeTrace, out_dir, name: str, *, what: dict, fake: bool = False, decisions=None,
                 **options):
    """Record an episode the caller already has (scene scripts). options are the command-line options
    (width=..., deg_per_frame=..., stills="70,last", ...); the rest keep their defaults."""
    args = parser().parse_args(["--out-dir", str(out_dir), "--name", name] + (["--fake"] if fake else []))
    for k, v in options.items():
        if not hasattr(args, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(args, k, v)
    args.decisions = decisions  # optional goal / candidate marks (viewer.build_payload)
    return _record(trace, what, args)


def _record(trace: c.EpisodeTrace, what: dict, args) -> list[np.ndarray]:
    out = Path(args.out_dir) / args.name
    out.mkdir(parents=True, exist_ok=True)
    steps = len(trace.cells) - 1
    title = args.title or sc.tag("  ".join(str(v) for v in what.values() if v is not None), args.fake)
    page = viewer.write_html(trace, out / f"{args.name}.html", title=title, inline=False,
                             decisions=getattr(args, "decisions", None))
    hold_frames = round(args.hold * args.fps)
    plan = frame_plan(steps, frames_per_step=args.frames_per_step, hold_frames=hold_frames)
    cam = {"azim": args.azim, "deg_per_frame": args.deg_per_frame, "elev": args.elev, "radius": args.radius}
    frames = capture(page, plan, width=args.width, height=args.height, cam=cam)

    mp4 = write_mp4(frames, out / f"{args.name}.mp4", args.fps)
    gif = out / f"{args.name}_preview.gif"
    iio.imwrite(gif, np.stack(preview(frames, every=args.gif_every, width=args.gif_width)), extension=".gif",
                duration=1000.0 * args.gif_every / args.fps, loop=0)
    stills = []
    for s in filter(None, args.stills.split(",")):
        t = steps if s == "last" else min(int(s), steps)
        i = plan.index(t) + args.frames_per_step - 1 if t < steps else len(plan) - 1
        stills.append(str(viewer_still(frames[i], out / f"{args.name}_step{t:03d}.png")))
    c.write_run_meta(out, scene_video=args.name, fake=args.fake, **what, steps=steps,
                     coverage=float(trace.coverage[-1]), success=bool(trace.success), width=args.width,
                     height=args.height, fps=args.fps, frames=len(frames), seconds=len(frames) / args.fps,
                     frames_per_step=args.frames_per_step, hold=args.hold, camera=cam, gif_every=args.gif_every,
                     gif_width=args.gif_width, outputs=[mp4.name, gif.name, page.name] + [Path(p).name for p in stills])
    print(f"{mp4}  {len(frames)} frames, {len(frames) / args.fps:.1f}s")
    return frames


def hstack_videos(paths, out: Path, *, fps: int, width: int = 960, gap: int = 8, still: Path | None = None,
                  footer: list[str] | None = None) -> int:
    """Put MP4s side by side, each scaled to `width`, streaming frame by frame. A shorter video keeps showing
    its last frame. footer: text lines under every frame (render.caption). Returns the frame count; with
    `still`, the last combined frame is also saved as PNG."""
    readers = [iio2.get_reader(p) for p in paths]
    try:
        counts = [r.count_frames() for r in readers]
        last = [None] * len(readers)
        n = max(counts)
        with iio2.get_writer(out, fps=fps, codec="libx264", quality=8, macro_block_size=1,
                             ffmpeg_log_level="error") as w:
            for i in range(n):
                parts = []
                for k, r in enumerate(readers):
                    if i < counts[k]:
                        im = Image.fromarray(r.get_data(i))
                        last[k] = np.asarray(im.resize((width, round(im.height * width / im.width)), Image.LANCZOS))
                    if k:
                        parts.append(np.full((last[k].shape[0], gap, 3), 255, np.uint8))
                    parts.append(last[k])
                frame = np.concatenate(parts, axis=1)
                if footer:
                    frame = render.caption(frame, footer)
                w.append_data(frame)
        if still is not None:
            iio.imwrite(still, frame)
    finally:
        for r in readers:
            r.close()
    return n


def viewer_still(frame, path: Path) -> Path:
    iio.imwrite(path, frame)
    return path


if __name__ == "__main__":
    main()
