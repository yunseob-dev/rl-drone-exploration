"""Assemble the slide video: exported Figma slides with subtitles under them and scene clips played inside them.

    uv run python scripts/make_slide_video.py --slides docs/video/slides/slides.json --out outputs/video/slides_v1.mp4
    uv run python scripts/make_slide_video.py --until 1-3 --out outputs/video/slides_test.mp4 --allow-dirty  # a part

Written by the orchestration session at the user's request (2026-12-04). Clip and korean_font_path came from the
earlier draft assembler make_video.py (dev3), removed with the drafts on 2026-12-06.

slides.json:
    {"resolution": [1920, 1080], "fps": 30, "png_dir": "outputs/video/slides/png",
     "slides": [{"id": "1-2", "seconds": 26, "narration": "문장. 문장.",
                 "clip": "outputs/scenes/...mp4", "clip_rect": [x, y, w, h], "clip_start": 0, "clip_speed": 1}, ...]}

- Frame: the slide (<png_dir>/<id>.png, exported from Figma at the resolution) scaled to the top SLIDE_SHARE of the
  frame height and centred on white; the band under it carries the subtitle. No audio.
- Subtitles: the slide's narration split into sentences. Each sentence shows for a share of the slide's `seconds`
  proportional to its length, so the subtitle follows the slide.
- A slide with `clip` plays the clip inside `clip_rect` (slide coordinates: the poster frame's place on the slide).
  It shows the clip's first frame until `clip_start` seconds into the slide (default 0, so the clip can start when
  the subtitle reaches it), plays at `clip_speed` (default 1), and holds its last frame to the end.
- --until <id> renders the slides up to and including that one (for drafts).
- The output must stay under MAX_MB (GitHub refuses files over 100 MB).
- outputs/video/slides/meta.json records the commit, the slides.json SHA-256, the duration and the size.
  Uncommitted changes to slides.json or this script stop the run, unless --allow-dirty (checks only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import imageio.v2 as iio2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drone_rl import contract as c

MAX_MB = 90.0
CRF = "23"
SLIDE_SHARE = 5 / 6  # slide height as a share of the frame height; the rest is the subtitle band
BAND_RGB = (20, 20, 20)
SUB_RGB = (255, 255, 255)
SUB_SIZE = 0.04  # subtitle font size as a share of the frame height
SUB_MARGIN = 0.06  # left/right margin of the subtitle as a share of the frame width


def korean_font_path() -> str:
    """The file of the Korean font plots uses (AppleSDGothicNeo, NanumGothic, Noto Sans CJK KR in that order)."""
    from matplotlib import font_manager

    from drone_rl import plots

    name = plots.korean_font()
    if name is None:
        raise SystemExit("no Korean font installed (apt-get install -y fonts-nanum, then rm -rf ~/.cache/matplotlib)")
    return font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)


class Clip:
    """Frames of an MP4 or GIF by time, read in order (it only moves forward, as the video does)."""

    def __init__(self, path: Path):
        if path.suffix.lower() == ".gif":
            import imageio.v3 as iio

            frames = iio.imread(path, index=None)
            dur = iio.immeta(path).get("duration") or 100  # ms per frame (Pillow); one value for the whole GIF
            self.frames = [f[..., :3] for f in frames]
            self.fps = 1000.0 / float(dur if not isinstance(dur, (list, tuple)) else dur[0])
            self.reader = None
            self.n = len(self.frames)
        else:
            self.reader = iio2.get_reader(path)
            self.fps = float(self.reader.get_meta_data().get("fps", 30))
            self.n = self.reader.count_frames()
            self._it = iter(self.reader)
            self._i, self._cur = -1, None

    def at(self, t: float) -> np.ndarray:
        i = min(self.n - 1, max(0, int(t * self.fps + 1e-9)))
        if self.reader is None:
            return self.frames[i]
        while self._i < i:
            try:
                self._cur = next(self._it)
            except StopIteration:
                break
            self._i += 1
        return self._cur[..., :3]

    def close(self):
        if self.reader is not None:
            self.reader.close()


def layout(w: int, h: int) -> dict:
    """Where the slide and the subtitle band sit in a w x h frame."""
    sh = round(h * SLIDE_SHARE)
    sw = round(sh * w / h)
    return {"slide": (sw, sh), "ox": (w - sw) // 2, "scale": sw / w, "band": (sh, h - sh)}


def sentences(text: str) -> list[str]:
    """The narration split after '.', '?' or '!' followed by a space (Korean sentence ends)."""
    return [p.strip() for p in re.split(r"(?<=[.?!])\s+", text.strip()) if p.strip()]


def subtitle_times(text: str, seconds: float) -> list[tuple[float, str]]:
    """(start time in the slide, sentence) for each sentence; durations proportional to sentence length."""
    parts = sentences(text)
    total = sum(len(p) for p in parts) or 1
    out, t = [], 0.0
    for p in parts:
        out.append((t, p))
        t += seconds * len(p) / total
    return out


def check(spec: dict, root: Path) -> list[str]:
    """Missing files and bad rectangles, as messages (empty when the spec can be rendered)."""
    w, h = spec["resolution"]
    errs = []
    for s in spec["slides"]:
        png = root / spec["png_dir"] / f"{s['id']}.png"
        if not png.exists():
            errs.append(f"{s['id']}: missing {png}")
        if s.get("clip"):
            if not (root / s["clip"]).exists():
                errs.append(f"{s['id']}: missing clip {s['clip']}")
            x, y, rw, rh = s["clip_rect"]
            if x < 0 or y < 0 or x + rw > w or y + rh > h or rw <= 0 or rh <= 0:
                errs.append(f"{s['id']}: clip_rect {s['clip_rect']} outside {w}x{h}")
    return errs


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    """Lines no wider than width, broken at spaces (a word longer than the width gets its own line)."""
    lines, cur = [], ""
    for word in text.split(" "):
        cand = word if not cur else cur + " " + word
        if draw.textlength(cand, font=font) <= width or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def compose(slide_png: Path, subtitle: str | None, w: int, h: int, font) -> np.ndarray:
    """One still frame: the scaled slide on white and the subtitle band under it."""
    lay = layout(w, h)
    frame = Image.new("RGB", (w, h), (255, 255, 255))
    frame.paste(Image.open(slide_png).convert("RGB").resize(lay["slide"], Image.LANCZOS), (lay["ox"], 0))
    top, bh = lay["band"]
    draw = ImageDraw.Draw(frame)
    draw.rectangle([0, top, w, h], fill=BAND_RGB)
    if subtitle and font is not None:
        lines = _wrap(draw, subtitle, font, int(w * (1 - 2 * SUB_MARGIN)))
        lh = int(font.size * 1.35)
        y = top + (bh - lh * len(lines)) // 2
        for line in lines:
            draw.text(((w - draw.textlength(line, font=font)) / 2, y), line, font=font, fill=SUB_RGB)
            y += lh
    return np.asarray(frame)


def slide_frames(s: dict, *, root: Path, png_dir: str, w: int, h: int, fps: int, font=None):
    """Frames of one slide: slide + current subtitle, with the clip pasted into its rectangle when there is one."""
    n = round(s["seconds"] * fps)
    subs = subtitle_times(s.get("narration", ""), s["seconds"]) or [(0.0, None)]
    stills = [compose(root / png_dir / f"{s['id']}.png", text, w, h, font) for _, text in subs]
    starts = [t for t, _ in subs]
    lay = layout(w, h)
    clip = None
    if s.get("clip"):
        x, y, rw, rh = s["clip_rect"]
        k = lay["scale"]
        cx, cy, cw, ch = lay["ox"] + round(x * k), round(y * k), round(rw * k), round(rh * k)
        start, speed = float(s.get("clip_start", 0)), float(s.get("clip_speed", 1))
        clip = Clip(root / s["clip"])
    try:
        j = 0
        for i in range(n):
            t = i / fps
            while j + 1 < len(starts) and t >= starts[j + 1]:
                j += 1
            if clip is None:
                yield stills[j]
                continue
            frame = stills[j].copy()
            src = Image.fromarray(clip.at(max(0.0, t - start) * speed)).resize((cw, ch), Image.LANCZOS)
            frame[cy:cy + ch, cx:cx + cw] = np.asarray(src)
            yield frame
    finally:
        if clip is not None:
            clip.close()


def render(spec: dict, out: Path, *, root: Path, font=None) -> dict:
    w, h = spec["resolution"]
    fps = int(spec.get("fps", 30))
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    with iio2.get_writer(out, fps=fps, codec="libx264", macro_block_size=1, ffmpeg_log_level="error",
                         pixelformat="yuv420p", ffmpeg_params=["-crf", CRF, "-preset", "medium",
                                                               "-movflags", "+faststart"]) as wr:
        for s in spec["slides"]:
            for frame in slide_frames(s, root=root, png_dir=spec["png_dir"], w=w, h=h, fps=fps, font=font):
                wr.append_data(frame)
                frames += 1
    return {"frames": frames, "fps": fps, "seconds": frames / fps, "resolution": [w, h],
            "slide_ids": [s["id"] for s in spec["slides"]]}


def code_dirty(paths) -> bool:
    res = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal", "--", *map(str, paths),
                          "scripts/make_slide_video.py"], cwd=c.repo_root(), capture_output=True, text=True,
                         check=True)
    return bool(res.stdout.strip())


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slides", default="docs/video/slides/slides.json")
    ap.add_argument("--out", default="outputs/video/slides_v1.mp4")
    ap.add_argument("--until", help="render the slides up to and including this id")
    ap.add_argument("--allow-dirty", action="store_true", help="for checks only; meta.json then says dirty")
    args = ap.parse_args(argv)
    root = c.repo_root()
    spec_path = root / args.slides
    spec = json.loads(spec_path.read_text())
    if args.until:
        ids = [s["id"] for s in spec["slides"]]
        if args.until not in ids:
            sys.exit(f"--until {args.until}: no such slide ({', '.join(ids)})")
        spec["slides"] = spec["slides"][:ids.index(args.until) + 1]
    errs = check(spec, root)
    if errs:
        sys.exit("\n".join(errs))
    if not args.allow_dirty and code_dirty([spec_path]):
        sys.exit("slides.json or make_slide_video.py has uncommitted changes; commit first (or --allow-dirty)")
    w, h = spec["resolution"]
    font = ImageFont.truetype(korean_font_path(), round(h * SUB_SIZE))
    out = root / args.out
    info = render(spec, out, root=root, font=font)
    size_mb = out.stat().st_size / 1e6
    if size_mb >= MAX_MB:
        sys.exit(f"{out} is {size_mb:.1f} MB (limit {MAX_MB}); raise CRF")
    c.write_run_meta((root / spec["png_dir"]).parent, video=str(out.relative_to(root)), slides=args.slides,
                     slides_sha256=hashlib.sha256(spec_path.read_bytes()).hexdigest(), size_mb=round(size_mb, 2),
                     crf=CRF, until=args.until, **info)
    print(f"{out}  {info['seconds']:.1f} s  {size_mb:.1f} MB")
    return info


if __name__ == "__main__":
    main()
