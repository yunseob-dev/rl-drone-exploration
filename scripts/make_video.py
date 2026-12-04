"""Assemble the video draft from a storyboard (JSON) into one H.264 MP4. Owned by drone-dev3.

    uv run python scripts/make_video.py --storyboard docs/video/storyboard.json --out outputs/video/draft_v1.mp4

Storyboard:
    {"resolution": [1280, 720], "fps": 30,
     "segments": [{"id": "s01", "title": "...", "start": 0, "end": 50,
                   "visuals": [{"kind": "card", "text": "제목\\n부제", "seconds": 5},
                               {"kind": "clip", "path": "...mp4|gif", "seconds": 20, "speed": 1},
                               {"kind": "still", "path": "...png", "seconds": 8}],
                   "subtitles": [{"t": 0.0, "text": "..."}]}]}

- A segment lasts end - start seconds. Its visuals play one after another; if they are shorter than the segment the
  last frame is held, if longer they are cut at the segment's end.
- card: black background, the text centred (the first line larger). clip: scaled to fit (aspect kept, black bars;
  below the segment title and above the subtitle band, so neither covers the picture),
  played at `speed`; held on its last frame when shorter than `seconds`, cut when longer. still: scaled to fit.
- subtitles: `t` is seconds from the segment's start. Each one shows until the next subtitle's t or the segment's
  end, on a translucent band at the bottom. The segment title is shown small at the top right.
- Each segment fades in from black over FADE seconds.
- Paths are relative to the repository root. A missing file stops the script before anything is rendered.
- The output must stay under MAX_MB (the repository will be public; GitHub refuses files over 100 MB).
- outputs/video/meta.json records the commit, the storyboard's SHA-256, the duration and the size. A storyboard or
  code with uncommitted changes stops the script (outputs/ excluded), unless --allow-dirty (checks only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import imageio.v2 as iio2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from drone_rl import contract as c

MAX_MB = 90.0
FADE = 0.3  # seconds of fade from black at the start of each segment
SUB_BAND = 0.14  # subtitle band height as a share of the frame height
SUB_ALPHA = 0.6  # opacity of the subtitle band
TITLE_SIZE = 0.03  # segment title font size as a share of the frame height
TITLE_PAD = 0.012  # padding around the segment title, as a share of the frame height
SUB_SIZE = 0.045
CARD_SIZES = (0.075, 0.045)  # first line, other lines
CRF = "23"  # x264 quality; raise to shrink the file


# --- Fonts.

def korean_font_path() -> str:
    """The file of the Korean font plots uses (AppleSDGothicNeo, NanumGothic, Noto Sans CJK KR in that order)."""
    from matplotlib import font_manager

    from drone_rl import plots

    name = plots.korean_font()
    if name is None:
        raise SystemExit("no Korean font installed (apt-get install -y fonts-nanum, then rm -rf ~/.cache/matplotlib)")
    return font_manager.findfont(font_manager.FontProperties(family=name), fallback_to_default=False)


class Fonts:
    def __init__(self, height: int):
        path = korean_font_path()
        self.path = path
        self._cache: dict[int, ImageFont.FreeTypeFont] = {}
        self.h = height

    def at(self, share: float) -> ImageFont.FreeTypeFont:
        px = max(10, round(share * self.h))
        if px not in self._cache:
            self._cache[px] = ImageFont.truetype(self.path, px)
        return self._cache[px]


# --- Pictures.

def fit(img: np.ndarray, w: int, h: int, area: tuple[int, int] | None = None) -> np.ndarray:
    """Scale an RGB image to fit the rows area = (top, bottom) of a w x h black frame (default the whole frame),
    aspect kept and centred there. The rows outside are left for the segment title and the subtitles."""
    top, bottom = (0, h) if area is None else area
    im = Image.fromarray(img[..., :3].astype(np.uint8))
    scale = min(w / im.width, (bottom - top) / im.height)
    nw, nh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
    im = im.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (w, h))
    out.paste(im, ((w - nw) // 2, top + (bottom - top - nh) // 2))
    return np.asarray(out)


def title_band(h: int) -> int:
    """Rows at the top taken by the segment title box (overlay draws it there)."""
    return round(TITLE_SIZE * h) + 4 * round(TITLE_PAD * h)


def wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines = []
    for para in text.split("\n"):
        line = ""
        for ch in para:
            if draw.textlength(line + ch, font=font) > width and line:
                lines.append(line)
                line = ch
            else:
                line += ch
        lines.append(line)
    return lines


def card(text: str, w: int, h: int, fonts: Fonts) -> np.ndarray:
    im = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(im)
    parts = text.split("\n")
    rows = []  # (line, font)
    for i, part in enumerate(parts):
        font = fonts.at(CARD_SIZES[0] if i == 0 else CARD_SIZES[1])
        rows += [(ln, font) for ln in wrap(d, part, font, int(w * 0.85))]
    gaps = [round(f.size * 1.4) for _, f in rows]
    y = (h - sum(gaps)) // 2
    for (ln, font), g in zip(rows, gaps):
        d.text(((w - d.textlength(ln, font=font)) // 2, y), ln, font=font, fill=(255, 255, 255))
        y += g
    return np.asarray(im)


def overlay(frame: np.ndarray, title: str | None, subtitle: str | None, fonts: Fonts) -> np.ndarray:
    """The segment title at the top right and the subtitle on a translucent band at the bottom."""
    if not title and not subtitle:
        return frame
    h, w = frame.shape[:2]
    im = Image.fromarray(frame).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    if title:
        font = fonts.at(TITLE_SIZE)
        tw = d.textlength(title, font=font)
        pad = round(TITLE_PAD * h)
        d.rectangle((w - tw - 3 * pad, pad, w - pad, pad + font.size + 2 * pad), fill=(0, 0, 0, 110))
        d.text((w - tw - 2 * pad, 2 * pad), title, font=font, fill=(255, 255, 255, 230))
    if subtitle:
        font = fonts.at(SUB_SIZE)
        lines = wrap(d, subtitle, font, int(w * 0.9))
        band = max(round(SUB_BAND * h), len(lines) * round(font.size * 1.35) + round(0.03 * h))
        d.rectangle((0, h - band, w, h), fill=(0, 0, 0, round(255 * SUB_ALPHA)))
        y = h - band + (band - len(lines) * round(font.size * 1.35)) // 2
        for ln in lines:
            d.text(((w - d.textlength(ln, font=font)) // 2, y), ln, font=font, fill=(255, 255, 255, 255))
            y += round(font.size * 1.35)
    return np.asarray(Image.alpha_composite(im, layer).convert("RGB"))


# --- Sources.

class Clip:
    """Frames of an MP4 or GIF by time, read in order (it only moves forward, as the video does)."""

    def __init__(self, path: Path):
        self.path = path
        if path.suffix.lower() == ".gif":
            import imageio.v3 as iio

            frames = iio.imread(path, index=None)
            meta = iio.immeta(path)
            dur = meta.get("duration") or 100  # ms per frame (Pillow); one value for the whole GIF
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

    def seconds(self) -> float:
        return self.n / self.fps

    def close(self):
        if self.reader is not None:
            self.reader.close()


def visual_frames(v: dict, *, root: Path, w: int, h: int, fps: int, fonts: Fonts,
                  area: tuple[int, int] | None = None):
    """Yield the visual's frames for its `seconds`. Clips and stills fit in the rows `area` (cards use them all)."""
    n = round(float(v["seconds"]) * fps)
    kind = v["kind"]
    if kind == "card":
        img = card(v.get("text", ""), w, h, fonts)
        for _ in range(n):
            yield img
    elif kind == "still":
        img = fit(iio2.imread(root / v["path"]), w, h, area)
        for _ in range(n):
            yield img
    elif kind == "clip":
        clip = Clip(root / v["path"])
        speed = float(v.get("speed", 1))
        last = None
        try:
            for k in range(n):
                src = clip.at(k / fps * speed)
                if src is not last:
                    last, img = src, fit(src, w, h, area)
                yield img
        finally:
            clip.close()
    else:
        raise SystemExit(f"unknown visual kind {kind!r}")


# --- The storyboard.

def check_storyboard(sb: dict, root: Path) -> list[str]:
    """Problems that stop the script before rendering (missing files, bad kinds, bad times)."""
    problems = []
    if len(sb.get("resolution", [])) != 2:
        problems.append("resolution must be [width, height]")
    prev_end = None
    for s in sb.get("segments", []):
        sid = s.get("id", "?")
        if not s["end"] > s["start"]:
            problems.append(f"{sid}: end must be after start")
        if prev_end is not None and abs(s["start"] - prev_end) > 1e-9:
            problems.append(f"{sid}: starts at {s['start']} but the previous segment ends at {prev_end}")
        prev_end = s["end"]
        for v in s.get("visuals", []):
            if v.get("kind") not in ("card", "clip", "still"):
                problems.append(f"{sid}: unknown visual kind {v.get('kind')!r}")
            elif v["kind"] != "card" and not (root / v.get("path", "")).is_file():
                problems.append(f"{sid}: missing file {v.get('path')}")
            if not float(v.get("seconds", 0)) > 0:
                problems.append(f"{sid}: a visual needs seconds > 0")
        for sub in s.get("subtitles", []):
            if not 0 <= float(sub["t"]) < s["end"] - s["start"]:
                problems.append(f"{sid}: subtitle at t={sub['t']} is outside the segment (t counts from its start)")
    return problems


def subtitle_at(subs: list[dict], t: float) -> str | None:
    cur = None
    for sub in sorted(subs, key=lambda s: float(s["t"])):
        if float(sub["t"]) <= t + 1e-9:
            cur = sub["text"]
    return cur


def segment_frames(s: dict, *, root: Path, w: int, h: int, fps: int, fonts: Fonts):
    n = round((s["end"] - s["start"]) * fps)
    fade_n = round(FADE * fps)
    # pictures sit between the segment title (top) and the subtitle band (bottom), so neither covers them
    area = (title_band(h) if s.get("title") else 0, h - round(SUB_BAND * h) if s.get("subtitles") else h)
    gen = (f for v in s.get("visuals", [])
           for f in visual_frames(v, root=root, w=w, h=h, fps=fps, fonts=fonts, area=area))
    last = np.zeros((h, w, 3), np.uint8)
    subs = s.get("subtitles", [])
    for k in range(n):
        frame = next(gen, None)
        last = last if frame is None else frame
        out = overlay(last, s.get("title"), subtitle_at(subs, k / fps), fonts)
        if k < fade_n:
            out = (out.astype(np.float32) * (k + 1) / (fade_n + 1)).astype(np.uint8)
        yield out


def render(sb: dict, out: Path, *, root: Path) -> dict:
    w, h = (int(v) for v in sb["resolution"])
    fps = int(sb.get("fps", 30))
    fonts = Fonts(h)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    with iio2.get_writer(out, fps=fps, codec="libx264", macro_block_size=1, ffmpeg_log_level="error",
                         pixelformat="yuv420p", ffmpeg_params=["-crf", CRF, "-preset", "medium",
                                                               "-movflags", "+faststart"]) as wr:
        for s in sb["segments"]:
            for frame in segment_frames(s, root=root, w=w, h=h, fps=fps, fonts=fonts):
                wr.append_data(frame)
                frames += 1
    return {"frames": frames, "fps": fps, "seconds": frames / fps, "resolution": [w, h], "font": fonts.path}


def stills(out: Path, sb: dict, still_dir: Path) -> list[str]:
    """One PNG per segment, from the middle of the segment, for checking."""
    still_dir.mkdir(parents=True, exist_ok=True)
    names = []
    with iio2.get_reader(out) as r:
        fps = r.get_meta_data()["fps"]
        n = r.count_frames()
        for s in sb["segments"]:
            i = min(n - 1, round((s["start"] + s["end"]) / 2 * fps))
            path = still_dir / f"{s.get('id', 'seg')}.png"
            iio2.imwrite(path, r.get_data(i))
            names.append(path.name)
    return names


def code_dirty(paths) -> bool:
    res = subprocess.run(["git", "status", "--porcelain", "--untracked-files=normal", "--", *map(str, paths),
                          "scripts/make_video.py"], cwd=c.repo_root(), capture_output=True, text=True, check=True)
    return bool(res.stdout.strip())


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storyboard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stills", help="folder for one still per segment (default: <out stem>_stills next to out)")
    ap.add_argument("--allow-dirty", action="store_true", help="for checks only; meta.json then says dirty")
    args = ap.parse_args(argv)
    root = c.repo_root()
    sb_path, out = Path(args.storyboard), Path(args.out)
    sb_bytes = (sb_path if sb_path.is_absolute() else root / sb_path).read_bytes()
    sb = json.loads(sb_bytes)
    problems = check_storyboard(sb, root)
    if problems:
        sys.exit("storyboard problems (nothing rendered):\n  " + "\n  ".join(problems))
    if not args.allow_dirty and code_dirty([sb_path]):
        sys.exit("the storyboard or make_video.py has uncommitted changes; commit first (or --allow-dirty for checks)")
    info = render(sb, out, root=root)
    size_mb = out.stat().st_size / 1e6
    if size_mb >= MAX_MB:
        sys.exit(f"{out} is {size_mb:.1f} MB (limit {MAX_MB}); raise CRF or shorten clips")
    still_dir = Path(args.stills) if args.stills else out.with_name(out.stem + "_stills")
    names = stills(out, sb, still_dir)
    c.write_run_meta(out.parent, video=out.name, storyboard=str(sb_path),
                     storyboard_sha256=hashlib.sha256(sb_bytes).hexdigest(), size_mb=round(size_mb, 2),
                     segments=[s.get("id") for s in sb["segments"]], stills=[str(still_dir / n) for n in names],
                     crf=CRF, fade=FADE, **info)
    print(f"{out}  {info['seconds']:.1f}s  {size_mb:.1f} MB  stills in {still_dir}")
    return {**info, "size_mb": size_mb, "stills": names}


if __name__ == "__main__":
    main()
