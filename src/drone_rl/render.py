"""One moment of an episode as a picture: top view, per-level view, battery bar, caption text. Owned by drone-dev3.

Contract: docs/dev/02-contracts.md, section 13. Everything is drawn off-screen (no window), so it works headless.
pygame is imported only in this module.
"""
from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

from . import contract as c  # noqa: E402

# Grey levels of the top view (contract section 13): unknown, all-blocked base, all-free base.
GREY_UNKNOWN = 128
GREY_BLOCKED = 64
GREY_FREE = GREY_BLOCKED + 191

PATH_RGB = (230, 140, 30)
DRONE_RGB = (220, 30, 30)
START_RGB = (40, 170, 60)
BAR_BG_RGB = (40, 40, 40)
BAR_OK_RGB = (60, 180, 75)
BAR_LOW_RGB = (230, 60, 50)
TEXT_RGB = (240, 240, 240)
CAPTION_BG_RGB = (0, 0, 0)
MIN_FONT_PX = 10
LOW_BATTERY_SHARE = 0.25  # the bar turns red below this share of battery0 (display only)


def _ensure_font_module() -> None:
    if not pygame.font.get_init():
        pygame.font.init()


_FONTS: dict[int, pygame.font.Font] = {}


def _font(px: int) -> pygame.font.Font:
    _ensure_font_module()
    if px not in _FONTS:
        _FONTS[px] = pygame.font.Font(None, px)
    return _FONTS[px]


def _to_array(surf: pygame.Surface) -> np.ndarray:
    return np.ascontiguousarray(pygame.surfarray.array3d(surf).transpose(1, 0, 2)).astype(np.uint8)


def _to_surface(img: np.ndarray) -> pygame.Surface:
    return pygame.surfarray.make_surface(np.ascontiguousarray(img.transpose(1, 0, 2)))


def column_grey(building: c.Building, known: np.ndarray) -> np.ndarray:
    """(H, W) uint8 grey of each column seen from above (contract section 13).

    r = revealed levels, f = free among them, h = building.height. r = 0 gives grey 128; otherwise
    base = 64 + 191 f / r is moved from grey by the revealed share: v = 128 + (base - 128) r / h.
    """
    r = (known != c.K_UNKNOWN).sum(axis=0).astype(np.float64)
    f = (known == c.K_FREE).sum(axis=0).astype(np.float64)
    h = float(building.height)
    base = np.where(r > 0, GREY_BLOCKED + (GREY_FREE - GREY_BLOCKED) * f / np.maximum(r, 1.0), GREY_UNKNOWN)
    v = GREY_UNKNOWN + (base - GREY_UNKNOWN) * r / h
    return np.clip(np.rint(v), 0, 255).astype(np.uint8)


def _centre(y: int, x: int, cell_px: int, ox: int = 0, oy: int = 0) -> tuple[int, int]:
    return ox + x * cell_px + cell_px // 2, oy + y * cell_px + cell_px // 2


def _draw_path(surf, pts, cell_px, ox=0, oy=0) -> None:
    width = max(1, cell_px // 5)
    if len(pts) >= 2:
        pygame.draw.lines(surf, PATH_RGB, False, [_centre(y, x, cell_px, ox, oy) for y, x in pts], width)


def _draw_start(surf, y, x, cell_px, ox=0, oy=0) -> None:
    pad = max(1, cell_px // 8)
    rect = pygame.Rect(ox + x * cell_px + pad, oy + y * cell_px + pad, cell_px - 2 * pad, cell_px - 2 * pad)
    pygame.draw.rect(surf, START_RGB, rect, max(1, cell_px // 6))


def _draw_drone(surf, y, x, cell_px, ox=0, oy=0) -> None:
    pygame.draw.circle(surf, DRONE_RGB, _centre(y, x, cell_px, ox, oy), max(2, cell_px * 3 // 8))


def top_size(size: int, cell_px: int) -> tuple[int, int]:
    """(h, w) of draw_top's output: the map plus a gap and a battery bar to its right."""
    return size * cell_px, size * cell_px + 2 * cell_px


def draw_top(building: c.Building, known: np.ndarray, cells, *, battery: int, battery0: int,
             cell_px: int = 16, marks=None) -> np.ndarray:
    """Top view of the drone's map with its path, the drone (cells[-1]), the start marker and a battery bar.

    marks (optional): [(cell (z, y, x), rgb), ...] drawn as square outlines on their column, before the path.
    The output shape depends only on building.size and cell_px (see top_size).
    """
    size = building.size
    h, w = top_size(size, cell_px)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    grey = np.repeat(np.repeat(column_grey(building, known), cell_px, axis=0), cell_px, axis=1)
    img[:, : size * cell_px, :] = grey[:, :, None]
    surf = _to_surface(img)

    sz, sy, sx = building.start
    _draw_start(surf, sy, sx, cell_px)
    for (_, my, mx), rgb in marks or ():
        pygame.draw.rect(surf, rgb, pygame.Rect(int(mx) * cell_px, int(my) * cell_px, cell_px, cell_px),
                         max(2, cell_px // 5))
    pts = [(int(cy), int(cx)) for _, cy, cx in cells]
    _draw_path(surf, pts, cell_px)
    if pts:
        _draw_drone(surf, *pts[-1], cell_px)

    # Battery bar: a vertical bar filled from the bottom by battery / battery0.
    bar = pygame.Rect(size * cell_px + cell_px // 2, 0, cell_px, h)
    pygame.draw.rect(surf, BAR_BG_RGB, bar)
    share = 0.0 if battery0 <= 0 else min(1.0, max(0.0, battery / battery0))
    fill_h = int(round(share * h))
    if fill_h > 0:
        colour = BAR_OK_RGB if share >= LOW_BATTERY_SHARE else BAR_LOW_RGB
        pygame.draw.rect(surf, colour, pygame.Rect(bar.x, h - fill_h, bar.w, fill_h))
    return _to_array(surf)


def draw_layers(building: c.Building, known: np.ndarray, cells, *, cell_px: int = 8) -> np.ndarray:
    """One picture per level, bottom level (z = 0) on the left. Unknown grey, free bright, blocked dark.

    Each step of the path is drawn on the level the drone was on; the drone dot on its current level.
    """
    d, size = building.height, building.size
    gap = cell_px
    label_h = max(12, 2 * cell_px)
    panel = size * cell_px
    w = d * panel + (d - 1) * gap
    img = np.zeros((label_h + panel, w, 3), dtype=np.uint8)
    lut = np.zeros(256, dtype=np.uint8)
    lut[c.K_UNKNOWN], lut[c.K_FREE], lut[c.K_BLOCKED] = GREY_UNKNOWN, GREY_FREE, GREY_BLOCKED
    for z in range(d):
        ox = z * (panel + gap)
        layer = np.repeat(np.repeat(lut[known[z]], cell_px, axis=0), cell_px, axis=1)
        img[label_h:, ox: ox + panel, :] = layer[:, :, None]
    surf = _to_surface(img)
    font = _font(label_h)
    for z in range(d):
        ox = z * (panel + gap)
        surf.blit(font.render(f"z={z}", True, TEXT_RGB), (ox + 2, 0))
    sz, sy, sx = building.start
    _draw_start(surf, sy, sx, cell_px, sz * (panel + gap), label_h)
    cells = [(int(a), int(b), int(e)) for a, b, e in cells]
    for (z0, y0, x0), (z1, y1, x1) in zip(cells, cells[1:]):
        if z0 == z1:
            ox = z0 * (panel + gap)
            _draw_path(surf, [(y0, x0), (y1, x1)], cell_px, ox, label_h)
    if cells:
        z, y, x = cells[-1]
        _draw_drone(surf, y, x, cell_px, z * (panel + gap), label_h)
    return _to_array(surf)


def caption_height(n_lines: int, font_px: int = 18) -> int:
    return n_lines * font_px + 6 if n_lines else 0


def caption(frame: np.ndarray, lines, *, font_px: int = 18) -> np.ndarray:
    """Append text lines under the frame (numbers and short English abbreviations only).

    The added height depends only on the number of lines; a line wider than the frame is drawn smaller.
    """
    lines = list(lines)
    if not lines:
        return frame.copy()
    h, w = frame.shape[:2]
    out = np.zeros((h + caption_height(len(lines), font_px), w, 3), dtype=np.uint8)
    out[:h] = frame
    out[h:] = CAPTION_BG_RGB
    surf = _to_surface(out)
    font = _font(font_px)
    for i, line in enumerate(lines):
        if line:
            text = font.render(str(line), True, TEXT_RGB)
            px = font_px
            while text.get_width() > w - 8 and px > MIN_FONT_PX:  # a line too wide for the frame gets smaller
                px -= 1
                text = _font(px).render(str(line), True, TEXT_RGB)
            surf.blit(text, (4, h + 3 + i * font_px + (font_px - px) // 2))
    return _to_array(surf)
