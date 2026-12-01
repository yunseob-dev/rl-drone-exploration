"""A local 3D viewer of one episode. Owned by drone-dev3.

Contract: docs/dev/02-contracts.md, section 13. build_payload(trace) is the JSON the page (viewer_page.html)
reads; page_html makes one self-contained HTML file (plotly.js inlined, so it works offline); serve opens it on
127.0.0.1 only. plotly is imported only in this module.

On the page: revealed blocked cells are opaque cubes, true blocked cells not yet revealed are faint grey and
translucent, free cells are not drawn. The drone, its path and the start are drawn. A step slider, a play
button, a level cut and rotation by mouse.
"""
from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import contract as c

PAGE = Path(__file__).with_name("viewer_page.html")
PLOTLY_ASSET = "plotly.min.js"
HOST = "127.0.0.1"  # the viewer never listens on other addresses


def build_payload(trace: c.EpisodeTrace, *, title: str | None = None, decisions=None) -> dict:
    """Everything the page draws, as JSON-ready Python values.

    Keys: title, size, height, start, grid (D x H x W of FREE/WALL), reveal_step (D x H x W, -1 = never
    revealed), cells (one [z, y, x] per step, steps + 1), battery, battery0, coverage, dist_home, steps,
    actions, success, fail_reason, n_reachable, and decisions when given.

    decisions (optional): one entry per step (steps + 1), None or {"goal": Cell3 | None (None = return),
    "cands": [Cell3, ...] (the candidates of the decision in effect, rank order), "rank": int | None (the goal's
    index in cands)}. The page then marks the goal, candidate 0 and the other candidates.
    """
    b = trace.building
    steps = len(trace.cells) - 1
    return {
        "title": title if title is not None else f"seed {b.seed}  {b.size}x{b.size}x{b.height}  B{trace.battery0}",
        "size": int(b.size),
        "height": int(b.height),
        "start": [int(v) for v in b.start],
        "grid": b.grid.astype(int).tolist(),
        "reveal_step": trace.reveal_step.astype(int).tolist(),
        "cells": [[int(v) for v in cell] for cell in trace.cells],
        "battery": [int(v) for v in trace.battery],
        "battery0": int(trace.battery0),
        "coverage": [float(v) for v in trace.coverage],
        "dist_home": [int(v) for v in trace.dist_home],
        "steps": steps,
        "actions": [int(a) for a in trace.actions],
        "success": bool(trace.success),
        "fail_reason": trace.fail_reason,
        "n_reachable": int(b.n_reachable),
        **({"decisions": _decisions_json(decisions, steps)} if decisions is not None else {}),
    }


def _decisions_json(decisions, steps: int) -> list:
    if len(decisions) != steps + 1:
        raise ValueError(f"decisions needs {steps + 1} entries (one per step), got {len(decisions)}")
    out = []
    for d in decisions:
        if d is None:
            out.append(None)
            continue
        goal = d.get("goal")
        out.append({"goal": None if goal is None else [int(v) for v in goal],
                    "cands": [[int(v) for v in cell] for cell in d.get("cands", [])],
                    "rank": None if d.get("rank") is None else int(d["rank"])})
    return out


def _plotly_js() -> str:
    from plotly.offline import get_plotlyjs  # plotly only here

    return get_plotlyjs()


def plotly_asset() -> Path:
    """outputs/scenes/assets/plotly.min.js, written once; scene and check pages load it by a relative path."""
    path = c.scene_dir("assets") / PLOTLY_ASSET
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_plotly_js(), encoding="utf-8")
    return path


def page_html(payload: dict, *, plotly_src: str | None = None) -> str:
    """The viewer page with the payload inlined.

    plotly_src None inlines plotly.js (one self-contained file); otherwise the page loads plotly.js from that
    (relative) URL. Either way the page opens without the internet.
    """
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    title = str(payload.get("title", "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = PAGE.read_text(encoding="utf-8")
    html = html.replace("__TITLE__", title).replace("__PAYLOAD__", data)
    if plotly_src is None:
        script = "<script>" + _plotly_js().replace("</script", "<\\/script") + "</script>"
    else:
        script = f'<script src="{plotly_src}"></script>'
    return html.replace("/*PLOTLY_SCRIPT*/", script)


def write_html(trace: c.EpisodeTrace, path, *, title: str | None = None, inline: bool = True,
               decisions=None) -> Path:
    """Write the viewer page of one episode.

    inline=True: plotly.js inside the file (for handing out one file). inline=False: the page reads
    outputs/scenes/assets/plotly.min.js by a relative path (scenes and check pictures, to keep them small).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    src = None if inline else Path(os.path.relpath(plotly_asset(), path.parent)).as_posix()
    path.write_text(page_html(build_payload(trace, title=title, decisions=decisions), plotly_src=src),
                    encoding="utf-8")
    return path


def make_server(html: str, port: int = 0) -> ThreadingHTTPServer:
    """An HTTP server on 127.0.0.1 that answers every GET with `html`. port 0 picks a free port."""
    body = html.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((HOST, port), Handler)


def serve(html: str, port: int = 0, *, block: bool = True) -> ThreadingHTTPServer:
    """Serve the page on http://127.0.0.1:<port>/. With block=False it runs in a daemon thread."""
    server = make_server(html, port)
    url = f"http://{HOST}:{server.server_address[1]}/"
    print(f"viewer: {url}  (Ctrl+C to stop)", flush=True)
    if block:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    else:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
