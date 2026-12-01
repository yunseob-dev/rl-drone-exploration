"""viewer.py (dev3). docs/dev/04-test-plan.md, render/record/plots/viewer row 7."""
import json
import urllib.request

import pytest

from drone_rl import contract as c
from drone_rl import viewer
from drone_rl.fake_env import FakeEnv
from drone_rl.rollout import random_policy, run_episode


@pytest.fixture(scope="module")
def trace():
    return run_episode(FakeEnv(), random_policy(1), c.fixture_building(), 40)


def test_payload_is_json_and_matches_trace(trace):
    p = json.loads(json.dumps(viewer.build_payload(trace)))
    assert p["steps"] == len(trace.cells) - 1
    assert len(p["cells"]) == len(trace.cells) == p["steps"] + 1
    assert [tuple(x) for x in p["cells"]] == [tuple(int(v) for v in x) for x in trace.cells]
    assert len(p["battery"]) == len(p["coverage"]) == len(p["dist_home"]) == len(trace.cells)
    b = trace.building
    assert (p["height"], p["size"]) == (b.height, b.size)
    assert len(p["grid"]) == b.height and len(p["grid"][0]) == b.size and len(p["grid"][0][0]) == b.size
    assert p["reveal_step"] == trace.reveal_step.tolist()
    assert p["success"] == trace.success and p["fail_reason"] == trace.fail_reason


def test_page_html_inlines_everything(trace):
    html = viewer.page_html(viewer.build_payload(trace, title="t </script> & <b>"))
    for placeholder in ("__PAYLOAD__", "__TITLE__", "/*PLOTLY_SCRIPT*/"):
        assert placeholder not in html
    assert "Plotly" in html and '"steps":' in html
    assert "t </script>" not in html  # cannot close the script tag early


def test_write_html(trace, tmp_path):
    path = viewer.write_html(trace, tmp_path / "v" / "viewer.html")
    assert path.exists() and path.stat().st_size > 100_000  # plotly.js is inlined


def test_server_listens_on_localhost_only():
    server = viewer.serve("<p>hi</p>", 0, block=False)
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1"
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy
        with opener.open(f"http://127.0.0.1:{port}/", timeout=10) as r:
            assert r.read() == b"<p>hi</p>"
    finally:
        server.shutdown()
        server.server_close()


def test_viewer_script_writes_html(tmp_path):
    import runpy
    import sys

    out = tmp_path / "v.html"
    argv = sys.argv
    sys.argv = ["viewer.py", "--policy", "nearest", "--building", "fixture", "--battery", "L1.0", "--out", str(out)]
    try:
        runpy.run_path(str(c.repo_root() / "scripts" / "viewer.py"), run_name="__main__")
    finally:
        sys.argv = argv
    assert out.exists() and '"steps":' in out.read_text(encoding="utf-8")


def test_write_html_external_plotly(trace, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    page = viewer.write_html(trace, c.scene_dir("scene_x") / "viewer.html", inline=False)
    text = page.read_text(encoding="utf-8")
    assert '<script src="../assets/plotly.min.js"></script>' in text
    assert page.stat().st_size < 100_000
    assert (c.scene_dir("assets") / "plotly.min.js").stat().st_size > 100_000
    deeper = viewer.write_html(trace, c.scene_dir("dev3_check") / "scene_x" / "viewer.html", inline=False)
    assert '<script src="../../assets/plotly.min.js"></script>' in deeper.read_text(encoding="utf-8")


def test_path_cut_hides_cells_above_the_cut():
    page = viewer.PAGE.read_text(encoding="utf-8")
    assert "c[0] <= zcut ? c[k] + 0.5 : null" in page and "connectgaps: false" in page


def test_payload_decisions(trace):
    n = len(trace.cells)
    dec = [None] + [{"goal": (0, 1, 1), "cands": [(0, 2, 2), (0, 1, 1)], "rank": 1}] * (n - 2) + [
        {"goal": None, "cands": [], "rank": None}]
    p = json.loads(json.dumps(viewer.build_payload(trace, decisions=dec)))
    assert len(p["decisions"]) == n and p["decisions"][0] is None
    assert p["decisions"][1] == {"goal": [0, 1, 1], "cands": [[0, 2, 2], [0, 1, 1]], "rank": 1}
    assert p["decisions"][-1]["goal"] is None
    assert "decisions" not in viewer.build_payload(trace)
    with pytest.raises(ValueError):
        viewer.build_payload(trace, decisions=dec[:-1])
    page = viewer.PAGE.read_text(encoding="utf-8")
    assert "function decisionTraces" in page and "candidate 0" in page
