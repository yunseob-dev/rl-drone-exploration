"""gainpred.py (dev2, 02-contracts 12d): map patches and the fixed gain predictor moved from EXP-06."""
from __future__ import annotations

import csv

import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import frontier as f
from drone_rl import gainpred as g
from drone_rl.core import repo_root
from drone_rl.env import DroneExploreEnv

EXP06 = repo_root() / "outputs" / "exp" / "exp06_map-patch-gain-prediction"


def test_patch_pads_outside_and_missing_levels_with_blocked():
    known = np.full((3, 8, 8), c.K_FREE, dtype=np.uint8)
    known[1, 0, 0] = c.K_UNKNOWN
    p = g.patch_at(known, (2, 0, 0))
    assert p.shape == (c.HEIGHT_MAX, 13, 13) and p.dtype == np.uint8
    assert (p[:, :6, :] == c.K_BLOCKED).all() and (p[:, :, :6] == c.K_BLOCKED).all()  # outside the grid
    assert (p[3:] == c.K_BLOCKED).all()  # levels the building does not have
    assert p[1, 6, 6] == c.K_UNKNOWN and p[0, 6, 6] == c.K_FREE  # centre = the candidate column, every level
    assert (p[:3, 6:, 6:] != c.K_BLOCKED).all()
    with pytest.raises(ValueError):
        g.patch_at(np.zeros((c.HEIGHT_MAX + 1, 8, 8), np.uint8), (0, 0, 0))


def test_cand_patches_and_features():
    env = DroneExploreEnv()
    obs, _ = env.reset(options={"building": c.fixture_building(), "battery": 40})
    s = env.state()
    cand = f.candidates(s, k=c.SEL_K, shield=True)
    n = len(cand.cells)
    assert n >= 1
    cp = g.cand_patches(s, cand)
    assert cp.shape == (c.SEL_K, c.HEIGHT_MAX, 13, 13) and (cp[n:] == 0).all()
    for i in range(n):
        assert (cp[i] == g.patch_at(s.known, cand.cells[i])).all()
    x = g.cand_feats(cand, s, obs["vec"])
    assert x.shape == (n, 21) and x.dtype == np.float32
    assert (x[:, 13:] == np.asarray(obs["vec"], dtype=np.float32)).all()


def test_one_hot_channels():
    patch = np.array([[[[0, 1], [2, 1]]]], dtype=np.uint8)  # N=1, D=1, 2 x 2
    oh = g.one_hot(patch).numpy()
    assert oh.shape == (1, 3, 2, 2)
    assert oh[0, :, 0, 0].tolist() == [1, 0, 0] and oh[0, :, 1, 0].tolist() == [0, 0, 1]


@pytest.mark.skipif(not (EXP06 / "models" / "patch.pt").exists(), reason="EXP-06 outputs not in this checkout")
def test_loaded_predictor_reproduces_exp06_patch_metrics():
    data = dict(np.load(EXP06 / "data.npz"))
    model = g.load_predictor(EXP06 / "models" / "patch.pt")
    assert not any(prm.requires_grad for prm in model.parameters()) and not model.training
    val = g.val_buildings(data, 6)  # EXP-06's DATA_SEED
    got = g.evaluate_predictor(g.predict_batch(model, data["x"][val], data["patch"][val]), data, val)
    with (EXP06 / "predict.csv").open() as fh:
        want = next(r for r in csv.DictReader(fh) if r["predictor"] == "patch")
    assert got["mae"] == pytest.approx(float(want["mae"]), rel=1e-6)
    assert got["r2"] == pytest.approx(float(want["r2"]), rel=1e-6)
    assert got["hit_rate"] == pytest.approx(float(want["hit_rate"]))


@pytest.mark.skipif(not (EXP06 / "models" / "patch.pt").exists(), reason="EXP-06 outputs not in this checkout")
def test_predict_gain_per_candidate():
    model = g.load_predictor(EXP06 / "models" / "patch.pt")
    env = DroneExploreEnv()
    obs, _ = env.reset(options={"building": c.fixture_building(), "battery": 40})
    s = env.state()
    cand = f.candidates(s, k=c.SEL_K, shield=True)
    pg = g.predict_gain(model, cand, s, obs["vec"])
    assert pg.shape == (len(cand.cells),)
    one = g.predict_batch(model, g.cand_feats(cand, s, obs["vec"])[:1], g.cand_patches(s, cand)[:1])
    assert pg[0] == pytest.approx(one[0], rel=1e-5)
    empty = f.Candidates(*(np.zeros((0, 3), np.int64) if i == 0 else np.zeros(0, np.int64) for i in range(5)))
    assert g.predict_gain(model, empty, s, obs["vec"]).shape == (0,)


def test_train_predictor_is_seeded():
    rng = np.random.default_rng(0)
    n = 64
    data = {"x": rng.normal(size=(n, 21)).astype(np.float32),
            "patch": rng.integers(0, 3, size=(n, c.HEIGHT_MAX, 13, 13)).astype(np.uint8),
            "gain": rng.integers(0, 200, size=n).astype(np.int32), "p": np.ones(n, np.int32),
            "building": np.repeat(np.arange(8), 8).astype(np.int32), "decision": np.repeat(np.arange(16), 4)}
    a = g.train_predictor(data, seed=1, val_seed=1, epochs=1, threads=1)
    b = g.train_predictor(data, seed=1, val_seed=1, epochs=1, threads=1)
    cc = g.train_predictor(data, seed=2, val_seed=1, epochs=1, threads=1)
    wa, wb, wc = (next(m.parameters()).detach().numpy() for m in (a, b, cc))
    assert np.array_equal(wa, wb) and not np.array_equal(wa, wc)
    assert g.val_buildings(data, 1).sum() == round(0.2 * 8) * 8
