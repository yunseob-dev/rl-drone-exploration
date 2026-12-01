"""select.py and the selection parts of ppo.py (decision 25, docs/dev/02-contracts.md section 12c)."""
import json

import numpy as np
import pytest
import torch

from drone_rl import contract as c
from drone_rl import ppo
from drone_rl.building import stage_building
from drone_rl.env import DroneExploreEnv, StageSampler
from drone_rl.rollout import replay, run_episode
from drone_rl.select import SelectEnv, SelectPolicy, SelNet, sel_candidates, sel_mask

FIX = c.fixture_building()
ROOM = c.parse_building([["S..", "...", "..."]])


def _recording(env):
    log = []
    inner = env.base.step

    def step(a):
        log.append(int(a))
        return inner(a)

    env.base.step = step
    return log


def test_shared_scorer_is_permutation_equivariant():
    torch.manual_seed(0)
    net = SelNet()
    rng = np.random.default_rng(0)
    for n_valid in (1, 5, c.SEL_K):
        cand = np.zeros((c.SEL_K, c.SEL_FEATS), dtype=np.float32)
        cand[:n_valid] = rng.normal(size=(n_valid, c.SEL_FEATS))
        cand[:n_valid, 0] = 1.0
        vec = rng.normal(size=c.VEC_DIM).astype(np.float32)
        perm = np.concatenate([rng.permutation(n_valid), np.arange(n_valid, c.SEL_K)])
        x = torch.as_tensor(np.concatenate([cand.ravel(), vec])[None])
        xp = torch.as_tensor(np.concatenate([cand[perm].ravel(), vec])[None])
        with torch.no_grad():
            lo, vo = net(x)
            lp, vp = net(xp)
        assert torch.allclose(lp[0, :n_valid], lo[0, perm[:n_valid]], atol=1e-5)
        assert lo[0, c.SEL_A_RETURN] == 0 and lp[0, c.SEL_A_RETURN] == 0  # constant return logit
        assert torch.allclose(vo, vp, atol=1e-5)  # value does not depend on the order either


def test_mask_rules():
    env = SelectEnv()
    env.reset(options={"building": ROOM, "battery": 10})
    assert env.action_masks().tolist() == [False] * c.SEL_K + [True]  # no candidate: return only
    env.reset(options={"building": FIX, "battery": 30})
    m = env.action_masks()
    n = len(env.cand.cells)
    assert n >= 1 and m[:n].all() and not m[n:].any()  # candidates: return closed
    assert (env.cand.p + env.cand.h <= 30).all()
    with pytest.raises(ValueError):
        env.step(c.SEL_A_RETURN)


@pytest.mark.parametrize("redecide", ["A", "B"])
def test_return_rate_is_one_and_reward_equals_primitive(redecide):
    rng = np.random.default_rng(1)
    for k, seeds in ((1, range(100, 103)), (2, range(100, 108))):
        for s in seeds:
            b = stage_building(k, s)
            for level in (0.125, 0.375, 1.0):
                bat = c.battery_for(b, level)
                env = SelectEnv(redecide=redecide)
                log = _recording(env)
                env.reset(options={"building": b, "battery": bat})
                total = 0.0
                while True:
                    a = int(rng.choice(np.flatnonzero(env.action_masks())))  # any legal choice
                    _, r, term, _, info = env.step(a)
                    total += r
                    if term:
                        break
                assert info["success"]  # the return is ruled: always back
                assert total == pytest.approx(c.R_REVEAL * info["coverage"], abs=1e-9)
                tr = replay(DroneExploreEnv(), b, bat, log)
                assert tr.success and sum(tr.rewards) == pytest.approx(total, abs=1e-9)


def _model(redecide="A"):
    return ppo.make_sel_model(SelectEnv(StageSampler(2), redecide=redecide), seed=0)


@pytest.mark.parametrize("redecide", ["A", "B"])
def test_select_env_and_policy_same_episode(redecide):
    model = _model(redecide)
    pol = SelectPolicy(model, redecide=redecide)
    for s in range(100, 106):
        b = stage_building(2, s)
        bat = c.battery_for(b, 0.375)
        env = SelectEnv(redecide=redecide)
        log = _recording(env)
        obs, _ = env.reset(options={"building": b, "battery": bat})
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, term, _, info = env.step(int(a))
            if term:
                break
        tr = run_episode(DroneExploreEnv(), pol, b, bat)
        assert tr.actions == log and tr.success == info["success"] and tr.success
        assert tr.coverage[-1] == pytest.approx(info["coverage"])


def test_collect_first_and_imitation():
    data = ppo.collect_first(20, 2, stage_levels={2: (0.125, 0.75)}, seed=3)
    obs, masks, labels, rtg, ep_ret = data
    assert obs.shape[1] == c.SEL_OBS_DIM and len(obs) == len(masks) == len(labels) == len(rtg)
    assert ((labels == 0) == masks[:, 0]).all()  # hl_first: candidate 0 whenever there is one
    assert np.isclose(rtg[0], ep_ret[0])  # rewards-to-go of the first decision = episode return
    st = ppo.imitate(_model(), data, epochs=3, batch_size=64, learning_rate=1e-3, smoothing=0.1, value_coef=0.5)
    assert 0.0 <= st["accuracy_first"] <= 1.0 and st["decisions"] == len(obs)


def test_load_policy_three_kinds(tmp_path):
    from drone_rl.macro import HLPolicy

    model = _model("B")
    path = tmp_path / "ckpt_p000.zip"
    model.save(path)
    path.with_suffix(".json").write_text(json.dumps({"redecide": "B"}))
    pol = ppo.load_policy(path)
    assert isinstance(pol, SelectPolicy) and pol.redecide == "B"
    assert run_episode(DroneExploreEnv(), pol, FIX, 15).success
    for run, kind in (("hl_curr_16", HLPolicy), ("hl_tight_16", HLPolicy)):  # old checkpoints still load
        p = c.checkpoint_path(run, 100)
        if p.exists():
            assert isinstance(ppo.load_policy(p), kind)
    p = c.checkpoint_path("ppo_curr_16", 100)
    if p.exists():
        pol = ppo.load_policy(p)
        assert not isinstance(pol, (SelectPolicy, HLPolicy))


@pytest.mark.slow
def test_train_sel_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    ppo.train("sel_test_16", stages=(2,), total_steps=512, seed=0, n_envs=2, kind="sel", redecide="B",
              stage_levels={2: (0.125, 0.75)}, imitation=dict(episodes=20, epochs=3))
    meta = json.loads((c.train_log_path("sel_test_16").parent / "meta.json").read_text())
    assert meta["kind"] == "sel" and meta["redecide"] == "B" and meta["imitation"]["episodes"] == 20
    for pct in (0, 100):
        st = json.loads(c.checkpoint_path("sel_test_16", pct).with_suffix(".json").read_text())
        assert st["redecide"] == "B"
        pol = ppo.load_policy(c.checkpoint_path("sel_test_16", pct))
        assert isinstance(pol, SelectPolicy) and pol.redecide == "B"


def test_collect_first_parallel():
    one = ppo.collect_first_parallel(6, 2, seed=4, workers=1)
    ref = ppo.collect_first(6, 2, seed=4)
    assert all(np.array_equal(a, b) for a, b in zip(one[:4], ref[:4]))  # workers=1 is collect_first
    par = ppo.collect_first_parallel(6, 2, seed=4, workers=3)
    again = ppo.collect_first_parallel(6, 2, seed=4, workers=3)
    assert len(par[4]) == 6 and all(np.array_equal(a, b) for a, b in zip(par[:4], again[:4]))  # deterministic
    assert ((par[2] == 0) == par[1][:, 0]).all()


@pytest.mark.slow
def test_train_sel_resume_from_25(tmp_path, monkeypatch):
    """A sel run cut after its 25 % checkpoint resumes from there: no second imitation, steps and log continue."""
    import csv

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    kw = dict(stages=(2,), total_steps=2048, seed=0, n_envs=2, kind="sel", redecide="B",
              stage_levels={2: (0.125, 0.75)}, imitation=dict(episodes=10, epochs=2), n_steps=128, batch_size=64)

    class Stop(Exception):
        pass

    def stop_after_25(run, pct, path):
        if pct == 25:
            raise Stop

    with pytest.raises(Stop):
        ppo.train("sel_res_16", on_checkpoint=stop_after_25, **kw)
    meta_path = c.train_log_path("sel_res_16").parent / "meta.json"
    imit_before = json.loads(meta_path.read_text())["imitation"]
    st25 = json.loads(c.checkpoint_path("sel_res_16", 25).with_suffix(".json").read_text())
    assert st25["redecide"] == "B" and st25["num_timesteps"] >= 512
    import drone_rl.ppo as P

    called = []
    monkeypatch.setattr(P, "collect_first_parallel", lambda *a, **k: called.append(1))  # must not run again
    seen = []
    ppo.train("sel_res_16", resume=True, on_checkpoint=lambda r, p, _: seen.append(p), **kw)
    assert not called and seen == [50, 100]
    assert json.loads(meta_path.read_text())["imitation"] == imit_before
    st100 = json.loads(c.checkpoint_path("sel_res_16", 100).with_suffix(".json").read_text())
    assert st100["redecide"] == "B" and st100["num_timesteps"] >= 2048
    steps = [int(r["global_step"]) for r in csv.DictReader(open(c.train_log_path("sel_res_16")))]
    assert steps == sorted(steps) and len(set(steps)) == len(steps) and steps[0] <= st25["num_timesteps"]
    pol = ppo.load_policy(c.checkpoint_path("sel_res_16", 100))
    assert isinstance(pol, SelectPolicy) and pol.redecide == "B"
