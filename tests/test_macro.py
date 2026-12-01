"""macro.py and the high-level parts of ppo.py (decision 24, docs/dev/02-contracts.md section 12b)."""
import numpy as np
import pytest

from drone_rl import contract as c
from drone_rl import ppo
from drone_rl.env import DroneExploreEnv, StageSampler
from drone_rl.macro import HighLevelEnv, HLPolicy, MacroController, candidates, hl_mask
from drone_rl.rollout import replay, run_episode

FIX = c.fixture_building()
ROOM = c.parse_building([["S..", "...", "..."]])  # seen whole from the start: no frontier at all


class _Fix:
    def __init__(self, battery=40):
        self.battery = battery

    def __call__(self, rng):
        return FIX, self.battery, 1


def _recording(env):
    """Record the primitive actions HighLevelEnv sends to its DroneExploreEnv."""
    log = []
    inner = env.base.step

    def step(a):
        log.append(int(a))
        return inner(a)

    env.base.step = step
    return log


def _roll_hl(env, rng, *, options=None, seed=None):
    obs, info = env.reset(seed=seed, options=options)
    total, infos = 0.0, []
    while True:
        m = env.action_masks()
        assert m[c.A_RETURN] and m.dtype == bool and m.shape == (c.HL_N_ACTIONS,)
        assert env.observation_space.contains(obs)
        legal = np.flatnonzero(m)
        a = int(rng.choice(legal)) if rng.random() < 0.85 else c.A_RETURN
        obs, r, term, trunc, info = env.step(a)
        total += r
        infos.append(info)
        assert not trunc and info["macro_len"] >= 1
        if term:
            return total, info, infos


@pytest.mark.parametrize("battery", [8, 25, 60])
def test_hl_episode_reward_equals_primitive(battery):
    rng = np.random.default_rng(battery)
    for ep in range(8):
        env = HighLevelEnv(_Fix(battery))
        log = _recording(env)
        total, info, infos = _roll_hl(env, rng, seed=ep)
        assert sum(i["macro_len"] for i in infos) == len(log)
        eff = info["coverage"] if info["success"] else 0.0
        assert total == pytest.approx(c.R_REVEAL * eff, abs=1e-9)
        tr = replay(DroneExploreEnv(), FIX, battery, log)  # the same primitive episode on the plain env
        assert sum(tr.rewards) == pytest.approx(total, abs=1e-9)
        assert tr.success == info["success"] and tr.coverage[-1] == pytest.approx(info["coverage"])
        assert set(info) >= {"success", "fail_reason", "coverage", "battery", "dist_home", "new_free", "steps",
                             "stage", "macro_len"}


def test_masked_and_no_candidate():
    env = HighLevelEnv()
    env.reset(options={"building": ROOM, "battery": 10})
    assert len(env.cand.cells) == 0
    assert env.action_masks().tolist() == [False] * c.CAND_K + [True]
    with pytest.raises(ValueError):
        env.step(0)
    _, r, term, _, info = env.step(c.A_RETURN)  # on the start cell: lands at once
    assert term and info["success"] and info["macro_len"] == 1
    env = HighLevelEnv()
    env.reset(options={"building": FIX, "battery": 30})
    m = env.action_masks()
    n = len(env.cand.cells)
    assert 1 <= n <= c.CAND_K and m[:n].all() and not m[n:c.CAND_K].any()
    assert (hl_mask(env.cand) == m).all()


def test_candidates_rules():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 6})
    st = env.state()
    cand = candidates(st)
    assert (cand.p >= 1).all() and (cand.h >= 0).all() and (cand.p <= st.battery).all()
    sh = candidates(st, shield=True)
    assert (sh.p + sh.h <= st.battery).all() and len(sh.cells) <= len(cand.cells)
    r = [cand.los_gain[i] * cand.p[i + 1] - cand.los_gain[i + 1] * cand.p[i] for i in range(len(cand.cells) - 1)]
    assert all(v >= 0 for v in r)  # ranked by los_gain / P, best first


def test_macro_controller_return_is_final():
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 30})
    mc = MacroController()
    assert mc.needs_decision(env.state())
    cand = candidates(env.state())
    mc.start(0, cand)
    assert not mc.needs_decision(env.state())
    mc.start(c.A_RETURN, cand)
    assert mc.next_action(env.state()) == c.A_LAND and not mc.needs_decision(env.state())
    with pytest.raises(ValueError):
        mc.start(c.CAND_K - 1 if len(cand.cells) < c.CAND_K else -1, cand)


def _hl_model(tmp_path):
    env = HighLevelEnv(_Fix())
    model = ppo.make_hl_model(env, seed=0, n_steps=64, batch_size=32)
    path = tmp_path / "hl.zip"
    model.save(path)
    return model, path


def test_hl_env_and_policy_same_episode(tmp_path):
    model, _ = _hl_model(tmp_path)
    pol = HLPolicy(model)
    for k, seed in [(2, s) for s in range(100, 105)] + [(1, 7)]:
        from drone_rl.building import stage_building

        b = stage_building(k, seed)
        bat = c.battery_for(b, 1.0)
        env = HighLevelEnv()
        log = _recording(env)
        obs, _ = env.reset(options={"building": b, "battery": bat})
        while True:
            a, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
            obs, _, term, _, info = env.step(int(a))
            if term:
                break
        tr = run_episode(DroneExploreEnv(), pol, b, bat)
        assert tr.actions == log and tr.success == info["success"]
        assert tr.coverage[-1] == pytest.approx(info["coverage"])


def test_load_policy_reads_both_kinds(tmp_path):
    _, hl_path = _hl_model(tmp_path)
    cnn = ppo.make_model(DroneExploreEnv(_Fix()), seed=0, n_steps=64, batch_size=32)
    cnn.save(tmp_path / "cnn.zip")
    hl = ppo.load_policy(hl_path)
    assert isinstance(hl, HLPolicy)
    assert not isinstance(ppo.load_policy(tmp_path / "cnn.zip"), HLPolicy)
    for shield in (False, True):
        pol = ppo.load_policy(hl_path, shield=shield)
        tr = run_episode(DroneExploreEnv(shield=shield), pol, FIX, 20)
        assert len(tr.actions) >= 1
        if shield:
            assert tr.success
        tr2 = run_episode(DroneExploreEnv(shield=shield), pol, FIX, 20)  # no state carried between episodes
        assert tr2.actions == tr.actions


@pytest.mark.slow
def test_train_hl_smoke(tmp_path, monkeypatch):
    import csv
    import json

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    ppo.train("hl_test_16", stages=(1, 2), total_steps=600, seed=0, n_envs=2, kind="hl", n_steps=128,
              batch_size=64)
    assert c.checkpoint_path("hl_test_16", 100).exists()
    assert isinstance(ppo.load_policy(c.checkpoint_path("hl_test_16", 100)), HLPolicy)
    meta = json.loads((c.train_log_path("hl_test_16").parent / "meta.json").read_text())
    assert meta["kind"] == "hl" and meta["settings"]["n_steps"] == 128
    assert list(csv.DictReader(open(c.train_log_path("hl_test_16"))))


def test_macro_controller_12c_arguments():
    mc = MacroController()
    assert mc.n_cand == c.CAND_K and mc.redecide == "A"  # defaults: 12b
    with pytest.raises(ValueError):
        MacroController(redecide="C")
    env = DroneExploreEnv()
    env.reset(options={"building": FIX, "battery": 30})
    cand = candidates(env.state(), k=c.SEL_K)
    sel = MacroController(n_cand=c.SEL_K, redecide="A")
    sel.start(c.SEL_K, cand)  # return number is n_cand
    assert sel.mode == "return"
    if len(cand.cells) > c.CAND_K:
        sel.start(c.CAND_K, cand)  # with n_cand = SEL_K, CAND_K is an ordinary candidate
        assert sel.mode == "cand"


def test_redecide_b_on_reveal():
    """Mid-macro, right after a move that revealed cells: A keeps going, B asks for a new decision."""
    checked = 0
    for battery in (20, 40):
        env = DroneExploreEnv()
        env.reset(options={"building": FIX, "battery": battery})
        a_mc, b_mc = MacroController(redecide="A"), MacroController(redecide="B")
        while True:
            st = env.state()
            if a_mc.needs_decision(st):
                cand = candidates(st)
                act = 0 if len(cand.cells) else c.A_RETURN
                a_mc.start(act, cand)
                b_mc.start(act, cand)
            _, _, term, _, _ = env.step(a_mc.next_action(st))
            if term:
                break
            st = env.state()
            revealed = bool((st.reveal_step == st.steps).any())
            if a_mc.mode == "cand" and not a_mc.needs_decision(st):
                assert b_mc.needs_decision(st) == revealed
                checked += revealed
    assert checked > 0
