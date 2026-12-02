"""mapsel.py and the map parts of ppo.py (decision 26, docs/dev/02-contracts.md section 12d)."""
import json

import numpy as np
import pytest
import torch

from drone_rl import contract as c
from drone_rl import ppo
from drone_rl.building import stage_building
from drone_rl.env import DroneExploreEnv, StageSampler
from drone_rl.mapsel import MapNet, MapSelectEnv, MapSelectPolicy, load_predictor, pred_choice
from drone_rl.rollout import replay, run_episode

PRED = "outputs/exp/exp06_map-patch-gain-prediction/models/patch.pt"
pytestmark = pytest.mark.skipif(not (c.repo_root() / PRED).exists(), reason="EXP-06 predictor not in this checkout")


def _recording(env):
    log = []
    inner = env.base.step

    def step(a):
        log.append(int(a))
        return inner(a)

    env.base.step = step
    return log


def _model(k=5.0, env=None):
    env = env or MapSelectEnv(StageSampler(4), redecide="B")
    return ppo.make_map_model(env, seed=0, predictor=PRED, k=k, n_steps=64, batch_size=32)


def test_observation_and_mask():
    env = MapSelectEnv(redecide="B")
    b = stage_building(4, 100)
    obs, _ = env.reset(options={"building": b, "battery": c.battery_for(b, 0.25)})
    assert env.observation_space.contains(obs)
    n = len(env.cand.cells)
    assert n >= 1 and obs["patch"][n:].sum() == 0 and env.action_masks()[:n].all()


def test_permutation_equivariant_and_zero_residual():
    torch.manual_seed(0)
    net = MapNet(PRED, k=4.0)
    nn_last = net.residual[-1]
    assert float(nn_last.weight.abs().sum()) == 0 and float(nn_last.bias.abs().sum()) == 0
    torch.nn.init.normal_(nn_last.weight)  # a non-trivial residual for the permutation check
    env = MapSelectEnv(redecide="B")
    b = stage_building(4, 101)
    obs, _ = env.reset(options={"building": b, "battery": c.battery_for(b, 0.375)})
    n = len(env.cand.cells)
    cand = obs["feat"][: c.SEL_K * c.SEL_FEATS].reshape(c.SEL_K, c.SEL_FEATS)
    perm = np.concatenate([np.random.default_rng(0).permutation(n), np.arange(n, c.SEL_K)])
    feat_p = np.concatenate([cand[perm].ravel(), obs["feat"][c.SEL_K * c.SEL_FEATS:]])

    def feats(f, p):
        return torch.cat([torch.as_tensor(f)[None], torch.as_tensor(p)[None].float().flatten(1)], dim=1)

    with torch.no_grad():
        lo, vo = net(feats(obs["feat"], obs["patch"]))
        lp, vp = net(feats(feat_p, obs["patch"][perm]))
    assert torch.allclose(lp[0, :n], lo[0, perm[:n]], atol=1e-4)
    assert lo[0, c.SEL_A_RETURN] == 0 and torch.allclose(vo, vp, atol=1e-4)


def test_return_one_and_reward_equals_primitive():
    rng = np.random.default_rng(0)
    for s in range(100, 103):
        b = stage_building(4, s)
        bat = c.battery_for(b, 0.125)
        env = MapSelectEnv(redecide="B")
        log = _recording(env)
        env.reset(options={"building": b, "battery": bat})
        total = 0.0
        while True:
            _, r, term, _, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            total += r
            if term:
                break
        assert info["success"]
        tr = replay(DroneExploreEnv(), b, bat, log)
        assert sum(tr.rewards) == pytest.approx(total, abs=1e-9)


def test_zero_checkpoint_choice_is_pred_patch_and_env_equals_policy():
    model = _model()
    pred = load_predictor(c.repo_root() / PRED)
    pol = MapSelectPolicy(model, redecide="B")
    same = total = 0
    for s in (100, 102):
        b = stage_building(4, s)
        bat = c.battery_for(b, 0.25)
        env = MapSelectEnv(redecide="B")
        log = _recording(env)
        obs, _ = env.reset(options={"building": b, "battery": bat})
        while True:
            m = env.action_masks()
            a, _ = model.predict(obs, action_masks=m, deterministic=True)
            pc, tied = pred_choice(pred, obs)
            if m[0] and not tied:
                total += 1
                same += int(a) == pc
            obs, _, term, _, info = env.step(int(a))
            if term:
                break
        tr = run_episode(DroneExploreEnv(), pol, b, bat)
        assert tr.actions == log and tr.success and tr.coverage[-1] == pytest.approx(info["coverage"])
    assert total > 0 and same / total >= 0.95


def test_choose_k():
    rng = np.random.default_rng(0)
    scores = rng.random((200, c.SEL_K)).astype(np.float32)
    scores /= scores.max(axis=1, keepdims=True)
    valid = np.ones_like(scores, dtype=bool)
    k, top = ppo.choose_k(scores, valid, 0.9)
    assert k > 0 and abs(top - 0.9) < 1e-3


def test_load_policy_map_and_old_kinds(tmp_path):
    from drone_rl.macro import HLPolicy
    from drone_rl.select import SelectPolicy

    path = tmp_path / "ckpt_p000.zip"
    _model().save(path)
    path.with_suffix(".json").write_text(json.dumps({"redecide": "B", "kind": "map"}))
    pol = ppo.load_policy(path)
    assert isinstance(pol, MapSelectPolicy) and pol.redecide == "B"
    for run, cls in (("sel_32", SelectPolicy), ("sel_16", SelectPolicy), ("hl_curr_16", HLPolicy)):
        p = c.checkpoint_path(run, 100)
        if p.exists():
            assert isinstance(ppo.load_policy(p), cls)


@pytest.mark.slow
def test_train_map_zero_only_then_resume_from_25(tmp_path, monkeypatch):
    import csv

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    kw = dict(stages=(2,), total_steps=1024, seed=0, n_envs=2, kind="map", redecide="B", predictor=PRED,
              stage_levels={2: (0.125, 0.75)}, map_pretrain=dict(episodes=6, epochs=2), n_steps=128, batch_size=64)
    ppo.train("map_t_16", zero_only=True, **kw)
    assert c.checkpoint_path("map_t_16", 0).exists() and not c.checkpoint_path("map_t_16", 25).exists()
    meta = json.loads((c.train_log_path("map_t_16").parent / "meta.json").read_text())
    assert meta["kind"] == "map" and meta["map_pretrain"]["k"] > 0
    st0 = json.loads(c.checkpoint_path("map_t_16", 0).with_suffix(".json").read_text())
    assert st0["redecide"] == "B" and st0["predictor"] == PRED

    class Stop(Exception):
        pass

    def stop_after_25(run, pct, path):
        if pct == 25:
            raise Stop

    with pytest.raises(Stop):
        ppo.train("map_t_16", resume=True, on_checkpoint=stop_after_25, **kw)
    seen = []
    ppo.train("map_t_16", resume=True, on_checkpoint=lambda r, p, _: seen.append(p), **kw)
    assert seen == [50, 100]
    steps = [int(r["global_step"]) for r in csv.DictReader(open(c.train_log_path("map_t_16")))]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert isinstance(ppo.load_policy(c.checkpoint_path("map_t_16", 100)), MapSelectPolicy)


# --- EXP-08: k replaced / predictor unfrozen when starting from a map checkpoint.

def _opt_ids(model):
    return {id(p) for g in model.policy.optimizer.param_groups for p in g["params"]}


def test_default_predictor_frozen_and_not_optimised():
    m = _model()
    net = m.policy.mlp_extractor
    assert net.unfreeze is False and net.k == 5.0
    assert not any(p.requires_grad for p in net.predictor.parameters())
    assert not ({id(p) for p in net.predictor.parameters()} & _opt_ids(m))
    assert m.policy._get_constructor_parameters()["unfreeze_predictor"] is False


def test_set_map_k_keeps_choice_and_unfreeze_trains_predictor(tmp_path):
    from sb3_contrib import MaskablePPO

    m = _model(k=41.6)
    env = MapSelectEnv(redecide="B")
    obs_list = []
    for seed, lvl in ((100, 0.25), (101, 0.375), (102, 0.125)):
        b = stage_building(4, seed)
        obs, _ = env.reset(options={"building": b, "battery": c.battery_for(b, lvl)})
        obs_list.append((obs, env.action_masks()))
    before = [int(m.predict(o, action_masks=mk, deterministic=True)[0]) for o, mk in obs_list]
    m.policy.set_map(k=10.0, unfreeze_predictor=True, lr=1e-4)
    m.policy_kwargs = {**m.policy_kwargs, "k": 10.0, "unfreeze_predictor": True}
    net = m.policy.mlp_extractor
    assert net.k == 10.0 and all(p.requires_grad for p in net.predictor.parameters())
    assert {id(p) for p in net.predictor.parameters()} <= _opt_ids(m)
    after = [int(m.predict(o, action_masks=mk, deterministic=True)[0]) for o, mk in obs_list]
    assert before == after
    # gradients reach the predictor through the actor
    o, _ = obs_list[0]
    feats = m.policy.extract_features(m.policy.obs_to_tensor(o)[0], m.policy.pi_features_extractor)
    net.forward_actor(feats)[0, 0].backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in net.predictor.parameters())
    # the saved model keeps k and the unfrozen predictor
    path = tmp_path / "m.zip"
    m.save(path)
    m2 = MaskablePPO.load(path, device="cpu")
    assert m2.policy.mlp_extractor.k == 10.0 and m2.policy.mlp_extractor.unfreeze is True
    assert {id(p) for p in m2.policy.mlp_extractor.predictor.parameters()} <= _opt_ids(m2)


def test_map_k_needs_init_from(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    with pytest.raises(ValueError):
        ppo.train("map_bad", stages=(4,), total_steps=10, kind="map", redecide="B", predictor=PRED, map_k=10.0)


@pytest.mark.slow
def test_init_from_map_with_new_k_and_unfrozen_predictor(tmp_path, monkeypatch):
    import shutil

    src = c.checkpoint_path("map_32", 0)
    if not src.exists():
        pytest.skip("map_32 0 % checkpoint not in this checkout")
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    dst = c.checkpoint_path("map_32", 0)
    dst.parent.mkdir(parents=True)
    shutil.copy(src, dst)
    shutil.copy(src.with_suffix(".json"), dst.with_suffix(".json"))
    kw = dict(stages=(4,), seed=0, n_envs=2, kind="map", redecide="B", predictor=PRED,
              stage_levels={4: (0.125, 0.75)}, init_from="map_32:0", map_k=10.0, n_steps=64, batch_size=64)
    ppo.train("map_k_t", total_steps=128, zero_only=True, **kw)
    st = json.loads(c.checkpoint_path("map_k_t", 0).with_suffix(".json").read_text())
    assert st["k"] == 10.0 and st["unfreeze_predictor"] is False and st["num_timesteps"] == 0
    meta = json.loads((c.train_log_path("map_k_t").parent / "meta.json").read_text())
    assert meta["map_k"] == 10.0 and meta["map_policy"]["k"] == 10.0 and not meta["map_policy"]["unfreeze_predictor"]
    a, b = ppo.load_policy(c.checkpoint_path("map_32", 0)), ppo.load_policy(c.checkpoint_path("map_k_t", 0))
    assert b.model.policy.mlp_extractor.k == 10.0
    env = MapSelectEnv(redecide="B")
    for seed in (2000000, 2000001, 2000002):  # val seeds only
        bld = stage_building(4, seed)
        for lvl in (0.125, 0.375):
            obs, _ = env.reset(options={"building": bld, "battery": c.battery_for(bld, lvl)})
            mk = env.action_masks()
            assert a.model.predict(obs, action_masks=mk, deterministic=True)[0] == \
                b.model.predict(obs, action_masks=mk, deterministic=True)[0]
    # unfrozen predictor, faster settings: a short run changes the predictor's weights
    ppo.train("map_open_t", total_steps=128, unfreeze_predictor=True, learning_rate=1e-3, target_kl=None,
              **{**kw, "map_k": 10.0})
    w0 = [p.detach().clone() for p in a.model.policy.mlp_extractor.predictor.parameters()]
    m = ppo.load_policy(c.checkpoint_path("map_open_t", 100)).model
    assert m.policy.mlp_extractor.unfreeze is True and m.learning_rate == 1e-3
    assert any(not torch.equal(p, q) for p, q in zip(m.policy.mlp_extractor.predictor.parameters(), w0))
    st = json.loads(c.checkpoint_path("map_open_t", 100).with_suffix(".json").read_text())
    assert st["unfreeze_predictor"] is True and st["k"] == 10.0
    # resume (map_k_t has only its 0 % checkpoint) refuses a k that differs from the checkpoint's ...
    with pytest.raises(ValueError):
        ppo.train("map_k_t", total_steps=128, resume=True, **{**kw, "map_k": 5.0})
    # ... and the same command with resume continues from the run's own checkpoints
    ppo.train("map_k_t", total_steps=128, resume=True, **kw)
    assert c.checkpoint_path("map_k_t", 100).exists()
    assert json.loads(c.checkpoint_path("map_k_t", 100).with_suffix(".json").read_text())["k"] == 10.0
