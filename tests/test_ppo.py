"""ppo.py: docs/dev/04-test-plan.md, ppo 1-5."""
import csv

import numpy as np
import pytest
import torch

from drone_rl import contract as c
from drone_rl import ppo
from drone_rl.env import DroneExploreEnv
from drone_rl.rollout import run_episode

FIX = c.fixture_building()


class _FixSampler:
    def __call__(self, rng):
        return FIX, 30, 1


def test_small_cnn_shapes():
    for hm in (None, 8):
        env = DroneExploreEnv(_FixSampler(), height_max=hm)
        ext = ppo.SmallCNN(env.observation_space)
        obs, _ = env.reset(seed=0)
        batch = {k: torch.as_tensor(np.stack([v, v])) for k, v in obs.items()}
        out = ext(batch)
        assert out.shape == (2, ppo.FEATURES_DIM)


def _info(stage, success, cov):
    return {"stage": stage, "success": success, "coverage": cov}


def test_curriculum_promotes_on_both_conditions():
    cur = ppo.Curriculum((1, 2, 3))
    good_cov = c.PROMOTE_COVERAGE[1] + 0.1
    for i in range(c.PROMOTE_WINDOW - 1):
        assert cur.add(_info(1, True, good_cov), 10, 1.0) is None  # window not full yet
    assert cur.add(_info(1, True, good_cov), 10, 1.0) == 2
    assert cur.stage == 2 and len(cur.window) == 0


def test_curriculum_needs_coverage_too():
    cur = ppo.Curriculum((1, 2))
    for _ in range(3 * c.PROMOTE_WINDOW):
        assert cur.add(_info(1, True, c.PROMOTE_COVERAGE[1] * 0.5), 1, 0.0) is None  # lands early: no promotion
    assert cur.stage == 1


def test_curriculum_return_rate_and_other_stages():
    cur = ppo.Curriculum((1, 2))
    cov = c.PROMOTE_COVERAGE[1] + 0.2
    n_fail = int(round(c.PROMOTE_WINDOW * (1 - c.PROMOTE_RETURN_RATE))) + 1
    for i in range(c.PROMOTE_WINDOW):
        assert cur.add(_info(1, i >= n_fail, cov), 5, 0.0) is None  # return rate just below the bar
    for _ in range(500):
        assert cur.add(_info(9, True, 1.0), 5, 0.0) is None  # episodes of another stage do not count
    assert len(cur.window) == c.PROMOTE_WINDOW


def test_curriculum_last_stage_never_promotes():
    cur = ppo.Curriculum((2,))
    for _ in range(2 * c.PROMOTE_WINDOW):
        assert cur.add(_info(2, True, 1.0), 5, 1.0) is None
    m = cur.means()
    assert m["return_rate"] == 1.0 and m["eff_coverage_mean"] == 1.0
    assert ppo.Curriculum((1,)).means()["return_rate"] == ""


def test_mix_after_promotion():
    env = DroneExploreEnv()
    env.set_stage(2, c.MIX_PREV)
    stages = [env.reset(seed=i)[1]["stage"] for i in range(300)]
    share = stages.count(1) / len(stages)
    assert abs(share - c.MIX_PREV) < 0.07


def test_load_policy_uses_mask(tmp_path):
    env = DroneExploreEnv(_FixSampler())
    model = ppo.make_model(env, seed=0, n_steps=64, batch_size=32)
    path = tmp_path / "m.zip"
    model.save(path)
    pol = ppo.load_policy(path)
    for shield in (False, True):
        tr = run_episode(DroneExploreEnv(shield=shield), pol, FIX, 20)
        assert len(tr.actions) >= 1
        if shield:
            assert tr.success


@pytest.mark.slow
def test_train_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    ppo.train("ppo_test_16", stages=(1, 2), total_steps=2000, seed=0, n_envs=2, n_steps=256, batch_size=64)
    assert c.checkpoint_path("ppo_test_16", 0).exists() and c.checkpoint_path("ppo_test_16", 100).exists()
    rows = list(csv.DictReader(open(c.train_log_path("ppo_test_16"))))
    assert rows and tuple(rows[0]) == c.TRAIN_LOG_COLUMNS
    assert (c.train_log_path("ppo_test_16").parent / "meta.json").exists()


@pytest.mark.slow
def test_train_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    kw = dict(stages=(1, 2), seed=0, n_envs=2, n_steps=128, batch_size=64)
    calls = []

    class Stop(Exception):
        pass

    def stop_after_25(run, pct, path):
        calls.append(pct)
        if pct == 25:
            raise Stop  # the container is reclaimed right after the 25 % checkpoint

    with pytest.raises(Stop):
        ppo.train("ppo_resume_16", total_steps=2048, on_checkpoint=stop_after_25, **kw)
    assert calls == [0, 25] and not c.checkpoint_path("ppo_resume_16", 50).exists()
    seen = []
    ppo.train("ppo_resume_16", total_steps=2048, resume=True, on_checkpoint=lambda r, p, _: seen.append(p), **kw)
    assert seen == [50, 100]
    import json

    st = json.loads(c.checkpoint_path("ppo_resume_16", 100).with_suffix(".json").read_text())
    assert st["num_timesteps"] >= 2048
    steps = [int(r["global_step"]) for r in csv.DictReader(open(c.train_log_path("ppo_resume_16")))]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert (c.train_log_path("ppo_resume_16").parent / "meta_resume_p025.json").exists()
    ppo.train("ppo_resume_16", total_steps=2048, resume=True, **kw)  # already finished: returns


def test_resume_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError):
        ppo.train("ppo_none_16", total_steps=100, resume=True)


def test_load_policy_single_thread(tmp_path):
    env = DroneExploreEnv(_FixSampler())
    ppo.make_model(env, seed=0, n_steps=64, batch_size=32).save(tmp_path / "m.zip")
    ppo.load_policy(tmp_path / "m.zip")
    assert torch.get_num_threads() == 1


@pytest.mark.slow
def test_train_init_from(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    kw = dict(seed=0, n_envs=2, n_steps=128, batch_size=64)
    ppo.train("ppo_src_16", stages=(1, 2), total_steps=512, **kw)
    st = json.loads(c.checkpoint_path("ppo_src_16", 100).with_suffix(".json").read_text())
    # pretend the source had been promoted, to check that the stage and window carry over
    st.update(stage_idx=1, window=[[True, 0.5, 0.5, 10, 5.0]] * 7)
    c.checkpoint_path("ppo_src_16", 100).with_suffix(".json").write_text(json.dumps(st))
    ppo.train("ppo_dst_16", stages=(1, 2), total_steps=512, init_from="ppo_src_16:100", landing_bonus=1.0,
              outage_keep=0.5, ent_coef=0.05, **kw)
    s0 = json.loads(c.checkpoint_path("ppo_dst_16", 0).with_suffix(".json").read_text())
    assert s0["stage_idx"] == 1 and len(s0["window"]) == 7 and s0["num_timesteps"] == 0
    rows = list(csv.DictReader(open(c.train_log_path("ppo_dst_16"))))
    assert rows and all(r["curriculum_stage"] == "2" for r in rows)
    meta = json.loads((c.train_log_path("ppo_dst_16").parent / "meta.json").read_text())
    assert meta["init_from"] == "ppo_src_16:100" and meta["landing_bonus"] == 1.0 and meta["outage_keep"] == 0.5
    assert c.checkpoint_path("ppo_dst_16", 100).exists()


@pytest.mark.slow
def test_train_stage_levels_meta(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    ppo.train("hl_lv_16", stages=(1, 2), total_steps=300, seed=0, n_envs=2, kind="hl", n_steps=64, batch_size=32,
              stage_levels={2: (0.125, 0.75)})
    meta = json.loads((c.train_log_path("hl_lv_16").parent / "meta.json").read_text())
    assert meta["stage_levels"] == {"2": [0.125, 0.75]}


def test_resume_source_prefers_the_newer_of_latest_and_pct(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    run = "ppo_src_16"
    assert ppo._resume_source(run) is None

    def put(path, step, **extra):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"zip")
        path.with_suffix(".json").write_text(json.dumps({"num_timesteps": step, **extra}))

    put(c.checkpoint_path(run, 25), 500)
    assert ppo._resume_source(run)[0] == 25
    put(ppo.resume_path(run), 700, last_pct=25)
    src, st = ppo._resume_source(run)
    assert src == "latest" and st["num_timesteps"] == 700
    put(c.checkpoint_path(run, 50), 1000)
    assert ppo._resume_source(run)[0] == 50  # the pct checkpoint is newer now
    put(c.checkpoint_path(run, 100), 2000)
    assert ppo._resume_source(run)[0] == 100  # finished runs stay finished


@pytest.mark.slow
def test_resume_every_saves_and_resumes_from_latest(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    kw = dict(stages=(1, 2), seed=0, n_envs=2, n_steps=128, batch_size=64)
    saves = []

    class Stop(Exception):
        pass

    def stop_on_third(run, path):
        saves.append(json.loads(path.with_suffix(".json").read_text())["num_timesteps"])
        if len(saves) == 3:
            raise Stop  # the container is reclaimed right after a resume-only save, past 25 %, before 50 %

    pcts = []
    with pytest.raises(Stop):
        ppo.train("ppo_rl_16", total_steps=2048, resume_every=250, on_resume_save=stop_on_third,
                  on_checkpoint=lambda r, p, _: pcts.append(p), **kw)
    assert pcts == [0, 25] and 512 <= saves[-1] < 1024 and saves == sorted(saves)
    st = json.loads(ppo.resume_path("ppo_rl_16").with_suffix(".json").read_text())
    assert st["last_pct"] == 25 and st["num_timesteps"] == saves[-1]
    seen = []
    ppo.train("ppo_rl_16", total_steps=2048, resume=True, resume_every=250,
              on_checkpoint=lambda r, p, _: seen.append(p), **kw)
    assert seen == [50, 100]  # 25 % is not written again
    log_dir = c.train_log_path("ppo_rl_16").parent
    assert (log_dir / f"meta_resume_latest_{saves[-1]}.json").exists()
    steps = [int(r["global_step"]) for r in csv.DictReader(open(c.train_log_path("ppo_rl_16")))]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    final = json.loads(c.checkpoint_path("ppo_rl_16", 100).with_suffix(".json").read_text())
    assert final["num_timesteps"] >= 2048 and final["episodes"] >= st["episodes"]


@pytest.mark.slow
def test_default_writes_no_resume_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "OUTPUT_ROOT", tmp_path)
    ppo.train("ppo_def_16", stages=(1, 2), total_steps=600, seed=0, n_envs=2, n_steps=128, batch_size=64)
    assert c.checkpoint_path("ppo_def_16", 100).exists() and not ppo.resume_path("ppo_def_16").exists()
