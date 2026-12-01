"""Scene 4: one representative building per curriculum stage. Owned by drone-dev3.

Rule (video-plan.md): for stages 1-4, the smallest validation seed, the middle of that stage's levels, the
chosen checkpoint's policy. Writes one GIF per stage.
    uv run python scripts/scene4_curriculum.py --policy ppo:ppo_curr_32:100 [--fake]
With --fake the policy is nearest and buildings come from the training range.
"""
from __future__ import annotations

import argparse

import scene_common as sc

from drone_rl import contract as c
from drone_rl import record

SCENE = "scene4_curriculum"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="nearest on training-range buildings, under dev3_check")
    ap.add_argument("--policy", help="ppo:<run>:<pct> of the chosen checkpoint")
    args = ap.parse_args(argv)
    if not args.fake and not args.policy:
        ap.error("--policy is required (or --fake)")
    policy = "nearest" if args.fake else args.policy
    out = sc.out_dir(SCENE, fake=args.fake)
    seed = sc.FAKE_SEEDS[0] if args.fake else min(c.SEED_SETS[sc.SCENE_SEEDSET])
    chosen = []
    for s in c.STAGES:
        k = s["stage"]
        spec, battery = f"stage{k}:{seed}", sc.level_spec(sc.middle_level(k))
        tr = sc.run_spec(policy, spec, battery)
        title = sc.tag(f"stage {k} {s['name']}  {spec}  {battery}  {policy}", args.fake)
        sc.write_gif(record.trace_frames(tr, title=title), out / f"stage{k}.gif", fake=args.fake)
        chosen.append({"stage": k, "building": spec, "battery": battery, "steps": len(tr.cells) - 1,
                       "coverage": tr.coverage[-1], "success": tr.success})
    sc.write_selection(out, rule="per stage: smallest validation seed, middle of the stage's levels, chosen policy",
                       chosen={"policy": policy, "stages": chosen}, n_match=len(chosen), n_total=len(chosen),
                       fake=args.fake)
    ckpt = None
    if not args.fake:
        method, run, pct = sc.parse_policy_spec(policy)
        ckpt = {"run": run, "pct": pct, "path": str(c.checkpoint_path(run, pct))} if run else None
    sc.finish(out, fake=args.fake, scene=SCENE, policy=policy, checkpoint=ckpt)


if __name__ == "__main__":
    main()
