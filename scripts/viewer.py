"""Open one episode in the local 3D viewer. Owned by drone-dev3.

    uv run python scripts/viewer.py --policy nearest --building stage4:100 --battery L0.5
    uv run python scripts/viewer.py --policy nearest --building fixture --battery L1.0 --out path/viewer.html

Serves on 127.0.0.1 only (never other addresses). With --out it writes a self-contained HTML file instead.
"""
from __future__ import annotations

import argparse

from drone_rl import contract as c
from drone_rl import viewer
from drone_rl.env import DroneExploreEnv
from drone_rl.evaluate import make_policy, parse_battery, parse_building_spec, parse_policy_spec
from drone_rl.rollout import run_episode


def episode(policy_spec: str, building_spec: str, battery_spec: str, *, seed: int = 0) -> c.EpisodeTrace:
    method, _, _ = parse_policy_spec(policy_spec)
    building = parse_building_spec(building_spec)
    battery, _ = parse_battery(battery_spec, building)
    env = DroneExploreEnv(shield=(method == "ppo+shield"))
    return run_episode(env, make_policy(policy_spec, seed), building, battery)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", required=True, help="random | nearest | gain | gainlos | oracle | ppo:<run>:<pct> ...")
    ap.add_argument("--building", required=True, help="fixture | stage<k>:<seed>")
    ap.add_argument("--battery", required=True, help="L<level> | B<moves>")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random policy only")
    ap.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (0 picks a free one)")
    ap.add_argument("--out", help="write the HTML file here instead of serving it")
    args = ap.parse_args(argv)

    trace = episode(args.policy, args.building, args.battery, seed=args.seed)
    title = f"{args.policy}  {args.building}  {args.battery}"
    end = "LANDED" if trace.success else "BATTERY OUT"
    print(f"{title}: steps {len(trace.cells) - 1}  cov {trace.coverage[-1]:.3f}  {end}", flush=True)
    if args.out:
        print(viewer.write_html(trace, args.out, title=title))
    else:
        viewer.serve(viewer.page_html(viewer.build_payload(trace, title=title)), args.port)


if __name__ == "__main__":
    main()
