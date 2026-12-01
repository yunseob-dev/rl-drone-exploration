"""EXP-01 secondary metric: share of reachable free cells seen right after reset, by sensor radius.

Design section 6 ("반경별 출발 직후 드러나는 빈칸의 비율"); same buildings and conditions as the speed measurement
(section 5: density 12 %, lintel present, PRE_SEEDS). Writes initial_reveal.csv and meta_initial_reveal.json to
exp_dir("exp01_env-speed-and-3d-check").

    uv run python scripts/exp01_initial_reveal.py
"""
from __future__ import annotations

import csv
import json

from drone_rl import contract as c
from drone_rl.env import DroneExploreEnv

from measure_env import EXP, RADII, SIZES, _building  # same conditions as speed.csv

COLS = ("seed", "size", "height", "sensor_radius", "n_reachable", "initial_free", "initial_ratio")


def main():
    rows = []
    for size, height, k in SIZES:
        buildings = [_building(size, height, k, s) for s in c.PRE_SEEDS]
        for r in RADII:
            env = DroneExploreEnv(sensor_radius=r, height_max=max(height, c.HEIGHT_MAX))
            for b in buildings:
                _, info = env.reset(options={"building": b, "battery": c.battery_for(b, 1.5)})
                rows.append({"seed": b.seed, "size": size, "height": height, "sensor_radius": r,
                             "n_reachable": b.n_reachable, "initial_free": info["new_free"],
                             "initial_ratio": round(info["coverage"], 6)})
    out = c.exp_dir(EXP)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "initial_reveal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    meta = c.run_meta(seeds="PRE_SEEDS (200)", density=0.12, lintel_depth=c.LINTEL_DEPTH)
    (out / "meta_initial_reveal.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
