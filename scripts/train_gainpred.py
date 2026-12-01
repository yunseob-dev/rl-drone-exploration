"""Train one gain predictor for the map-patch policy (02-contracts 12d; seeds 1 and 2 of decision 26 / EXP-07).

    uv run python scripts/train_gainpred.py --seed 1 --data-seed 106 --workers 4
    uv run python scripts/train_gainpred.py --seed 2 --data-seed 206 --workers 4

Same data collection and training as EXP-06 (drone_rl.gainpred): hl_first_b on 500 training-seed stage4 buildings
drawn from default_rng(data_seed), decisions sampled at 15%, predictor trained with torch seed `seed`; buildings are
split 80 / 20 by default_rng(data_seed). Seed 0 is EXP-06's predictor (outputs/exp/exp06_.../models/patch.pt).
Writes outputs/models/gainpred_s<seed>/: patch.pt, data.npz, metrics.json (validation MAE, R², hit rate; est too)
and meta.json. Never uses hyp, eval or val buildings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import numpy as np

from drone_rl import contract as c


def out_dir(seed: int):
    return c.OUTPUT_ROOT / "models" / f"gainpred_s{seed}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True, help="torch seed of the predictor")
    ap.add_argument("--data-seed", type=int, required=True, help="draws the buildings, levels, samples and the split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=None, help="default: gainpred.COLLECT_DEFAULTS (500)")
    ap.add_argument("--epochs", type=int, default=None, help="default: gainpred.TRAIN_DEFAULTS (15)")
    args = ap.parse_args(argv)

    from drone_rl import gainpred as g

    base = c.run_meta()
    if base["dirty"]:
        print("WARNING: code differs from the commit (dirty); results measured this way are not used", file=sys.stderr)
    d = out_dir(args.seed)
    d.mkdir(parents=True, exist_ok=True)
    episodes = args.episodes or g.COLLECT_DEFAULTS["episodes"]
    epochs = args.epochs or g.TRAIN_DEFAULTS["epochs"]

    data = g.collect_data(data_seed=args.data_seed, episodes=episodes, workers=args.workers)
    collect_s = float(data.pop("seconds"))
    np.savez_compressed(d / "data.npz", **data)
    t0 = time.perf_counter()
    model = g.train_predictor(data, seed=args.seed, val_seed=args.data_seed, epochs=epochs)
    train_s = time.perf_counter() - t0
    g.save_predictor(model, d / "patch.pt")

    val = g.val_buildings(data, args.data_seed)
    metrics = {"patch": g.evaluate_predictor(g.predict_batch(model, data["x"][val], data["patch"][val]), data, val),
               "est": g.evaluate_predictor(data["los_gain"][val].astype(np.float32), data, val)}
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    meta = {**base, "seed": args.seed, "data_seed": args.data_seed, "val_seed": args.data_seed,
            "collect": {**g.COLLECT_DEFAULTS, "episodes": episodes, "policy": "hl_first_b",
                        "seconds": round(collect_s, 1), "decisions": int(data["decision"].max()) + 1,
                        "rows": int(len(data["gain"]))},
            "train": {**g.TRAIN_DEFAULTS, "epochs": epochs, "seconds": round(train_s, 1), "predictor": g.PREDICTOR},
            "data_sha256": hashlib.sha256((d / "data.npz").read_bytes()).hexdigest(),
            "data_bytes": (d / "data.npz").stat().st_size, "metrics": metrics,
            "rebuild": f"uv run python scripts/train_gainpred.py --seed {args.seed} --data-seed {args.data_seed}"}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps({"seed": args.seed, "data_seed": args.data_seed, **metrics, "collect_s": round(collect_s, 1),
                      "train_s": round(train_s, 1)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
