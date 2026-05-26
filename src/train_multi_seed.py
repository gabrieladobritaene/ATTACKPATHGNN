"""
Multi-Seed Training for AttackPathGNN
======================================
Trains N independent AttackPathGNN models with different random seeds and
saves each checkpoint to a seed-specific path. Use the resulting checkpoints
with eval_smartbugs_curated.py and eval_smartbugs_wild.py, then aggregate
with aggregate_multiseed.py to obtain mean +/- std on every metric.

Notes:
- The data split inside train_detector_unified() is hardcoded to
  random_state=42, so all seeds train on the SAME train/val/test partitions.
  This is the standard multi-seed protocol: variance comes from model
  initialisation and minibatch order, not from re-splitting the data.
- After each training run, the produced 'best_attack_path_detector.pt' is
  renamed/moved to '<output_dir>/seed_<s>_best.pt' to preserve all N
  checkpoints.

Usage:
    python train_multi_seed.py --seeds 1 2 3 4 5
    python train_multi_seed.py --seeds 1 2 3 --epochs 15 --max-samples 5000
    python train_multi_seed.py --seeds 1 2 3 --output-dir checkpoints/

Outputs:
    <output_dir>/seed_<s>_best.pt          for each seed s
    <output_dir>/seed_<s>_train.json       per-seed training summary
    <output_dir>/training_summary.json     across-seed summary
"""

import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attackpathgnn import train_detector_unified  # noqa: E402


DEFAULT_CKPT = "best_attack_path_detector.pt"


def set_global_seeds(seed: int):
    """Make every observable source of randomness deterministic for one run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5],
                        help="Random seeds to train with")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max-samples", type=int, default=2000,
                        help="Max samples per class (vulnerable / benign)")
    parser.add_argument("--malicious-csv", type=str,
                        default="contracts/train/malicious/train_smartbugs_wild.csv")
    parser.add_argument("--benign-dir", type=str,
                        default="contracts/train/benign")
    parser.add_argument("--output-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(args.malicious_csv):
        print(f"ERROR: malicious CSV not found: {args.malicious_csv}")
        sys.exit(1)
    if not os.path.exists(args.benign_dir):
        print(f"ERROR: benign directory not found: {args.benign_dir}")
        sys.exit(1)

    print("=" * 78)
    print("  ATTACKPATHGNN MULTI-SEED TRAINING")
    print("=" * 78)
    print(f"  Seeds:           {args.seeds}")
    print(f"  Epochs/seed:     {args.epochs}")
    print(f"  Samples/class:   {args.max_samples}")
    print(f"  Output dir:      {out_dir.resolve()}")
    print("=" * 78)

    summary = {
        "seeds": args.seeds,
        "epochs": args.epochs,
        "max_samples_per_class": args.max_samples,
        "runs": [],
    }

    for s_idx, seed in enumerate(args.seeds):
        print()
        print("#" * 78)
        print(f"#  RUN {s_idx + 1}/{len(args.seeds)}   |   SEED = {seed}")
        print("#" * 78)

        set_global_seeds(seed)
        t0 = time.perf_counter()

        try:
            result = train_detector_unified(
                malicious_csv=args.malicious_csv,
                benign_parquet_dir=args.benign_dir,
                epochs=args.epochs,
                max_samples_per_class=args.max_samples,
            )
        except Exception as e:
            print(f"  TRAINING FAILED for seed={seed}: {e}")
            summary["runs"].append({
                "seed": seed, "status": "failed", "error": str(e),
            })
            continue

        elapsed = time.perf_counter() - t0

        if result is None:
            print(f"  TRAINING returned None for seed={seed}")
            summary["runs"].append({
                "seed": seed, "status": "no_result", "elapsed_sec": elapsed,
            })
            continue

        # Move the checkpoint to a seed-specific path
        ckpt_dst = out_dir / f"seed_{seed}_best.pt"
        if os.path.exists(DEFAULT_CKPT):
            shutil.move(DEFAULT_CKPT, str(ckpt_dst))
            print(f"  -> moved {DEFAULT_CKPT} to {ckpt_dst}")
        else:
            print(f"  WARN: expected {DEFAULT_CKPT} not found after training")
            ckpt_dst = None

        run_info = {
            "seed": seed,
            "status": "ok",
            "checkpoint": str(ckpt_dst) if ckpt_dst else None,
            "elapsed_sec": round(elapsed, 1),
            "epochs": args.epochs,
        }
        summary["runs"].append(run_info)

        with open(out_dir / f"seed_{seed}_train.json", "w") as f:
            json.dump(run_info, f, indent=2)

    # Final summary
    with open(out_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print()
    print("=" * 78)
    print("  TRAINING COMPLETE")
    print("=" * 78)
    ok = [r for r in summary["runs"] if r["status"] == "ok"]
    print(f"  Successful runs: {len(ok)}/{len(args.seeds)}")
    for r in summary["runs"]:
        if r["status"] == "ok":
            print(f"    seed={r['seed']:>3d}  ckpt={r['checkpoint']}  "
                  f"({r['elapsed_sec']/60:.1f} min)")
        else:
            print(f"    seed={r['seed']:>3d}  FAILED ({r['status']})")
    print(f"\n  Summary written to: {out_dir / 'training_summary.json'}")
    print(f"\n  Next step:")
    for r in ok:
        print(f"    python eval_smartbugs_curated.py --model {r['checkpoint']} "
              f"--out {out_dir}/curated_seed_{r['seed']}.json")
    print(f"    python aggregate_multiseed.py {out_dir}/curated_seed_*.json")


if __name__ == "__main__":
    main()
