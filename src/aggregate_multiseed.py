"""
Multi-Seed Result Aggregator
============================
Reads N evaluation JSON files (from eval_smartbugs_curated.py and/or
eval_smartbugs_wild.py) and produces mean +/- std tables suitable for
direct paper inclusion.

Usage:
    # Aggregate Curated runs
    python aggregate_multiseed.py checkpoints/curated_seed_*.json

    # Aggregate Wild runs
    python aggregate_multiseed.py checkpoints/wild_seed_*.json

    # Both at once (auto-detected by file structure)
    python aggregate_multiseed.py checkpoints/*.json --out summary.json

Outputs:
    - Console: paper-ready tables with mean +/- std and 95% CI
    - JSON: machine-readable summary at <--out>
"""

import argparse
import glob
import json
import math
import sys
from collections import defaultdict
from statistics import mean, stdev


def load_files(patterns):
    paths = []
    for p in patterns:
        if "*" in p or "?" in p:
            paths.extend(sorted(glob.glob(p)))
        else:
            paths.append(p)
    return paths


def is_wild_file(d):
    return "metrics" in d and "f1_macro" in d.get("metrics", {})


def is_curated_file(d):
    return "buckets" in d and "rule_conjunctions" in d


def ci95(values):
    """Half-width of the 95% confidence interval for the mean."""
    if len(values) < 2:
        return 0.0
    s = stdev(values)
    return 1.96 * s / math.sqrt(len(values))


def fmt(values, pct=True):
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{(values[0]*100 if pct else values[0]):.2f}"
    m = mean(values)
    s = stdev(values)
    if pct:
        return f"{m*100:.2f} +/- {s*100:.2f}"
    return f"{m:.4f} +/- {s:.4f}"


def aggregate_wild(files):
    """Aggregate metrics across multiple wild-test JSON files."""
    runs = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if not is_wild_file(d):
            continue
        runs.append(d)
    if not runs:
        return None

    metric_names = list(runs[0]["metrics"].keys())
    agg = {m: [r["metrics"][m] for r in runs] for m in metric_names}

    # Per-type rates (recall on vulnerable subset)
    cats = sorted({c for r in runs for c in r.get("per_type", {}).keys()})
    per_type_rates = {c: [] for c in cats}
    for r in runs:
        for c in cats:
            stats = r.get("per_type", {}).get(c)
            if stats and stats["total"] > 0:
                per_type_rates[c].append(stats["detected"] / stats["total"])

    summary = {
        "kind": "wild",
        "n_seeds": len(runs),
        "files": [r.get("model_path") for r in runs],
        "metrics_mean_std": {
            m: {
                "mean": float(mean(v)),
                "std": float(stdev(v)) if len(v) > 1 else 0.0,
                "ci95": float(ci95(v)),
                "values": v,
            }
            for m, v in agg.items()
        },
        "per_type_mean_std": {
            c: {
                "mean": float(mean(v)) if v else 0.0,
                "std": float(stdev(v)) if len(v) > 1 else 0.0,
                "ci95": float(ci95(v)),
                "n_runs_with_category": len(v),
            }
            for c, v in per_type_rates.items()
        },
    }

    # ---- Print ----
    print("=" * 78)
    print(f"  SMARTBUGS WILD TEST -- AGGREGATED OVER {len(runs)} SEEDS")
    print("=" * 78)
    print(f"  {'Metric':<25}{'Mean +/- Std (%)':>22}{'95% CI':>14}{'N':>6}")
    print("  " + "-" * 67)
    for m in metric_names:
        v = agg[m]
        if "rate" in m or "_macro" in m or "_weighted" in m or m == "accuracy":
            print(f"  {m:<25}{fmt(v):>22}{ci95(v)*100:>13.2f}%{len(v):>6}")
        else:
            print(f"  {m:<25}{fmt(v, pct=False):>22}{ci95(v):>14.4f}{len(v):>6}")

    if cats:
        print()
        print("  Per-vulnerability-type detection rate (recall, %):")
        print(f"  {'Category':<22}{'Mean +/- Std (%)':>22}{'95% CI':>14}{'N':>6}")
        print("  " + "-" * 64)
        for c in cats:
            v = per_type_rates[c]
            if v:
                print(f"  {c:<22}{fmt(v):>22}{ci95(v)*100:>13.2f}%{len(v):>6}")

    return summary


def aggregate_curated(files):
    """Aggregate detection rates across multiple curated JSON files."""
    runs = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if not is_curated_file(d):
            continue
        runs.append(d)
    if not runs:
        return None

    cats = sorted({c for r in runs for c in r["buckets"].keys()})
    cols = runs[0]["columns"]

    # rates[col][cat] = list of detection rates across seeds
    rates = defaultdict(lambda: defaultdict(list))
    overalls = defaultdict(list)  # rates[col] = list of overall rates

    for r in runs:
        per_col_total = {c: 0 for c in cols}
        per_col_det = {c: 0 for c in cols}
        for cat in cats:
            row = r["buckets"].get(cat, {})
            n = row.get("total", 0)
            for col in cols:
                cell = row.get(col, {"detected": 0, "failed": 0})
                if n > 0:
                    rates[col][cat].append(cell["detected"] / n)
                per_col_total[col] += n
                per_col_det[col] += cell["detected"]
        for col in cols:
            if per_col_total[col] > 0:
                overalls[col].append(per_col_det[col] / per_col_total[col])

    summary = {
        "kind": "curated",
        "n_seeds": len(runs),
        "files": [r.get("model_path") for r in runs],
        "columns": cols,
        "per_category_mean_std": {
            cat: {
                col: {
                    "mean": float(mean(rates[col][cat])) if rates[col][cat] else 0.0,
                    "std": float(stdev(rates[col][cat])) if len(rates[col][cat]) > 1 else 0.0,
                    "ci95": float(ci95(rates[col][cat])),
                    "values": rates[col][cat],
                }
                for col in cols
            }
            for cat in cats
        },
        "overall_mean_std": {
            col: {
                "mean": float(mean(overalls[col])) if overalls[col] else 0.0,
                "std": float(stdev(overalls[col])) if len(overalls[col]) > 1 else 0.0,
                "ci95": float(ci95(overalls[col])),
                "values": overalls[col],
            }
            for col in cols
        },
    }

    # ---- Print ----
    print("=" * 100)
    print(f"  SMARTBUGS CURATED -- AGGREGATED OVER {len(runs)} SEEDS")
    print("=" * 100)
    header = f"  {'Category':<20}"
    for col in cols:
        header += f"{col:>22}"
    print(header)
    print("  " + "-" * (20 + 22 * len(cols)))
    for cat in cats:
        line = f"  {cat:<20}"
        for col in cols:
            v = rates[col][cat]
            line += f"{fmt(v):>22}"
        print(line)
    print("  " + "-" * (20 + 22 * len(cols)))
    line = f"  {'OVERALL':<20}"
    for col in cols:
        v = overalls[col]
        line += f"{fmt(v):>22}"
    print(line)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+",
                        help="JSON files or glob patterns")
    parser.add_argument("--out", type=str, default="multiseed_summary.json")
    args = parser.parse_args()

    paths = load_files(args.files)
    if not paths:
        print("No files matched.")
        sys.exit(1)

    print(f"  Found {len(paths)} files: {[p.split(chr(92))[-1].split('/')[-1] for p in paths]}")
    print()

    # Split by kind
    wild_files, curated_files, other = [], [], []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as f:
                d = json.load(f)
            if is_wild_file(d):
                wild_files.append(p)
            elif is_curated_file(d):
                curated_files.append(p)
            else:
                other.append(p)
        except Exception as e:
            print(f"  Could not load {p}: {e}")
            other.append(p)

    summaries = {}
    if curated_files:
        summaries["curated"] = aggregate_curated(curated_files)
        print()
    if wild_files:
        summaries["wild"] = aggregate_wild(wild_files)
        print()
    if other:
        print(f"  Skipped (unrecognised format): {len(other)} files")

    if summaries:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)
        print(f"\n  Summary written: {args.out}")


if __name__ == "__main__":
    main()
