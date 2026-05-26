"""Cross-seed miss analysis for AttackPathGNN on SmartBugs Curated."""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

SEEDS = [1, 2, 3, 4, 5]
ROOT = Path("checkpoints")

per_seed = {}
for s in SEEDS:
    with (ROOT / f"curated_seed_{s}.json").open("r", encoding="utf-8") as f:
        per_seed[s] = json.load(f)

names = [c["name"] for c in per_seed[SEEDS[0]]["contracts"]]
seen = {s: {c["name"]: c for c in per_seed[s]["contracts"]} for s in SEEDS}

miss_count = defaultdict(int)
miss_seeds = defaultdict(list)
miss_type = {}
miss_pvuln = defaultdict(list)
detected_pvuln = defaultdict(list)
for s in SEEDS:
    for c in per_seed[s]["contracts"]:
        n = c["name"]
        miss_type[n] = c["vuln_type"]
        if c["model_pred"] == 0:
            miss_count[n] += 1
            miss_seeds[n].append(s)
            miss_pvuln[n].append(c["model_p_vuln"])
        else:
            detected_pvuln[n].append(c["model_p_vuln"])

stable = sorted([n for n, k in miss_count.items() if k == 5], key=lambda n: miss_type[n])
borderline = sorted([n for n, k in miss_count.items() if 1 <= k <= 4], key=lambda n: (miss_type[n], -miss_count[n]))

print("=" * 90)
print(f"  STABLE MISSES (missed by ALL {len(SEEDS)} seeds)")
print("=" * 90)
by_type = defaultdict(list)
for n in stable:
    by_type[miss_type[n]].append(n)
for t in sorted(by_type):
    print(f"\n  {t}  ({len(by_type[t])} contracts)")
    for n in by_type[t]:
        mean_p = sum(miss_pvuln[n]) / len(miss_pvuln[n])
        print(f"    {n:50s}  mean P(vuln) = {mean_p:.3f}")

print()
print("=" * 90)
print(f"  BORDERLINE MISSES (missed by some but not all seeds)")
print("=" * 90)
by_type_b = defaultdict(list)
for n in borderline:
    by_type_b[miss_type[n]].append(n)
for t in sorted(by_type_b):
    print(f"\n  {t}  ({len(by_type_b[t])} contracts)")
    for n in by_type_b[t]:
        seeds_str = ",".join(map(str, miss_seeds[n]))
        miss_p = sum(miss_pvuln[n]) / len(miss_pvuln[n])
        det_p = sum(detected_pvuln[n]) / len(detected_pvuln[n]) if detected_pvuln[n] else float("nan")
        print(f"    {n:50s}  missed by seeds [{seeds_str}]  mean P(vuln) miss={miss_p:.3f} detect={det_p:.3f}")

print()
print("=" * 90)
print("  SUMMARY")
print("=" * 90)
print(f"  total contracts:     {len(names)}")
print(f"  stable misses:       {len(stable):3d}  (failed by all {len(SEEDS)} seeds)")
print(f"  borderline misses:   {len(borderline):3d}  (failed by 1-{len(SEEDS)-1} seeds)")
print(f"  always detected:     {len(names) - len(stable) - len(borderline):3d}")

per_seed_n_missed = []
for s in SEEDS:
    n_missed = sum(1 for c in per_seed[s]["contracts"] if c["model_pred"] == 0)
    per_seed_n_missed.append(n_missed)
    print(f"  seed {s}: {n_missed} missed -> detection rate = {(143 - n_missed) / 143 * 100:.2f}%")

mean_p_detected_overall = []
mean_p_missed_overall = []
for s in SEEDS:
    det_p = [c["model_p_vuln"] for c in per_seed[s]["contracts"] if c["model_pred"] == 1]
    miss_p = [c["model_p_vuln"] for c in per_seed[s]["contracts"] if c["model_pred"] == 0]
    if det_p:
        mean_p_detected_overall.append(sum(det_p) / len(det_p))
    if miss_p:
        mean_p_missed_overall.append(sum(miss_p) / len(miss_p))
import statistics as stats
print()
print(f"  mean P(vuln) on detected (per-seed mean):   {stats.mean(mean_p_detected_overall):.3f} +/- {stats.stdev(mean_p_detected_overall):.3f}")
print(f"  mean P(vuln) on missed   (per-seed mean):   {stats.mean(mean_p_missed_overall):.3f} +/- {stats.stdev(mean_p_missed_overall):.3f}")
