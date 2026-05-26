"""Summarize results_v2.json into a paper-ready table."""
import json
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

with open("results_v2.json", encoding="utf-8") as f:
    d = json.load(f)

b = d["buckets"]
cols = d["columns"]

print("=" * 92)
header = f'{"Category":<20}{"Total":>7} | '
for c in cols:
    header += f"{c:>20} | "
print(header)
print("-" * 92)

totals = {c: {"det": 0, "fail": 0, "tot": 0} for c in cols}
total_contracts = 0

for vt in sorted(b.keys()):
    row = b[vt]
    n = row["total"]
    total_contracts += n
    line = f"{vt:<20}{n:>7} | "
    for c in cols:
        det = row[c]["detected"]
        fail = row[c]["failed"]
        rate = 100 * det / max(n, 1)
        totals[c]["det"] += det
        totals[c]["fail"] += fail
        totals[c]["tot"] += n
        line += f"{det:3d}/{n:<3d} ({rate:5.1f}%)   | "
    print(line)

print("-" * 92)
overall = f'{"OVERALL":<20}{total_contracts:>7} | '
for c in cols:
    t = totals[c]
    rate = 100 * t["det"] / max(t["tot"], 1)
    overall += f'{t["det"]:3d}/{t["tot"]:<3d} ({rate:5.1f}%)   | '
print(overall)

print()
print("Failure breakdown:")
err_counts = {}
for r in d["contracts"]:
    for k in ["rule_err", "model_err", "slither_err", "mythril_err"]:
        v = r.get(k)
        if v is not None:
            key = (k, str(v)[:60])
            err_counts[key] = err_counts.get(key, 0) + 1
for (k, v), n in sorted(err_counts.items(), key=lambda x: -x[1]):
    print(f"  {k:<14} = {v!r:<55} : {n} contracts")

# Confidence distribution
print()
print("Model confidence distribution (P_vuln) on missed contracts:")
missed_probs = [r["model_p_vuln"] for r in d["contracts"]
                if r.get("model_pred") == 0]
detected_probs = [r["model_p_vuln"] for r in d["contracts"]
                  if r.get("model_pred") == 1]
if missed_probs:
    print(f"  Missed   ({len(missed_probs)} contracts): "
          f"min={min(missed_probs):.3f}  max={max(missed_probs):.3f}  "
          f"mean={sum(missed_probs)/len(missed_probs):.3f}")
if detected_probs:
    print(f"  Detected ({len(detected_probs)} contracts): "
          f"min={min(detected_probs):.3f}  max={max(detected_probs):.3f}  "
          f"mean={sum(detected_probs)/len(detected_probs):.3f}")

# Per-category misses
print()
print("Per-category model misses (P_vuln on missed contracts):")
from collections import defaultdict
miss_by_type = defaultdict(list)
for r in d["contracts"]:
    if r.get("model_pred") == 0:
        miss_by_type[r["vuln_type"]].append((r["name"], r["model_p_vuln"]))
for vt, lst in sorted(miss_by_type.items()):
    print(f"  {vt}: {len(lst)} miss(es)")
    for name, p in sorted(lst, key=lambda x: x[1]):
        print(f"    - {name:<45} P_vuln = {p:.3f}")
