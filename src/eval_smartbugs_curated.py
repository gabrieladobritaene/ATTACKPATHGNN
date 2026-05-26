"""
Evaluation on SmartBugs Curated Dataset
========================================
Paper-grade evaluation harness for AttackPathGNN against the SmartBugs
Curated benchmark (~143 manually-labelled vulnerable Solidity contracts).

Reports four columns of detection rate per DASP10 category:
    Slither (optional, --run-slither)
    Mythril (optional, --run-mythril)
    Ours (rule-only ablation)   -- AttackPathGNN's precondition layer
                                   evaluated WITHOUT the GNN
    Ours (full)                 -- the trained AttackPathGNN model

Two rate definitions are reported side by side:
    strict       = detected / total                  (failures = missed)
    success-only = detected / (total - failed)       (failures excluded)

Reproducibility provenance (model SHA, dataset commit, seed) is embedded
in the JSON output.

Usage:
    python eval_smartbugs_curated.py --model best_attack_path_detector.pt
    python eval_smartbugs_curated.py --model best.pt --run-slither --run-mythril
    python eval_smartbugs_curated.py --rule-only-only      # no model, no static
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attackpathgnn import (  # noqa: E402
    AdvancedGraphBuilder,
    AttackPathVulnGNN,
    PreconditionExtractor,
    StateDependencyAnalyzer,
)


CURATED_REPO = "https://github.com/smartbugs/smartbugs-curated.git"


# ---------------------------------------------------------------------------
# DASP10 category mapping (one bucket per official category; no merging)
# ---------------------------------------------------------------------------
VULN_TYPE_MAP = {
    "reentrancy":                "Reentrancy",
    "access_control":            "Access Control",
    "arithmetic":                "Arithmetic",
    "unchecked_low_level_calls": "Unchecked Return",
    "denial_of_service":         "DoS",
    "bad_randomness":            "Bad Randomness",
    "front_running":             "Front-Running",
    "time_manipulation":         "Time Manipulation",
    "short_addresses":           "Short Address",
    "other":                     "Other",
}


# ---------------------------------------------------------------------------
# Per-type rule conjunctions (the "rule-only ablation" of AttackPathGNN)
#
# Each conjunction is a list of precondition names from
# PreconditionExtractor.TYPES that must ALL hold (score > 0.5) on at least
# one function in the contract for the rule to fire.
#
# Categories without a structural conjunction (DoS, Bad Randomness,
# Front-Running, Time Manipulation, Short Address, Other) are model-only:
# the rule-only ablation does not attempt to detect them.
# ---------------------------------------------------------------------------
RULE_CONJUNCTIONS = {
    "Reentrancy":       ["externally_callable", "has_external_call",
                         "state_after_call", "no_reentrancy_guard"],
    "Access Control":   ["externally_callable", "no_access_control",
                         "shares_mutable_state"],
    "Arithmetic":       ["unchecked_arithmetic"],
    "Unchecked Return": ["has_external_call"],  # weak signal; flagged in paper
}

RULE_THRESHOLD = 0.5  # per-precondition firing threshold


# ---------------------------------------------------------------------------
# Dataset acquisition
# ---------------------------------------------------------------------------
def clone_or_find_dataset(dataset_dir):
    if dataset_dir and os.path.exists(dataset_dir):
        print(f"  Using local dataset: {dataset_dir}")
        return dataset_dir

    default_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "smartbugs-curated"
    )
    if os.path.exists(default_dir):
        print(f"  Found local dataset: {default_dir}")
        return default_dir

    print("  Cloning SmartBugs Curated from GitHub...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", CURATED_REPO, default_dir],
            check=True, capture_output=True, timeout=120,
        )
        print(f"  Cloned to: {default_dir}")
        return default_dir
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"  ERROR: Could not clone repository: {e}")
        print(f"  Please clone manually:\n    git clone {CURATED_REPO}")
        sys.exit(1)


def get_dataset_commit(dataset_dir):
    try:
        out = subprocess.check_output(
            ["git", "-C", dataset_dir, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5,
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def load_curated_contracts(dataset_dir):
    contracts = []
    dataset_path = Path(dataset_dir)

    data_root = None
    for d in [dataset_path / "dataset", dataset_path / "contracts", dataset_path]:
        if d.exists():
            subdirs = [
                x for x in d.iterdir()
                if x.is_dir() and not x.name.startswith(".")
            ]
            if subdirs:
                data_root = d
                break

    if data_root is None:
        print(f"  ERROR: No contract directories under {dataset_dir}")
        print("  Expected: dataset_dir/<vuln_type>/*.sol")
        sys.exit(1)

    print(f"  Scanning: {data_root}")

    for vuln_dir in sorted(data_root.iterdir()):
        if not vuln_dir.is_dir() or vuln_dir.name.startswith("."):
            continue

        vuln_type_raw = vuln_dir.name.lower().strip()
        vuln_type = VULN_TYPE_MAP.get(
            vuln_type_raw, vuln_type_raw.replace("_", " ").title()
        )

        sol_files = list(vuln_dir.glob("*.sol")) or list(vuln_dir.rglob("*.sol"))
        for sol_file in sorted(sol_files):
            try:
                code = sol_file.read_text(encoding="utf-8", errors="ignore")
                if len(code) < 30:
                    continue
                contracts.append({
                    "name": sol_file.stem,
                    "path": str(sol_file),
                    "code": code,
                    "vuln_type": vuln_type,
                    "vuln_type_raw": vuln_type_raw,
                })
            except Exception:
                continue

    contracts.sort(key=lambda c: (c["vuln_type"], c["path"]))

    print(f"\n  Loaded {len(contracts)} contracts:")
    type_counts = defaultdict(int)
    for c in contracts:
        type_counts[c["vuln_type"]] += 1
    for vtype, count in sorted(type_counts.items()):
        print(f"    {vtype:<20s}: {count}")
    return contracts


# ---------------------------------------------------------------------------
# Detection: rule-only ablation (AttackPathGNN preconditions, no GNN)
# ---------------------------------------------------------------------------
def run_rule_ablation(code):
    """
    Returns (fired_per_type, num_funcs, error)
        fired_per_type : dict[type] -> bool (did any function satisfy the conjunction?)
        num_funcs      : int
        error          : Optional[str], None on success
    """
    fired = {t: False for t in RULE_CONJUNCTIONS}
    try:
        analyzer = StateDependencyAnalyzer()
        precond_ext = PreconditionExtractor()
        functions, interactions, all_access = analyzer.analyze(code)
        if not functions:
            return fired, 0, "no_functions"

        for func in functions:
            storage = all_access.get(func["name"], {})
            preconds = precond_ext.extract(
                func, storage, functions, all_access, code
            )
            pc_dict = {
                PreconditionExtractor.TYPES[tid]: score for tid, score in preconds
            }
            for vtype, names in RULE_CONJUNCTIONS.items():
                if all(pc_dict.get(n, 0.0) > RULE_THRESHOLD for n in names):
                    fired[vtype] = True

        # Reentrancy: also fire if structural reentrancy edge exists
        if interactions.get("reentry"):
            fired["Reentrancy"] = True

        return fired, len(functions), None
    except Exception as e:
        return fired, 0, f"exception:{type(e).__name__}:{str(e)[:60]}"


# ---------------------------------------------------------------------------
# Detection: full model
# ---------------------------------------------------------------------------
def run_model(code, builder, model, device):
    try:
        graph = builder.build(code, label=0)
        loader = DataLoader([graph], batch_size=1)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                out = model(batch)
                logits = out[0] if isinstance(out, tuple) else out
                probs = torch.softmax(logits, dim=1)
                pred = int(logits.argmax(dim=1).item())
                p_vuln = float(probs[0, 1].item())
                return pred, p_vuln, None
    except Exception as e:
        return None, 0.0, f"exception:{type(e).__name__}:{str(e)[:60]}"


# ---------------------------------------------------------------------------
# Detection: external static analysers (Slither, Mythril)
# ---------------------------------------------------------------------------
def run_slither(sol_path, timeout=60):
    """Returns (detected: bool, error: Optional[str])."""
    if shutil.which("slither") is None:
        return False, "slither_not_installed"
    try:
        proc = subprocess.run(
            ["slither", sol_path, "--print", "human-summary"],
            capture_output=True, timeout=timeout, text=True,
        )
        # Slither reports findings to stderr; any non-zero finding count = detected
        out = (proc.stdout or "") + (proc.stderr or "")
        # Heuristic: presence of "High" / "Medium" severity flags or any detector hit
        if any(tag in out for tag in ["High", "Medium", "INFO:Detectors:"]):
            return True, None
        return False, None
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exception:{type(e).__name__}"


def run_mythril(sol_path, timeout=180):
    """Returns (detected: bool, error: Optional[str])."""
    if shutil.which("myth") is None:
        return False, "mythril_not_installed"
    try:
        proc = subprocess.run(
            ["myth", "analyze", sol_path, "-o", "json"],
            capture_output=True, timeout=timeout, text=True,
        )
        out = proc.stdout or ""
        try:
            data = json.loads(out)
            issues = data.get("issues", []) if isinstance(data, dict) else []
            return len(issues) > 0, None
        except json.JSONDecodeError:
            return ("issues" in out.lower() and "no issues" not in out.lower()), None
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as e:
        return False, f"exception:{type(e).__name__}"


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def fmt_rate(detected, total, failed):
    """Returns (strict_pct, success_only_pct) as floats in [0, 100]."""
    strict = 100.0 * detected / max(total, 1)
    success = 100.0 * detected / max(total - failed, 1)
    return strict, success


def print_per_type_table(buckets, columns):
    """
    buckets: dict[vtype] -> dict[col_name] -> {'detected': int, 'failed': int, 'total': int}
    columns: list of col_name to print
    """
    headers = ["Vuln Type", "Total"]
    for col in columns:
        headers.extend([f"{col}", f"strict%", f"succ%"])

    widths = [22, 6] + [10, 8, 8] * len(columns)

    def row(vals):
        cells = []
        for w, v in zip(widths, vals):
            if isinstance(v, float):
                cells.append(f"{v:>{w}.1f}")
            else:
                cells.append(f"{str(v):>{w}}")
        print("  " + " ".join(cells))

    print()
    row(headers)
    print("  " + " ".join("-" * w for w in widths))

    overall = {col: {"detected": 0, "failed": 0, "total": 0} for col in columns}

    for vtype in sorted(buckets.keys()):
        b = buckets[vtype]
        total = b.get("total", 0)
        line_vals = [vtype, total]
        for col in columns:
            c = b.get(col, {"detected": 0, "failed": 0})
            strict, succ = fmt_rate(c["detected"], total, c["failed"])
            line_vals.extend([c["detected"], strict, succ])
            overall[col]["detected"] += c["detected"]
            overall[col]["failed"] += c["failed"]
            overall[col]["total"] += total
        row(line_vals)

    # Overall row
    print("  " + " ".join("-" * w for w in widths))
    overall_vals = ["OVERALL", sum(b.get("total", 0) for b in buckets.values())]
    for col in columns:
        c = overall[col]
        strict, succ = fmt_rate(c["detected"], c["total"], c["failed"])
        overall_vals.extend([c["detected"], strict, succ])
    row(overall_vals)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Path to trained AttackPathGNN checkpoint (.pt)")
    parser.add_argument("--dataset-dir", type=str, default=None)
    parser.add_argument("--run-slither", action="store_true",
                        help="Also evaluate Slither on each contract")
    parser.add_argument("--run-mythril", action="store_true",
                        help="Also evaluate Mythril on each contract")
    parser.add_argument("--rule-only-only", action="store_true",
                        help="Skip model loading; report only the rule-only ablation")
    parser.add_argument("--out", type=str, default="smartbugs_curated_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Determinism
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

    print("=" * 80)
    print("  SMARTBUGS CURATED BENCHMARK EVALUATION")
    print("=" * 80)

    dataset_dir = clone_or_find_dataset(args.dataset_dir)
    dataset_commit = get_dataset_commit(dataset_dir)
    contracts = load_curated_contracts(dataset_dir)
    if not contracts:
        print("  No contracts found.")
        return

    # ----- Setup -----
    builder = AdvancedGraphBuilder()

    model = None
    device = None
    model_sha = None
    if args.model and not args.rule_only_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(args.model, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
            cfg = ckpt.get("config", {})
        else:
            state = ckpt
            cfg = {}
        model = AttackPathVulnGNN(**cfg).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        with open(args.model, "rb") as f:
            model_sha = hashlib.sha256(f.read()).hexdigest()[:16]
        print(f"\n  Model loaded: {args.model}")
        print(f"  Model SHA-256 (16): {model_sha}")
        print(f"  Device: {device}")

    # Diagnostic: build first contract, print node types
    try:
        diag_graph = builder.build(contracts[0]["code"], label=0)
        print(f"  Graph node types: {list(diag_graph.node_types)}")
    except Exception as e:
        print(f"  WARN: First contract failed graph build: {e}")

    # ----- Evaluate -----
    print(f"\n  Evaluating {len(contracts)} contracts...")
    print(f"  Slither: {'on' if args.run_slither else 'off'}   "
          f"Mythril: {'on' if args.run_mythril else 'off'}   "
          f"Model: {'on' if model is not None else 'off'}")

    # buckets[vtype][col] = {'detected': n, 'failed': n}; buckets[vtype]['total'] also stored
    buckets = defaultdict(lambda: defaultdict(lambda: {"detected": 0, "failed": 0}))
    contract_records = []

    for c in tqdm(contracts, desc="Eval", file=sys.stdout):
        vtype = c["vuln_type"]
        buckets[vtype]["total"] = buckets[vtype].get("total", 0) + 1

        rec = {
            "name": c["name"],
            "vuln_type": vtype,
            "vuln_type_raw": c["vuln_type_raw"],
        }

        # ----- rule-only ablation -----
        fired, n_funcs, rule_err = run_rule_ablation(c["code"])
        rec["rule_n_funcs"] = n_funcs
        rec["rule_err"] = rule_err
        rec["rule_fired"] = {k: v for k, v in fired.items()}

        col = "Ours (rule-only)"
        if rule_err is not None:
            buckets[vtype][col]["failed"] += 1
        else:
            # Type-conditional: fired for THIS contract's labelled type?
            if vtype in RULE_CONJUNCTIONS:
                detected = fired.get(vtype, False)
            else:
                # Categories with no rule (DoS, Bad Randomness, ...) -> rule cannot detect them
                detected = False
            if detected:
                buckets[vtype][col]["detected"] += 1
            rec["rule_detected"] = detected

        # ----- full model -----
        if model is not None:
            pred, p_vuln, mod_err = run_model(c["code"], builder, model, device)
            rec["model_err"] = mod_err
            rec["model_p_vuln"] = round(p_vuln, 4)
            rec["model_pred"] = pred
            col = "Ours (full)"
            if mod_err is not None or pred is None:
                buckets[vtype][col]["failed"] += 1
            else:
                if pred == 1:
                    buckets[vtype][col]["detected"] += 1

        # ----- slither -----
        if args.run_slither:
            det, err = run_slither(c["path"])
            rec["slither_err"] = err
            rec["slither_detected"] = det
            col = "Slither"
            if err is not None and "not_installed" not in (err or ""):
                buckets[vtype][col]["failed"] += 1
            elif det:
                buckets[vtype][col]["detected"] += 1

        # ----- mythril -----
        if args.run_mythril:
            det, err = run_mythril(c["path"])
            rec["mythril_err"] = err
            rec["mythril_detected"] = det
            col = "Mythril"
            if err is not None and "not_installed" not in (err or ""):
                buckets[vtype][col]["failed"] += 1
            elif det:
                buckets[vtype][col]["detected"] += 1

        contract_records.append(rec)

    # ----- Print results -----
    print(f"\n{'=' * 80}")
    print("  DETECTION RATE BY VULNERABILITY TYPE")
    print("  strict% = detected / total           (failures count as missed)")
    print("  succ%   = detected / (total - failed)  (failures excluded)")
    print(f"{'=' * 80}")

    # Determine which columns are populated
    columns = []
    if args.run_slither:
        columns.append("Slither")
    if args.run_mythril:
        columns.append("Mythril")
    columns.append("Ours (rule-only)")
    if model is not None:
        columns.append("Ours (full)")

    # Strip the 'total' key out of buckets before passing to printer
    print_buckets = {}
    for vtype, cols in buckets.items():
        print_buckets[vtype] = {"total": cols.get("total", 0)}
        for col in columns:
            print_buckets[vtype][col] = cols.get(col, {"detected": 0, "failed": 0})

    print_per_type_table(print_buckets, columns)

    # ----- Save JSON output -----
    output = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "model_path": args.model,
        "model_sha256_16": model_sha,
        "dataset_dir": dataset_dir,
        "dataset_commit": dataset_commit,
        "rule_conjunctions": RULE_CONJUNCTIONS,
        "rule_threshold": RULE_THRESHOLD,
        "columns": columns,
        "buckets": {
            vtype: {
                "total": cols.get("total", 0),
                **{col: cols.get(col, {"detected": 0, "failed": 0}) for col in columns},
            }
            for vtype, cols in buckets.items()
        },
        "contracts": contract_records,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Wrote: {args.out}")
    print(f"  Provenance:")
    print(f"    seed              = {args.seed}")
    print(f"    model SHA-256 (16) = {model_sha}")
    print(f"    dataset commit     = {dataset_commit}")


if __name__ == "__main__":
    main()
