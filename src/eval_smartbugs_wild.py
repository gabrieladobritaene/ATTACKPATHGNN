"""
Evaluation on SmartBugs Wild Test Set
======================================
Paper-grade evaluation harness for AttackPathGNN against the held-out test
partition of SmartBugs Wild produced by unified_data_loader.

Reports binary-classification metrics (test set is balanced 50/50):
    Accuracy, Precision, Recall, F1            (macro AND weighted)
    False-positive rate, False-negative rate
    Confusion matrix
    Per-vulnerability-type detection rate (mapped from `tools` metadata)

The data split is reproduced bit-for-bit by re-running
unified_data_loader.load_data_for_training() with random_state=42, so the
test partition is identical for every checkpoint produced by
train_multi_seed.py.

Usage:
    python eval_smartbugs_wild.py --model checkpoints/seed_1_best.pt
    python eval_smartbugs_wild.py --model checkpoints/seed_1_best.pt \\
        --max-samples 5000 --out results_wild_seed_1.json
"""

import argparse
import ast
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch_geometric.loader import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attackpathgnn import AdvancedGraphBuilder, AttackPathVulnGNN  # noqa: E402
from unified_data_loader import load_data_for_training  # noqa: E402


# Map raw tool-finding names to the six SmartBugs Wild categories used in
# §4.1.5. Anything not matched falls into 'Other'.
TOOL_TO_CATEGORY = {
    # Reentrancy
    "reentrancy":              "Reentrancy",
    "reentrancy-eth":          "Reentrancy",
    "reentrancy-no-eth":       "Reentrancy",
    "reentrancy-events":       "Reentrancy",
    "reentrancy-benign":       "Reentrancy",
    "reentrancy-unlimited-gas": "Reentrancy",
    "external_call_in_loop":   "Reentrancy",
    # Access Control
    "access_control":          "Access Control",
    "tx-origin":               "Access Control",
    "tx_origin":               "Access Control",
    "suicidal":                "Access Control",
    "delegatecall-loop":       "Access Control",
    "arbitrary-send-eth":      "Access Control",
    # Arithmetic
    "arithmetic":              "Arithmetic",
    "integer-overflow":        "Arithmetic",
    "integer-underflow":       "Arithmetic",
    "overflow":                "Arithmetic",
    "underflow":               "Arithmetic",
    "div-by-zero":             "Arithmetic",
    # Unchecked Return
    "unchecked-call":          "Unchecked Return",
    "unchecked_low_level_calls": "Unchecked Return",
    "unchecked-lowlevel":      "Unchecked Return",
    "unchecked-send":          "Unchecked Return",
    "unchecked_return_value":  "Unchecked Return",
    # DoS
    "denial_of_service":       "DoS",
    "dos":                     "DoS",
    "dos-with-block-gas-limit": "DoS",
    "calls-loop":              "DoS",
    "controlled-array-length": "DoS",
    # Front-Running / Timestamp / Bad Randomness (catch-all bucket)
    "front_running":           "Front-Running",
    "front-running":           "Front-Running",
    "transaction-order-dependence": "Front-Running",
    "timestamp":               "Front-Running",
    "block-timestamp":         "Front-Running",
    "weak-prng":               "Front-Running",
    "bad_randomness":          "Front-Running",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def map_vulnerability_types(graph, df):
    """Return the set of vulnerability categories for a graph row, by
    parsing the `tools` column of df at graph.row_idx."""
    if not hasattr(graph, "row_idx"):
        return set()
    row = df.loc[graph.row_idx] if graph.row_idx in df.index else None
    if row is None:
        return set()
    tools_str = row.get("tools", None)
    if tools_str is None or (isinstance(tools_str, float) and np.isnan(tools_str)):
        return set()
    try:
        tools_data = ast.literal_eval(tools_str)
    except Exception:
        return set()
    cats = set()
    for tool, data in tools_data.items():
        if not isinstance(data, dict):
            continue
        for vuln in data.get("vulnerabilities", []) or []:
            if isinstance(vuln, dict):
                name = (vuln.get("name") or vuln.get("category")
                        or vuln.get("type") or "")
            else:
                name = str(vuln)
            name = name.lower().strip().replace(" ", "_")
            if name in TOOL_TO_CATEGORY:
                cats.add(TOOL_TO_CATEGORY[name])
    return cats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained AttackPathGNN checkpoint")
    parser.add_argument("--malicious-csv", type=str,
                        default="contracts/train/malicious/train_smartbugs_wild.csv")
    parser.add_argument("--benign-dir", type=str,
                        default="contracts/train/benign")
    parser.add_argument("--max-samples", type=int, default=2000,
                        help="Max samples per class (must match training!)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=str, default="results_wild.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    print("=" * 78)
    print("  SMARTBUGS WILD TEST EVALUATION")
    print("=" * 78)
    print(f"  Model:           {args.model}")
    print(f"  Max samples/cls: {args.max_samples}")
    print(f"  Eval seed:       {args.seed}")

    if not os.path.exists(args.model):
        print(f"\n  ERROR: model checkpoint not found: {args.model}")
        sys.exit(1)
    if not os.path.exists(args.malicious_csv):
        print(f"\n  ERROR: malicious CSV not found: {args.malicious_csv}")
        sys.exit(1)
    if not os.path.exists(args.benign_dir):
        print(f"\n  ERROR: benign dir not found: {args.benign_dir}")
        sys.exit(1)

    # ----- Load test split via the same loader used at training time -----
    print("\n  Loading dataset (this rebuilds graphs and re-runs the split)...")
    builder = AdvancedGraphBuilder()
    train_g, val_g, test_g, df_combined = load_data_for_training(
        malicious_csv=args.malicious_csv,
        benign_parquet_dir=args.benign_dir,
        builder=builder,
        max_samples_per_class=args.max_samples,
        balance_ratio=1.0,
    )
    print(f"\n  Test set size: {len(test_g)}")
    test_labels = [int(g.y.item()) for g in test_g]
    n_pos = sum(test_labels)
    n_neg = len(test_labels) - n_pos
    print(f"  Test class balance: vulnerable={n_pos}  benign={n_neg}")

    # ----- Load model -----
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
    print(f"\n  Loaded model | SHA-256 (16) = {model_sha} | device = {device}")

    # ----- Inference -----
    print(f"\n  Running inference on {len(test_g)} test contracts...")
    test_loader = DataLoader(test_g, batch_size=args.batch_size, shuffle=False)
    preds, labels, p_vulns = [], [], []
    failed = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Eval", file=sys.stdout):
            try:
                batch = batch.to(device)
                logits, _ = model(batch)
                probs = torch.softmax(logits, dim=-1)
                p = logits.argmax(dim=-1).cpu().numpy().tolist()
                pv = probs[:, 1].cpu().numpy().tolist()
                y = batch.y.long().cpu().numpy().tolist()
                preds.extend(p)
                labels.extend(y)
                p_vulns.extend(pv)
            except Exception as e:
                # Whole-batch failure: count batch_size as failed
                fb = batch.num_graphs if hasattr(batch, "num_graphs") else args.batch_size
                failed += fb
                print(f"    WARN: batch failed ({type(e).__name__}: {str(e)[:60]})")

    if not preds:
        print("\n  ERROR: no predictions produced.")
        sys.exit(1)

    preds = np.asarray(preds)
    labels = np.asarray(labels)

    # ----- Metrics -----
    acc = accuracy_score(labels, preds)
    p_macro = precision_score(labels, preds, average="macro", zero_division=0)
    r_macro = recall_score(labels, preds, average="macro", zero_division=0)
    f1_macro = f1_score(labels, preds, average="macro", zero_division=0)
    p_weighted = precision_score(labels, preds, average="weighted", zero_division=0)
    r_weighted = recall_score(labels, preds, average="weighted", zero_division=0)
    f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)

    # ----- Per-vulnerability-type detection rate (vulnerable contracts only) -----
    per_type = defaultdict(lambda: {"total": 0, "detected": 0})
    for g, pred in zip(test_g, preds):
        if int(g.y.item()) != 1:
            continue
        cats = map_vulnerability_types(g, df_combined)
        if not cats:
            cats = {"Unlabelled"}
        for c in cats:
            per_type[c]["total"] += 1
            if pred == 1:
                per_type[c]["detected"] += 1

    # ----- Print -----
    print()
    print("=" * 78)
    print("  HEADLINE METRICS  (test set N = {})".format(len(labels)))
    print("=" * 78)
    print(f"  Accuracy             : {acc:.4f}")
    print(f"  Precision (macro)    : {p_macro:.4f}")
    print(f"  Recall    (macro)    : {r_macro:.4f}")
    print(f"  F1        (macro)    : {f1_macro:.4f}")
    print(f"  Precision (weighted) : {p_weighted:.4f}")
    print(f"  Recall    (weighted) : {r_weighted:.4f}")
    print(f"  F1        (weighted) : {f1_weighted:.4f}")
    print(f"  False-positive rate  : {fpr:.4f}  ({fp} / {fp+tn} benign misflagged)")
    print(f"  False-negative rate  : {fnr:.4f}  ({fn} / {fn+tp} vulnerable missed)")
    if failed > 0:
        print(f"  Batch failures       : {failed} contracts (excluded from metrics)")

    print()
    print("  Confusion matrix:")
    print(f"                 Predicted")
    print(f"                 Benign    Vulnerable")
    print(f"  Actual Benign  {tn:6d}    {fp:6d}")
    print(f"  Actual Vuln    {fn:6d}    {tp:6d}")

    print()
    print("=" * 78)
    print("  PER-VULNERABILITY-TYPE DETECTION RATE")
    print("  (computed on the vulnerable-only subset of the test set)")
    print("=" * 78)
    print(f"  {'Category':<22}{'Total':>7}{'Detected':>10}{'Rate':>9}")
    print("  " + "-" * 47)
    for cat in sorted(per_type.keys()):
        c = per_type[cat]
        t = c["total"]
        d = c["detected"]
        rate = 100 * d / max(t, 1)
        print(f"  {cat:<22}{t:>7d}{d:>10d}{rate:>8.1f}%")

    # ----- Save JSON -----
    output = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "model_path": args.model,
        "model_sha256_16": model_sha,
        "max_samples_per_class": args.max_samples,
        "test_set_size": len(labels),
        "test_set_balance": {"vulnerable": int(n_pos), "benign": int(n_neg)},
        "metrics": {
            "accuracy": acc,
            "precision_macro": p_macro,
            "recall_macro": r_macro,
            "f1_macro": f1_macro,
            "precision_weighted": p_weighted,
            "recall_weighted": r_weighted,
            "f1_weighted": f1_weighted,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
        },
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "batch_failures": failed,
        "per_type": {k: dict(v) for k, v in per_type.items()},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=float)
    print(f"\n  Wrote: {args.out}")


if __name__ == "__main__":
    main()
