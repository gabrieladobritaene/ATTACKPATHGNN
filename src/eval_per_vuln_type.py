"""
Per-Vulnerability-Type Evaluation on SmartBugs Wild
====================================================
Parses the 'tools' column from SmartBugs Wild to extract vulnerability types,
then reports per-type precision/recall/F1 for AttackPathGNN.

Usage:
    python eval_per_vuln_type.py --samples 10000
    python eval_per_vuln_type.py --samples 10000 --model best_attack_path_detector.pt
"""

import argparse, os, sys, ast, json, time
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from collections import Counter, defaultdict
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attackpathgnn import AdvancedGraphBuilder, AttackPathVulnGNN
from unified_data_loader import (
    load_malicious_from_csv, load_benign_from_parquet,
    merge_datasets, build_graphs_from_dataframe, create_data_splits,
)

VULN_CATEGORY_MAP = {
    'reentrancy': 'Reentrancy',
    'reentrancy-eth': 'Reentrancy',
    'reentrancy-no-eth': 'Reentrancy',
    'reentrancy-benign': 'Reentrancy',
    'reentrancy-events': 'Reentrancy',
    'reentrancy-unlimited-gas': 'Reentrancy',

    'access-control': 'Access Control',
    'access_control': 'Access Control',
    'unprotected-upgrade': 'Access Control',
    'suicidal': 'Access Control',
    'tx-origin': 'Access Control',
    'arbitrary-send-eth': 'Access Control',
    'arbitrary-send-erc20': 'Access Control',

    'arithmetic': 'Arithmetic',
    'integer-overflow': 'Arithmetic',
    'integer_overflow_and_underflow': 'Arithmetic',
    'unchecked-math': 'Arithmetic',
    'divide-before-multiply': 'Arithmetic',

    'unchecked-lowlevel': 'Unchecked Return',
    'unchecked-send': 'Unchecked Return',
    'unchecked_low_level_calls': 'Unchecked Return',
    'unchecked-transfer': 'Unchecked Return',

    'denial_of_service': 'DoS',
    'dos': 'DoS',
    'calls-loop': 'DoS',
    'locked-ether': 'DoS',

    'front_running': 'Front-Running',
    'front-running': 'Front-Running',
    'timestamp': 'Front-Running',
    'weak-prng': 'Front-Running',
    'block-timestamp': 'Front-Running',
    'time_manipulation': 'Front-Running',

    'controlled-delegatecall': 'Delegatecall',
    'delegatecall': 'Delegatecall',

    'short_addresses': 'Other',
    'other': 'Other',
    'shadowing-state': 'Other',
    'shadowing-local': 'Other',
    'uninitialized-state': 'Other',
    'uninitialized-local': 'Other',
    'incorrect-equality': 'Other',
}


def categorize_vulnerability(vuln_name):
    vuln_lower = vuln_name.lower().strip().replace(' ', '_').replace('-', '_')
    for key, cat in VULN_CATEGORY_MAP.items():
        if key.replace('-', '_') in vuln_lower or vuln_lower in key.replace('-', '_'):
            return cat
    return 'Other'


def extract_vuln_types_from_tools(tools_str):
    """Parse the tools column and extract vulnerability categories."""
    if pd.isna(tools_str) or not tools_str or tools_str == '{}':
        return set()

    categories = set()
    try:
        tools_data = ast.literal_eval(str(tools_str))
        for tool_name, tool_result in tools_data.items():
            vulns = []
            if isinstance(tool_result, dict):
                vulns = tool_result.get('vulnerabilities', [])
                if isinstance(vulns, dict):
                    vulns = list(vulns.keys())
            elif isinstance(tool_result, list):
                vulns = tool_result

            for v in vulns:
                if isinstance(v, dict):
                    v = v.get('type', v.get('name', str(v)))
                cat = categorize_vulnerability(str(v))
                categories.add(cat)
    except Exception:
        pass
    return categories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--csv', type=str,
                        default='contracts/train/malicious/train_smartbugs_wild.csv')
    parser.add_argument('--parquet', type=str, default='contracts/train/benign')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained model .pt file')
    parser.add_argument('--batch', type=int, default=32)
    args = parser.parse_args()

    print("=" * 70)
    print("  PER-VULNERABILITY-TYPE EVALUATION")
    print("=" * 70)

    # -- Load data (same split as ablation) --
    df_mal = load_malicious_from_csv(args.csv, args.samples)
    df_ben = load_benign_from_parquet(args.parquet, args.samples)
    df = merge_datasets(df_mal, df_ben, balance_ratio=1.0)

    # Extract vulnerability categories for malicious contracts
    print("\nExtracting vulnerability types from tools column...")
    df['vuln_types'] = df['tools'].apply(extract_vuln_types_from_tools)

    vuln_counts = Counter()
    for vt_set in df[df['label'] == 1]['vuln_types']:
        for v in vt_set:
            vuln_counts[v] += 1

    print("\nVulnerability type distribution in malicious contracts:")
    for vtype, count in vuln_counts.most_common():
        print(f"  {vtype:<20s}: {count}")

    # -- Build graphs --
    builder = AdvancedGraphBuilder()
    graphs = build_graphs_from_dataframe(df, builder)

    # Map graphs back to their DataFrame rows for vuln type labels
    graph_row_indices = [g.row_idx for g in graphs]
    graph_vuln_types = []
    for g in graphs:
        row = df.loc[g.row_idx]
        graph_vuln_types.append(row['vuln_types'])

    # -- Same split --
    labels = [g.y.item() for g in graphs]
    train_val_graphs, test_graphs, train_val_idx, test_idx = train_test_split(
        list(range(len(graphs))), list(range(len(graphs))),
        test_size=0.2, random_state=42, stratify=labels,
    )

    # Redo split properly
    train_val_graphs_actual, test_graphs_actual = train_test_split(
        graphs, test_size=0.2, random_state=42, stratify=labels
    )

    test_labels = [g.y.item() for g in test_graphs_actual]

    # Get vuln types for test set
    test_vuln_types_list = []
    for g in test_graphs_actual:
        row = df.loc[g.row_idx]
        test_vuln_types_list.append(row['vuln_types'])

    print(f"\nTest set: {len(test_graphs_actual)} contracts")

    # -- Get predictions --
    if args.model and os.path.exists(args.model):
        print(f"\nLoading model from: {args.model}")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = AttackPathVulnGNN().to(device)
        model.load_state_dict(torch.load(args.model, map_location=device))
        model.eval()

        loader = DataLoader(test_graphs_actual, batch_size=args.batch, shuffle=False)
        all_preds = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                output = model(batch)
                logits = output[0] if isinstance(output, tuple) else output
                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
    else:
        print("\nNo model specified. Training a fresh model on train split...")
        train_val_labels = [g.y.item() for g in train_val_graphs_actual]
        train_graphs, val_graphs = train_test_split(
            train_val_graphs_actual, test_size=0.125, random_state=42,
            stratify=train_val_labels
        )

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = AttackPathVulnGNN().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)
        loader = DataLoader(train_graphs, batch_size=args.batch, shuffle=True)

        print(f"  Training on {len(train_graphs)} graphs for 15 epochs...")
        for epoch in range(1, 16):
            model.train()
            for batch in loader:
                batch = batch.to(device)
                output = model(batch)
                logits = output[0] if isinstance(output, tuple) else output
                loss = torch.nn.functional.cross_entropy(logits, batch.y)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if epoch % 5 == 0 or epoch == 1:
                model.eval()
                val_loader = DataLoader(val_graphs, batch_size=args.batch)
                val_preds, val_labels_list = [], []
                with torch.no_grad():
                    for batch in val_loader:
                        batch = batch.to(device)
                        output = model(batch)
                        val_logits = output[0] if isinstance(output, tuple) else output
                        val_preds.extend(val_logits.argmax(1).cpu().tolist())
                        val_labels_list.extend(batch.y.cpu().tolist())
                val_f1 = f1_score(val_labels_list, val_preds)
                print(f"    Epoch {epoch:02d} | Val F1: {val_f1:.3f}")

        model.eval()
        test_loader = DataLoader(test_graphs_actual, batch_size=args.batch, shuffle=False)
        all_preds = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                output = model(batch)
                test_logits = output[0] if isinstance(output, tuple) else output
                all_preds.extend(test_logits.argmax(1).cpu().tolist())

    # -- Overall metrics --
    gt = np.array(test_labels)
    pred = np.array(all_preds)

    print(f"\n{'='*70}")
    print(f"  OVERALL RESULTS (n={len(gt)})")
    print(f"{'='*70}")
    print(f"  Accuracy:  {accuracy_score(gt, pred):.3f}")
    print(f"  Precision: {precision_score(gt, pred):.3f}")
    print(f"  Recall:    {recall_score(gt, pred):.3f}")
    print(f"  F1:        {f1_score(gt, pred):.3f}")
    tn, fp, fn, tp = confusion_matrix(gt, pred).ravel()
    print(f"  Confusion: TN={tn} FP={fp} FN={fn} TP={tp}")

    # -- Per vulnerability type metrics --
    print(f"\n{'='*70}")
    print(f"  PER-VULNERABILITY-TYPE RESULTS")
    print(f"{'='*70}")

    # For each vulnerability type, find test contracts that have that type
    type_results = {}
    all_types = set()
    for vt_set in test_vuln_types_list:
        all_types.update(vt_set)

    for vtype in sorted(all_types):
        if vtype == 'Other':
            continue

        # Indices of malicious test contracts with this vulnerability type
        vuln_indices = [i for i, vt_set in enumerate(test_vuln_types_list)
                        if vtype in vt_set and test_labels[i] == 1]

        # Add benign contracts for a balanced evaluation
        benign_indices = [i for i in range(len(test_labels)) if test_labels[i] == 0]

        eval_indices = vuln_indices + benign_indices
        if len(vuln_indices) < 5:
            continue

        type_gt = np.array([test_labels[i] for i in eval_indices])
        type_pred = np.array([all_preds[i] for i in eval_indices])

        type_acc = accuracy_score(type_gt, type_pred)
        type_prec = precision_score(type_gt, type_pred, zero_division=0)
        type_rec = recall_score(type_gt, type_pred, zero_division=0)
        type_f1 = f1_score(type_gt, type_pred, zero_division=0)

        tn_t, fp_t, fn_t, tp_t = confusion_matrix(type_gt, type_pred).ravel()

        type_results[vtype] = {
            'n_vuln': len(vuln_indices),
            'n_total': len(eval_indices),
            'accuracy': float(type_acc),
            'precision': float(type_prec),
            'recall': float(type_rec),
            'f1': float(type_f1),
            'tp': int(tp_t), 'fp': int(fp_t),
            'fn': int(fn_t), 'tn': int(tn_t),
        }

    print(f"\n  {'Vulnerability Type':<20s} {'N':>5s} {'Acc':>6s} {'Prec':>6s} "
          f"{'Rec':>6s} {'F1':>6s} {'TP':>5s} {'FP':>5s} {'FN':>5s}")
    print(f"  {'-'*20} {'-'*5} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*5} {'-'*5} {'-'*5}")

    for vtype in sorted(type_results.keys()):
        r = type_results[vtype]
        print(f"  {vtype:<20s} {r['n_vuln']:>5d} {r['accuracy']:>6.1%} {r['precision']:>6.1%} "
              f"{r['recall']:>6.1%} {r['f1']:>6.1%} {r['tp']:>5d} {r['fp']:>5d} {r['fn']:>5d}")

    # -- Detection rate for malicious contracts only (recall per type) --
    print(f"\n{'='*70}")
    print(f"  DETECTION RATE (malicious contracts only)")
    print(f"{'='*70}")
    print(f"\n  {'Vulnerability Type':<20s} {'Total':>6s} {'Detected':>8s} {'Missed':>7s} {'Rate':>7s}")
    print(f"  {'-'*20} {'-'*6} {'-'*8} {'-'*7} {'-'*7}")

    for vtype in sorted(type_results.keys()):
        r = type_results[vtype]
        detected = r['tp']
        missed = r['fn']
        total = detected + missed
        rate = detected / total if total > 0 else 0
        print(f"  {vtype:<20s} {total:>6d} {detected:>8d} {missed:>7d} {rate:>7.1%}")

    # Save results
    output = {
        'overall': {
            'accuracy': float(accuracy_score(gt, pred)),
            'precision': float(precision_score(gt, pred)),
            'recall': float(recall_score(gt, pred)),
            'f1': float(f1_score(gt, pred)),
        },
        'per_type': type_results,
    }
    with open('per_vuln_type_results.json', 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: per_vuln_type_results.json")


if __name__ == '__main__':
    main()
