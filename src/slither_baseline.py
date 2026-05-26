"""
Slither Baseline Comparison
============================
Runs Slither on the same test set used for AttackPathGNN
and compares F1 scores.

Auto-detects pragma solidity version per contract and switches
solc via solc-select.

Prerequisites:
    pip install slither-analyzer solc-select
    solc-select install all    (or install specific versions)

Usage:
    python slither_baseline.py --samples 10000
    python slither_baseline.py --samples 500 --quick   # fast test run
"""

import argparse, os, sys, json, tempfile, time, subprocess, re
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

def load_test_split(csv_path, parquet_dir, max_samples):
    """Load and split data identically to ablation_study.py."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from unified_data_loader import (
        load_malicious_from_csv, load_benign_from_parquet,
        merge_datasets,
    )

    df_mal = load_malicious_from_csv(csv_path, max_samples)
    df_ben = load_benign_from_parquet(parquet_dir, max_samples)
    df = merge_datasets(df_mal, df_ben, balance_ratio=1.0)

    labels = df['label'].values

    # Exact same split as ablation: test_size=0.2, then val from remainder
    train_val_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=labels,
    )

    print(f"\nTest set: {len(test_df)} contracts")
    print(f"  Label 0 (benign): {(test_df['label']==0).sum()}")
    print(f"  Label 1 (malicious): {(test_df['label']==1).sum()}")
    return test_df


_PRAGMA_RE = re.compile(
    r'pragma\s+solidity\s*[\^~>=<]*\s*(0\.\d+\.\d+)', re.IGNORECASE
)

_installed_versions = set()
_current_solc_version = None


def get_installed_solc_versions():
    """Query solc-select for installed versions."""
    global _installed_versions
    if _installed_versions:
        return _installed_versions
    try:
        result = subprocess.run(
            ['solc-select', 'versions'],
            capture_output=True, text=True, timeout=10,
        )
        for line in result.stdout.strip().split('\n'):
            line = line.strip()
            ver = re.match(r'(0\.\d+\.\d+)', line)
            if ver:
                _installed_versions.add(ver.group(1))
    except Exception:
        pass
    return _installed_versions


def install_solc_version(version):
    """Install a solc version via solc-select."""
    try:
        subprocess.run(
            ['solc-select', 'install', version],
            capture_output=True, text=True, timeout=120,
        )
        _installed_versions.add(version)
        return True
    except Exception:
        return False


def select_solc_version(version):
    """Switch active solc version."""
    global _current_solc_version
    if _current_solc_version == version:
        return True
    try:
        subprocess.run(
            ['solc-select', 'use', version],
            capture_output=True, text=True, timeout=10,
        )
        _current_solc_version = version
        return True
    except Exception:
        return False


def detect_solc_version(code):
    """Extract the required solc version from pragma statement."""
    match = _PRAGMA_RE.search(code)
    if not match:
        return None
    return match.group(1)


def find_best_installed_version(target_version):
    """Find the best matching installed solc version for a target."""
    installed = get_installed_solc_versions()
    if not installed:
        return None

    if target_version in installed:
        return target_version

    target_parts = target_version.split('.')
    target_minor = int(target_parts[1])
    target_patch = int(target_parts[2])

    candidates = []
    for v in installed:
        parts = v.split('.')
        minor = int(parts[1])
        patch = int(parts[2])
        if minor == target_minor and patch >= target_patch:
            candidates.append((minor, patch, v))
        elif minor == target_minor:
            candidates.append((minor, patch, v))

    if candidates:
        candidates.sort(key=lambda x: (x[0], x[1]))
        return candidates[-1][2]

    return None


def ensure_solc_for_contract(code):
    """Detect pragma, install if needed, switch solc. Returns version or None."""
    target = detect_solc_version(code)
    if not target:
        return None

    best = find_best_installed_version(target)

    if best is None:
        if install_solc_version(target):
            best = target
        else:
            parts = target.split('.')
            minor = parts[1]
            fallback = f"0.{minor}.0"
            if install_solc_version(fallback):
                best = fallback
            else:
                return None

    if select_solc_version(best):
        return best
    return None


def run_slither_on_contract(code, timeout=60):
    """
    Run Slither on a single contract. Auto-detects and switches solc version.
    Returns list of detector names that fired, or None on failure.
    """
    solc_ver = ensure_solc_for_contract(code)
    if solc_ver is None:
        return None

    tmp = None
    try:
        tmp = tempfile.NamedTemporaryFile(
            suffix='.sol', mode='w', encoding='utf-8', delete=False,
        )
        tmp.write(code)
        tmp.close()

        result = subprocess.run(
            ['slither', tmp.name, '--json', '-'],
            capture_output=True, text=True, timeout=timeout,
        )

        output = result.stdout
        if not output:
            output = result.stderr

        if output:
            try:
                data = json.loads(output)
            except json.JSONDecodeError:
                for line in output.split('\n'):
                    line = line.strip()
                    if line.startswith('{'):
                        try:
                            data = json.loads(line)
                            break
                        except json.JSONDecodeError:
                            continue
                else:
                    return None

            detectors = []
            results_section = data.get('results', data) if isinstance(data, dict) else {}
            if isinstance(results_section, dict):
                for d in results_section.get('detectors', []):
                    detectors.append(d.get('check', 'unknown'))
            return detectors

        return None

    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return None
    finally:
        if tmp and os.path.exists(tmp.name):
            try:
                os.unlink(tmp.name)
            except OSError:
                pass


# Slither detectors that indicate real vulnerabilities (not informational)
HIGH_IMPACT_DETECTORS = {
    'reentrancy-eth', 'reentrancy-no-eth', 'reentrancy-benign',
    'unprotected-upgrade', 'arbitrary-send-eth', 'arbitrary-send-erc20',
    'controlled-delegatecall', 'selfdestruct', 'suicidal',
    'unchecked-transfer', 'unchecked-lowlevel', 'unchecked-send',
    'tx-origin', 'uninitialized-state', 'uninitialized-local',
    'locked-ether', 'incorrect-equality',
    'shadowing-state', 'controlled-array-length',
}

MEDIUM_IMPACT_DETECTORS = {
    'divide-before-multiply', 'reentrancy-events',
    'uninitialized-storage', 'weak-prng',
    'missing-zero-check', 'calls-loop',
}


def slither_verdict(detectors, mode='high'):
    """Determine vulnerable/clean from Slither detector list."""
    if detectors is None:
        return None  # analysis failed

    if mode == 'high':
        relevant = HIGH_IMPACT_DETECTORS
    elif mode == 'high+medium':
        relevant = HIGH_IMPACT_DETECTORS | MEDIUM_IMPACT_DETECTORS
    else:
        relevant = set(detectors)  # any detector = vulnerable

    found = set(detectors) & relevant
    return 1 if found else 0


def main():
    parser = argparse.ArgumentParser(description="Slither Baseline Comparison")
    parser.add_argument('--samples', type=int, default=10000)
    parser.add_argument('--csv', type=str,
                        default='contracts/train/malicious/train_smartbugs_wild.csv')
    parser.add_argument('--parquet', type=str,
                        default='contracts/train/benign')
    parser.add_argument('--timeout', type=int, default=30,
                        help='Slither timeout per contract (seconds)')
    parser.add_argument('--quick', action='store_true',
                        help='Only run on first 100 test contracts')
    args = parser.parse_args()

    print("=" * 70)
    print("  SLITHER BASELINE COMPARISON")
    print("=" * 70)

    # Check Slither is installed
    try:
        result = subprocess.run(
            ['slither', '--version'], capture_output=True, text=True, timeout=10
        )
        slither_ver = result.stdout.strip() or result.stderr.strip()
        print(f"  Slither version: {slither_ver}")
    except FileNotFoundError:
        print("  ERROR: slither-analyzer not installed!")
        print("  Install: pip install slither-analyzer solc-select")
        return

    # Check solc-select is installed
    try:
        subprocess.run(['solc-select', 'versions'], capture_output=True, timeout=10)
    except FileNotFoundError:
        print("  ERROR: solc-select not installed!")
        print("  Install: pip install solc-select")
        return

    installed = get_installed_solc_versions()
    print(f"  Installed solc versions: {len(installed)}")
    if installed:
        print(f"    {', '.join(sorted(installed)[:10])}{'...' if len(installed) > 10 else ''}")

    # Load test split
    test_df = load_test_split(args.csv, args.parquet, args.samples)

    if args.quick:
        test_df = test_df.head(100)
        print(f"\n  Quick mode: testing on {len(test_df)} contracts only")

    # Pre-scan pragma versions to show what we'll need
    col = 'source_code'
    if col not in test_df.columns:
        for c in test_df.columns:
            if 'source' in c.lower() or 'code' in c.lower():
                col = c
                break

    pragma_counts = Counter()
    for _, row in test_df.iterrows():
        code = row[col]
        if pd.isna(code) or not isinstance(code, str):
            pragma_counts['NO_CODE'] += 1
            continue
        ver = detect_solc_version(code)
        if ver:
            major_minor = '.'.join(ver.split('.')[:2])
            pragma_counts[major_minor] += 1
        else:
            pragma_counts['NO_PRAGMA'] += 1

    print(f"\n  Pragma version distribution in test set:")
    for ver, count in pragma_counts.most_common():
        print(f"    {ver}: {count} contracts")

    # Run Slither on each test contract
    print(f"\n  Running Slither on {len(test_df)} contracts...")
    print(f"  Timeout: {args.timeout}s per contract")
    print(f"  Will auto-install missing solc versions via solc-select\n")

    ground_truth = []
    slither_preds_high = []
    slither_preds_any = []
    n_failed = 0
    n_success = 0
    n_no_pragma = 0
    n_solc_fail = 0
    n_timeout = 0
    all_detectors_found = []
    version_success = Counter()
    version_fail = Counter()

    t0 = time.perf_counter()

    for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Slither"):
        code = row[col]
        label = int(row['label'])

        if pd.isna(code) or not isinstance(code, str) or len(code) < 50:
            n_failed += 1
            continue

        ver = detect_solc_version(code)
        if not ver:
            n_no_pragma += 1
            n_failed += 1
            continue

        detectors = run_slither_on_contract(code, timeout=args.timeout)

        if detectors is None:
            n_failed += 1
            major_minor = '.'.join(ver.split('.')[:2])
            version_fail[major_minor] += 1
            continue

        n_success += 1
        major_minor = '.'.join(ver.split('.')[:2])
        version_success[major_minor] += 1
        ground_truth.append(label)

        pred_high = slither_verdict(detectors, mode='high')
        pred_any = slither_verdict(detectors, mode='any')

        slither_preds_high.append(pred_high)
        slither_preds_any.append(pred_any)

        if detectors:
            all_detectors_found.extend(detectors)

    elapsed = time.perf_counter() - t0

    print(f"\n  Completed in {elapsed:.0f}s ({elapsed/max(n_success,1):.1f}s/contract)")
    print(f"  Success: {n_success}/{len(test_df)} ({n_success/len(test_df)*100:.1f}%)")
    print(f"  Failed: {n_failed} (no pragma: {n_no_pragma})")
    if version_success:
        print(f"\n  Success by solc version:")
        for v, c in version_success.most_common():
            print(f"    {v}: {c} OK, {version_fail.get(v,0)} failed")

    if n_success < 10:
        print("  Too few successful analyses. Check solc version.")
        return

    gt = np.array(ground_truth)
    pred_h = np.array(slither_preds_high)
    pred_a = np.array(slither_preds_any)

    print(f"\n{'='*70}")
    print(f"  RESULTS ({n_success} contracts analyzed)")
    print(f"{'='*70}")

    for name, preds in [
        ("Slither (high-impact only)", pred_h),
        ("Slither (any detector)", pred_a),
    ]:
        acc = accuracy_score(gt, preds)
        prec = precision_score(gt, preds, zero_division=0)
        rec = recall_score(gt, preds, zero_division=0)
        f1 = f1_score(gt, preds, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(gt, preds).ravel()

        print(f"\n  {name}:")
        print(f"    Accuracy:  {acc:.3f}")
        print(f"    Precision: {prec:.3f}")
        print(f"    Recall:    {rec:.3f}")
        print(f"    F1 Score:  {f1:.3f}")
        print(f"    Confusion: TN={tn} FP={fp} FN={fn} TP={tp}")

    print(f"\n  AttackPathGNN (for reference):")
    print(f"    Accuracy:  0.941")
    print(f"    Precision: 0.943")
    print(f"    Recall:    0.941")
    print(f"    F1 Score:  0.941")
    print(f"    Confusion: TN=1701 FP=172 FN=48 TP=1825")

    # Top detectors found
    if all_detectors_found:
        from collections import Counter
        top = Counter(all_detectors_found).most_common(15)
        print(f"\n  Top Slither detectors found:")
        for det, count in top:
            print(f"    {det}: {count}")

    # Save results
    results = {
        'n_tested': n_success,
        'n_failed': n_failed,
        'slither_high_f1': float(f1_score(gt, pred_h, zero_division=0)),
        'slither_any_f1': float(f1_score(gt, pred_a, zero_division=0)),
        'attackpathgnn_f1': 0.941,
    }
    with open('slither_baseline_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: slither_baseline_results.json")


if __name__ == "__main__":
    main()
