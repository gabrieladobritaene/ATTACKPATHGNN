"""
Static-analyser baselines on SmartBugs Curated (Slither + Mythril)
====================================================================
Produces the missing "Slither" and "Mythril" columns of Table 7
in a reproducible way.

Slither: runs natively, autodetecting pragma per contract and switching
         solc via solc-select.
Mythril: runs via the official `mythril/myth` Docker image so we do not
         have to fight Windows-side install of Mythril's native deps.

Detection semantics (strict, per DASP10 category):
    A contract labelled with DASP10 category C is "detected" by a tool
    iff that tool reports at least one finding whose detector / SWC ID
    is in the curated mapping for C (see SLITHER_CAT_MAP / MYTHRIL_CAT_MAP).
    This matches how Durieux et al. (2020) and SmartBugs 2.0 evaluate per
    category; it is stricter than "any high/medium finding = vulnerable".

Output is a single JSON with full provenance: dataset commit, Slither
version, Mythril image digest, per-contract records, per-category counts
(detected / failed / total) and aggregate rates (strict% and succ%).

Usage:
    python eval_static_baselines.py
    python eval_static_baselines.py --run-slither --no-mythril
    python eval_static_baselines.py --smoke 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# DASP10 mapping (must match eval_smartbugs_curated.py)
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
# Strict detector -> DASP10 mapping
# ---------------------------------------------------------------------------
SLITHER_CAT_MAP = {
    "Reentrancy": {
        "reentrancy-eth", "reentrancy-no-eth", "reentrancy-benign",
        "reentrancy-events", "reentrancy-unlimited-gas",
    },
    "Access Control": {
        "arbitrary-send-eth", "arbitrary-send-erc20", "arbitrary-send",
        "arbitrary-send-erc20-permit", "suicidal", "selfdestruct",
        "controlled-delegatecall", "delegatecall-loop",
        "unprotected-upgrade", "tx-origin", "missing-zero-check",
        "shadowing-state", "uninitialized-state", "uninitialized-local",
        "uninitialized-storage", "locked-ether",
        "controlled-array-length", "incorrect-modifier",
        "incorrect-using-for", "void-cst",
    },
    "Arithmetic": {
        "divide-before-multiply", "incorrect-equality",
        "incorrect-exp", "tautology",
    },
    "Unchecked Return": {
        "unchecked-transfer", "unchecked-lowlevel", "unchecked-send",
        "return-bomb",
    },
    "DoS": {
        "calls-loop",
    },
    "Bad Randomness": {
        "weak-prng",
    },
    "Front-Running": set(),
    "Time Manipulation": {
        "timestamp", "block-timestamp",
    },
    "Short Address": set(),
    "Other": {
        "assembly", "deprecated-standards", "low-level-calls",
        "naming-convention", "pragma", "solc-version",
        "function-init-state", "boolean-cst", "boolean-equal",
        "redundant-statements",
    },
}

MYTHRIL_CAT_MAP = {
    "Reentrancy":        {"107", "SWC-107"},
    "Arithmetic":        {"101", "SWC-101"},
    "Unchecked Return":  {"104", "SWC-104"},
    "Access Control": {
        "105", "SWC-105", "106", "SWC-106", "108", "SWC-108",
        "112", "SWC-112", "115", "SWC-115", "119", "SWC-119",
        "124", "SWC-124",
    },
    "DoS":               {"113", "SWC-113", "128", "SWC-128"},
    "Front-Running":     {"114", "SWC-114"},
    "Time Manipulation": {"116", "SWC-116"},
    "Bad Randomness":    {"120", "SWC-120"},
    "Short Address":     {"129", "SWC-129"},
    "Other":             {"110", "SWC-110", "131", "SWC-131", "132", "SWC-132"},
}

# ---------------------------------------------------------------------------
# Solidity pragma autodetection (shared with slither_baseline.py)
# ---------------------------------------------------------------------------
_PRAGMA_RE = re.compile(r"pragma\s+solidity\s*[\^~>=<]*\s*(0\.\d+\.\d+)", re.I)
_installed_versions: set[str] = set()
_current_solc_version: str | None = None


def get_installed_solc_versions() -> set[str]:
    global _installed_versions
    if _installed_versions:
        return _installed_versions
    try:
        r = subprocess.run(
            ["solc-select", "versions"], capture_output=True, text=True, timeout=10
        )
        for line in r.stdout.strip().split("\n"):
            m = re.match(r"(0\.\d+\.\d+)", line.strip())
            if m:
                _installed_versions.add(m.group(1))
    except Exception:
        pass
    return _installed_versions


def detect_pragma(code: str) -> str | None:
    m = _PRAGMA_RE.search(code)
    return m.group(1) if m else None


def find_best_installed_version(target: str) -> str | None:
    installed = get_installed_solc_versions()
    if not installed:
        return None
    if target in installed:
        return target
    tm, tp = int(target.split(".")[1]), int(target.split(".")[2])
    cands = []
    for v in installed:
        m, p = int(v.split(".")[1]), int(v.split(".")[2])
        if m == tm:
            cands.append((m, p, v))
    if cands:
        cands.sort()
        return cands[-1][2]
    return None


def ensure_solc(code: str) -> str | None:
    global _current_solc_version
    target = detect_pragma(code)
    if not target:
        return None
    best = find_best_installed_version(target)
    if best is None:
        return None
    if _current_solc_version == best:
        return best
    try:
        subprocess.run(
            ["solc-select", "use", best],
            capture_output=True, text=True, timeout=10,
        )
        _current_solc_version = best
        return best
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Slither runner
# ---------------------------------------------------------------------------
def run_slither(sol_path: Path, code: str, timeout: int = 60) -> tuple[list[str], str | None]:
    """Returns (detector_names_fired, error_or_None)."""
    solc_ver = ensure_solc(code)
    if solc_ver is None:
        return [], "no_solc_for_pragma"
    try:
        r = subprocess.run(
            ["slither", str(sol_path), "--json", "-"],
            capture_output=True, text=True, timeout=timeout,
        )
        out = r.stdout or r.stderr or ""
        if not out.strip():
            return [], "empty_output"
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            for line in out.split("\n"):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        data = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            else:
                return [], "json_decode_error"
        results = data.get("results", {}) if isinstance(data, dict) else {}
        dets = []
        if isinstance(results, dict):
            for d in results.get("detectors", []):
                dets.append(d.get("check", "unknown"))
        return dets, None
    except subprocess.TimeoutExpired:
        return [], "timeout"
    except Exception as e:
        return [], f"exception:{type(e).__name__}"


# ---------------------------------------------------------------------------
# Mythril runner (Docker)
# ---------------------------------------------------------------------------
MYTHRIL_IMAGE = "mythril/myth:latest"
MYTHRIL_SVM_VOLUME = "svm_cache"  # persistent volume so we don't re-download solc per contract


def ensure_mythril_svm_volume() -> None:
    """Idempotent: create the named volume that caches solc binaries inside the container."""
    try:
        subprocess.run(
            ["docker", "volume", "create", MYTHRIL_SVM_VOLUME],
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        pass


def get_mythril_image_digest() -> str:
    try:
        r = subprocess.run(
            ["docker", "inspect", "--format", "{{index .RepoDigests 0}}", MYTHRIL_IMAGE],
            capture_output=True, text=True, timeout=10,
        )
        return (r.stdout.strip() or "unknown").split("@")[-1]
    except Exception:
        return "unknown"


def get_mythril_version() -> str:
    try:
        r = subprocess.run(
            ["docker", "run", "--rm", MYTHRIL_IMAGE, "version"],
            capture_output=True, text=True, timeout=30,
        )
        return (r.stdout + r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr) else "unknown"
    except Exception:
        return "unknown"


def run_mythril(sol_path: Path, code: str, exec_timeout: int = 60,
                wall_timeout: int = 240) -> tuple[list[str], str | None]:
    """Returns (swc_ids_fired, error_or_None).

    Mounts the contract's parent directory at /work and analyses the file
    inside the official mythril/myth container. The container ships svm
    (Solidity Version Manager) but no preinstalled solc beyond the default
    0.8.19, so we override the entrypoint, install the pragma-matching solc
    via `svm install`, then run `myth analyze`. svm's binary cache is mounted
    from a persistent Docker named volume so each version is downloaded only
    once across the whole run.
    """
    abs_dir = str(sol_path.parent.resolve())
    fname = sol_path.name
    pragma = detect_pragma(code) or ""
    if not pragma:
        return [], "no_pragma"
    # `svm install` is idempotent and a no-op if already cached in /root/.svm
    inner = (
        f"svm install {pragma} >/dev/null 2>&1 && "
        f"svm use {pragma} >/dev/null 2>&1 && "
        f"myth analyze /work/{fname} -o json --execution-timeout {exec_timeout}"
    )
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{abs_dir}:/work",
        "-v", f"{MYTHRIL_SVM_VOLUME}:/root/.svm",
        "-w", "/work",
        "--entrypoint", "sh",
        MYTHRIL_IMAGE,
        "-c", inner,
    ]
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, timeout=wall_timeout,
        )
        out = (r.stdout or "").strip()
        if not out:
            err = (r.stderr or "").strip()[:200]
            return [], f"empty_output:{err}" if err else "empty_output"
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            # myth -o json normally emits a single JSON line; if not, take last {...}
            last_brace = out.rfind("{")
            if last_brace < 0:
                return [], "json_decode_error"
            try:
                data = json.loads(out[last_brace:])
            except json.JSONDecodeError:
                return [], "json_decode_error"
        if not isinstance(data, dict):
            return [], "unexpected_format"
        if data.get("success") is False:
            err_msg = (data.get("error") or "")[:200]
            return [], f"myth_fail:{err_msg}"
        issues = data.get("issues", []) or []
        swcs = []
        for it in issues:
            sid = it.get("swc-id") or it.get("swcID") or it.get("swc_id") or ""
            if sid:
                swcs.append(str(sid).replace("SWC-", ""))
        return swcs, None
    except subprocess.TimeoutExpired:
        return [], "wall_timeout"
    except Exception as e:
        return [], f"exception:{type(e).__name__}"


# ---------------------------------------------------------------------------
# Dataset loader (matches eval_smartbugs_curated.py)
# ---------------------------------------------------------------------------
def load_curated(dataset_dir: Path) -> list[dict]:
    contracts = []
    data_root = None
    for d in [dataset_dir / "dataset", dataset_dir / "contracts", dataset_dir]:
        if d.exists():
            subs = [x for x in d.iterdir() if x.is_dir() and not x.name.startswith(".")]
            if subs:
                data_root = d
                break
    if data_root is None:
        print(f"ERROR: no contract dirs under {dataset_dir}")
        sys.exit(1)
    for vuln_dir in sorted(data_root.iterdir()):
        if not vuln_dir.is_dir() or vuln_dir.name.startswith("."):
            continue
        raw = vuln_dir.name.lower().strip()
        vtype = VULN_TYPE_MAP.get(raw, raw.replace("_", " ").title())
        sols = list(vuln_dir.glob("*.sol")) or list(vuln_dir.rglob("*.sol"))
        for sol in sorted(sols):
            try:
                code = sol.read_text(encoding="utf-8", errors="ignore")
                if len(code) < 30:
                    continue
                contracts.append({
                    "name": sol.stem, "path": sol, "code": code,
                    "vuln_type": vtype, "vuln_type_raw": raw,
                })
            except Exception:
                continue
    contracts.sort(key=lambda c: (c["vuln_type"], str(c["path"])))
    return contracts


def get_dataset_commit(dataset_dir: Path) -> str:
    try:
        r = subprocess.check_output(
            ["git", "-C", str(dataset_dir), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, timeout=5,
        )
        return r.decode().strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def aggregate(records: list[dict], tool_key: str, cat_map: dict[str, set[str]]) -> dict:
    """For each DASP10 category build {total, detected, failed, succ_total}."""
    cats: dict[str, dict] = {}
    for r in records:
        vt = r["vuln_type"]
        b = cats.setdefault(vt, {"total": 0, "detected": 0, "failed": 0})
        b["total"] += 1
        err = r.get(f"{tool_key}_err")
        fired = r.get(f"{tool_key}_fired", []) or []
        relevant = cat_map.get(vt, set())
        if err is not None and err != "":
            b["failed"] += 1
        else:
            if relevant and any(f in relevant for f in fired):
                b["detected"] += 1
    for vt, b in cats.items():
        b["strict_pct"] = round(100 * b["detected"] / max(b["total"], 1), 1)
        denom = max(b["total"] - b["failed"], 1)
        b["succ_pct"] = round(100 * b["detected"] / denom, 1)
    return cats


def print_table(name: str, cats: dict):
    print(f"\n=== {name} ===")
    print(f"  {'Category':<22}{'n':>4}{'det':>5}{'fail':>6}{'strict%':>9}{'succ%':>9}")
    print("  " + "-" * 55)
    total_n = total_d = total_f = 0
    for vt in sorted(cats.keys()):
        b = cats[vt]
        print(f"  {vt:<22}{b['total']:>4}{b['detected']:>5}{b['failed']:>6}"
              f"{b['strict_pct']:>9.1f}{b['succ_pct']:>9.1f}")
        total_n += b["total"]; total_d += b["detected"]; total_f += b["failed"]
    print("  " + "-" * 55)
    strict = round(100 * total_d / max(total_n, 1), 1)
    succ = round(100 * total_d / max(total_n - total_f, 1), 1)
    print(f"  {'OVERALL':<22}{total_n:>4}{total_d:>5}{total_f:>6}{strict:>9.1f}{succ:>9.1f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=str, default=None)
    p.add_argument("--out", type=str, default="static_baselines_results.json")
    p.add_argument("--slither/--no-slither", dest="slither",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mythril/--no-mythril", dest="mythril",
                   action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--smoke", type=int, default=0,
                   help="Run on first N contracts only (for smoke test).")
    p.add_argument("--slither-timeout", type=int, default=60)
    p.add_argument("--mythril-exec-timeout", type=int, default=60)
    p.add_argument("--mythril-wall-timeout", type=int, default=180)
    args = p.parse_args()

    here = Path(__file__).parent.resolve()
    dataset_dir = Path(args.dataset_dir) if args.dataset_dir else here / "smartbugs-curated"
    if not dataset_dir.exists():
        print(f"ERROR: dataset dir not found: {dataset_dir}")
        sys.exit(1)

    print("=" * 70)
    print("  STATIC BASELINES on SmartBugs Curated")
    print("=" * 70)
    contracts = load_curated(dataset_dir)
    print(f"  Loaded {len(contracts)} contracts from {dataset_dir}")
    type_counts = Counter(c["vuln_type"] for c in contracts)
    for vt, n in sorted(type_counts.items()):
        print(f"    {vt:<22}: {n}")

    if args.smoke:
        # Take a representative sample: at most `args.smoke` per category
        per_cat: dict[str, int] = defaultdict(int)
        sampled = []
        for c in contracts:
            if per_cat[c["vuln_type"]] < args.smoke:
                sampled.append(c)
                per_cat[c["vuln_type"]] += 1
        contracts = sampled
        print(f"\n  SMOKE MODE: testing on {len(contracts)} contracts "
              f"(<= {args.smoke} per category)")

    # ---- Provenance ----
    provenance = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_dir": str(dataset_dir),
        "dataset_commit": get_dataset_commit(dataset_dir),
        "slither_version": None,
        "mythril_image": MYTHRIL_IMAGE,
        "mythril_image_digest": None,
        "mythril_version": None,
        "slither_cat_map": {k: sorted(v) for k, v in SLITHER_CAT_MAP.items()},
        "mythril_cat_map": {k: sorted(v) for k, v in MYTHRIL_CAT_MAP.items()},
        "slither_timeout_s": args.slither_timeout,
        "mythril_exec_timeout_s": args.mythril_exec_timeout,
        "mythril_wall_timeout_s": args.mythril_wall_timeout,
    }
    if args.slither:
        try:
            r = subprocess.run(["slither", "--version"], capture_output=True, text=True, timeout=10)
            provenance["slither_version"] = (r.stdout or r.stderr).strip()
        except Exception:
            provenance["slither_version"] = "unknown"
    if args.mythril:
        ensure_mythril_svm_volume()
        provenance["mythril_image_digest"] = get_mythril_image_digest()
        provenance["mythril_version"] = get_mythril_version()
        provenance["mythril_svm_volume"] = MYTHRIL_SVM_VOLUME

    print(f"\n  Slither: {provenance['slither_version']}")
    print(f"  Mythril: {provenance['mythril_version']}  ({provenance['mythril_image_digest']})")

    # ---- Run ----
    records = []
    t_start = time.time()
    slither_time = 0.0
    mythril_time = 0.0
    for c in tqdm(contracts, desc="contracts", file=sys.stdout):
        rec = {
            "name": c["name"], "path": str(c["path"]),
            "vuln_type": c["vuln_type"], "vuln_type_raw": c["vuln_type_raw"],
        }
        if args.slither:
            t0 = time.time()
            dets, err = run_slither(c["path"], c["code"], timeout=args.slither_timeout)
            slither_time += time.time() - t0
            rec["slither_fired"] = dets
            rec["slither_err"] = err
        if args.mythril:
            t0 = time.time()
            swcs, err = run_mythril(c["path"], c["code"],
                                    exec_timeout=args.mythril_exec_timeout,
                                    wall_timeout=args.mythril_wall_timeout)
            mythril_time += time.time() - t0
            rec["mythril_fired"] = swcs
            rec["mythril_err"] = err
        records.append(rec)

    total_time = time.time() - t_start

    # ---- Aggregate ----
    slither_cats = aggregate(records, "slither", SLITHER_CAT_MAP) if args.slither else {}
    mythril_cats = aggregate(records, "mythril", MYTHRIL_CAT_MAP) if args.mythril else {}

    if args.slither:
        print_table("Slither", slither_cats)
    if args.mythril:
        print_table("Mythril", mythril_cats)

    print(f"\n  Total wall time: {total_time:.0f}s "
          f"(slither: {slither_time:.0f}s, mythril: {mythril_time:.0f}s)")

    # ---- Save ----
    output = {
        "provenance": provenance,
        "n_contracts": len(records),
        "wall_time_s": round(total_time, 1),
        "slither_time_s": round(slither_time, 1),
        "mythril_time_s": round(mythril_time, 1),
        "slither_per_category": slither_cats,
        "mythril_per_category": mythril_cats,
        "records": [
            {k: (str(v) if isinstance(v, Path) else v) for k, v in r.items()}
            for r in records
        ],
    }
    out_path = here / args.out
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n  Wrote: {out_path}")


if __name__ == "__main__":
    main()
