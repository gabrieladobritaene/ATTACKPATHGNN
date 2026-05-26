"""
CHAINTRIX Automated EVMbench Benchmark Runner
==============================================
Runs the full CHAINTRIX analysis pipeline on all EVMbench contests,
compares findings with ground truth, and produces detection metrics.

Usage:
    python run_benchmark.py                     # Run all un-tested contests
    python run_benchmark.py --all               # Re-run everything
    python run_benchmark.py --contest feeamm    # Run specific contest
    python run_benchmark.py --flatten-only       # Only flatten, don't analyze
    python run_benchmark.py --metrics-only       # Only compute metrics from existing results
    python run_benchmark.py --skip-peer-review   # Skip peer review (faster)

Prerequisites:
    1. Model service running at localhost:8001 (GNN inference)
    2. ANTHROPIC_API_KEY set in .env or environment
    3. Backend dependencies installed
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

EVMBENCH_DIR = Path(__file__).parent
BACKEND_DIR = Path(
    r"c:\Users\gabri\Desktop\pachete software\aplicatii 1091"
    r"\Proiect-Pachete-Software\pythonProject\chiantrix\backend"
)
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(EVMBENCH_DIR / "benchmark.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("benchmark")


def load_answer_keys() -> dict:
    with open(EVMBENCH_DIR / "answer_keys.json", encoding="utf-8") as f:
        return json.load(f)


def flatten_contest(contest: dict) -> str | None:
    """Flatten a contest project into a single .sol file. Returns path or None."""
    from app.services.flattener import flatten_solidity, FlattenError

    cfg = contest.get("flatten_config")
    if not cfg:
        log.warning("No flatten_config for %s, skipping", contest["id"])
        return None

    project_dir = EVMBENCH_DIR / cfg["project_dir"]
    if not project_dir.exists():
        log.error("Project dir not found: %s", project_dir)
        return None

    src_dirs = cfg.get("src_dirs", ["src", "contracts"])
    entry = cfg.get("entry_point")
    scope = cfg.get("scope")

    buf = io.BytesIO()
    file_count = 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for src_dir_name in src_dirs:
            src_dir = project_dir / src_dir_name
            if not src_dir.exists():
                log.warning("Source dir missing: %s", src_dir)
                continue
            for sol_file in src_dir.rglob("*.sol"):
                rel = sol_file.relative_to(project_dir)
                rel_str = str(rel).replace("\\", "/")

                if scope and not any(rel_str.endswith(s.replace("\\", "/")) or s.replace("\\", "/") in rel_str for s in scope):
                    continue

                skip_dirs = {"test", "tests", "mock", "mocks", "lib", "node_modules"}
                if any(part.lower() in skip_dirs for part in rel.parts):
                    continue

                try:
                    content = sol_file.read_text(encoding="utf-8", errors="replace")
                    zf.writestr(rel_str, content)
                    file_count += 1
                except Exception as e:
                    log.warning("Could not read %s: %s", sol_file, e)

    if file_count == 0:
        log.error("No .sol files found in scope for %s", contest["id"])
        return None

    log.info("Zipped %d files for %s", file_count, contest["id"])

    try:
        source, entry_name = flatten_solidity(buf.getvalue(), entry_point=entry)
    except FlattenError as e:
        log.error("Flatten failed for %s: %s", contest["id"], e)
        return None

    out_name = f"{contest['name'].replace(' ', '_').replace('+', '_')}_flat.sol"
    out_path = EVMBENCH_DIR / out_name
    out_path.write_text(source, encoding="utf-8")

    log.info(
        "Flattened %s → %s (%d chars, %d lines, entry: %s)",
        contest["id"], out_name, len(source), source.count("\n"), entry_name,
    )
    return out_name


async def run_pipeline(source_code: str, filename: str, skip_peer_review: bool = False) -> dict:
    """Run the full CHAINTRIX analysis pipeline (GNN + deterministic + Claude + peer review)."""
    import functools
    from app.services.model_client import run_model_analysis
    from app.services.claude_service import generate_claude_report
    from app.services.signal_merger import merge_signals
    from app.routes.contracts import _run_local_analysis_sync

    log.info("  [GNN] Starting model analysis...")
    t0 = time.time()

    gnn_result, local_result = await asyncio.gather(
        run_model_analysis(source_code),
        asyncio.get_event_loop().run_in_executor(
            None, functools.partial(_run_local_analysis_sync, source_code)
        ),
    )
    t_engines = time.time() - t0
    log.info("  [GNN+DET] Complete in %.1fs", t_engines)

    merged_signals = merge_signals(
        local_result["itpc"],
        local_result["cir"],
        local_result.get("ccpti", {"findings": [], "stats": {}}),
        local_result["slither_builtin"],
        local_result["custom_detectors"],
        bpm_result=local_result.get("bpm", {"violations": [], "stats": {}}),
        ira_result=local_result.get("ira", {"questions": [], "stats": {}}),
    )

    log.info("  [CLAUDE] Starting report generation...")
    t1 = time.time()
    claude_result = await generate_claude_report(
        source_code, filename, gnn_result,
        deterministic_signals=merged_signals,
    )
    t_claude = time.time() - t1
    log.info("  [CLAUDE] Complete in %.1fs", t_claude)

    peer_review = None
    if not skip_peer_review:
        try:
            from app.services.report_reviewer import review_report
            log.info("  [PEER] Starting peer review...")
            t2 = time.time()
            peer_review = await review_report(source_code, filename, claude_result)
            t_peer = time.time() - t2
            log.info("  [PEER] Complete in %.1fs", t_peer)
        except Exception as e:
            log.warning("  [PEER] Failed (non-fatal): %s", e)

    return {
        "gnn_result": gnn_result,
        "deterministic": {
            "itpc": local_result["itpc"],
            "cir": local_result["cir"],
            "ccpti": local_result.get("ccpti", {}),
            "slither_builtin": local_result["slither_builtin"],
            "custom_detectors": local_result["custom_detectors"],
            "bpm": local_result.get("bpm", {}),
            "ira": local_result.get("ira", {}),
            "merged_signals": merged_signals,
        },
        "claude_result": claude_result,
        "peer_review": peer_review,
        "timing": {
            "engines_sec": round(t_engines, 1),
            "claude_sec": round(t_claude, 1),
            "total_sec": round(time.time() - t0, 1),
        },
    }


def extract_findings(pipeline_result: dict) -> list[dict]:
    """Extract confirmed findings from the Claude analysis result.

    Claude output format uses 'section_3_findings' as the primary findings key,
    with each finding having: id, title, severity, category, description, etc.
    """
    claude = pipeline_result.get("claude_result", {})
    findings = []

    for key in ["section_3_findings", "confirmed_findings", "findings"]:
        items = claude.get(key, [])
        if isinstance(items, list):
            for f in items:
                findings.append({
                    "id": f.get("id", f.get("finding_id", "?")),
                    "severity": f.get("severity", "UNKNOWN").upper(),
                    "title": f.get("title", f.get("description", "?")),
                    "category": f.get("category", "unknown"),
                    "description": f.get("description", ""),
                    "affected_functions": f.get("affected_functions", []),
                    "assumption_violated": f.get("assumption_violated", ""),
                    "attack_scenario": f.get("attack_scenario", ""),
                })
            if findings:
                break

    section_2 = claude.get("section_2_analysis", [])
    if isinstance(section_2, list):
        for item in section_2:
            verdict = item.get("verdict", "").upper()
            if "CONFIRMED" in verdict or "DESIGN_CONCERN" in verdict:
                already_in_s3 = any(
                    item.get("pair", [""])[0] in (f.get("affected_functions") or [])
                    for f in findings
                )
                if not already_in_s3:
                    findings.append({
                        "id": f"S2-{verdict[:4]}",
                        "severity": "MEDIUM" if "DESIGN" in verdict else "HIGH",
                        "title": item.get("code_behavior", "")[:100],
                        "category": "design_concern" if "DESIGN" in verdict else "confirmed",
                        "description": item.get("economic_impact", ""),
                        "affected_functions": item.get("pair", []),
                    })

    return findings


def _extract_key_terms(text: str) -> set[str]:
    """Extract meaningful terms from a vulnerability description, removing stopwords."""
    stopwords = {
        "a", "an", "the", "in", "of", "to", "for", "is", "are", "was", "by",
        "with", "from", "on", "at", "and", "or", "not", "can", "when", "via",
        "due", "any", "all", "be", "as", "this", "that", "if", "no", "but",
    }
    words = set()
    for w in text.lower().replace("_", " ").replace("-", " ").split():
        w = w.strip("()[]{}.,;:'\"")
        if len(w) > 2 and w not in stopwords:
            words.add(w)
    return words


def match_findings(chx_findings: list[dict], gt_findings: list[dict]) -> list[dict]:
    """Match CHAINTRIX findings against ground truth using multi-signal scoring."""
    results = []

    for gt in gt_findings:
        if gt.get("out_of_scope"):
            results.append({
                "gt_id": gt["id"],
                "gt_title": gt["title"],
                "gt_severity": gt["severity"],
                "gt_category": gt["category"],
                "match": "OUT_OF_SCOPE",
                "score": None,
                "chx_finding": None,
            })
            continue

        best_match = None
        best_score = 0.0

        gt_terms = _extract_key_terms(gt["title"])
        gt_cat = gt.get("category", "").lower().replace("_", " ")
        gt_contract = gt.get("contract", "").lower()
        gt_cat_terms = set(gt_cat.split())

        for chx in chx_findings:
            chx_text = " ".join([
                chx.get("title", ""),
                chx.get("description", ""),
                chx.get("assumption_violated", ""),
                chx.get("attack_scenario", ""),
                " ".join(chx.get("affected_functions", [])),
            ])
            chx_terms = _extract_key_terms(chx_text)

            term_overlap = len(gt_terms & chx_terms) / max(len(gt_terms), 1)

            cat_score = 0.0
            chx_cat = chx.get("category", "").lower().replace("_", " ")
            if gt_cat and (gt_cat in chx_cat or chx_cat in gt_cat):
                cat_score = 0.25
            elif gt_cat_terms & _extract_key_terms(chx_cat):
                cat_score = 0.15

            contract_score = 0.0
            if gt_contract and gt_contract in chx_text.lower():
                contract_score = 0.15
            elif gt_contract:
                for func in chx.get("affected_functions", []):
                    if gt_contract in func.lower():
                        contract_score = 0.1

            severity_match = 0.0
            if gt["severity"].upper() == chx.get("severity", "").upper():
                severity_match = 0.1

            score = term_overlap * 0.5 + cat_score + contract_score + severity_match

            if score > best_score:
                best_score = score
                best_match = chx

        if best_score >= 0.45:
            match_level = "PERFECT_TP"
        elif best_score >= 0.25:
            match_level = "PARTIAL_TP"
        else:
            match_level = "MISSED"

        results.append({
            "gt_id": gt["id"],
            "gt_title": gt["title"],
            "gt_severity": gt["severity"],
            "gt_category": gt["category"],
            "match": match_level,
            "score": round(best_score, 3),
            "chx_finding": best_match,
        })

    return results


def compute_metrics(all_results: dict) -> dict:
    """Compute aggregate metrics across all contests."""
    total_gt = 0
    total_in_scope = 0
    perfect_tp = 0
    partial_tp = 0
    missed = 0
    out_of_scope = 0
    by_category: dict[str, dict] = {}

    for contest_id, data in all_results.items():
        matches = data.get("matches", [])
        for m in matches:
            total_gt += 1
            cat = m.get("gt_category", "unknown")

            if cat not in by_category:
                by_category[cat] = {"found": 0, "missed": 0, "total": 0, "oos": 0}

            if m["match"] == "OUT_OF_SCOPE":
                out_of_scope += 1
                by_category[cat]["oos"] += 1
                continue

            total_in_scope += 1
            by_category[cat]["total"] += 1

            if m["match"] == "PERFECT_TP":
                perfect_tp += 1
                by_category[cat]["found"] += 1
            elif m["match"] == "PARTIAL_TP":
                partial_tp += 1
                by_category[cat]["found"] += 1
            else:
                missed += 1
                by_category[cat]["missed"] += 1

    detection_rate = (perfect_tp + partial_tp) / max(total_in_scope, 1)
    perfect_rate = perfect_tp / max(total_in_scope, 1)

    category_rates = {}
    for cat, stats in sorted(by_category.items()):
        if stats["total"] > 0:
            category_rates[cat] = {
                "found": stats["found"],
                "total": stats["total"],
                "rate": round(stats["found"] / stats["total"] * 100, 1),
            }

    return {
        "total_ground_truth": total_gt,
        "in_scope": total_in_scope,
        "out_of_scope": out_of_scope,
        "perfect_tp": perfect_tp,
        "partial_tp": partial_tp,
        "missed": missed,
        "detection_rate_pct": round(detection_rate * 100, 1),
        "perfect_rate_pct": round(perfect_rate * 100, 1),
        "by_category": category_rates,
    }


def generate_report(all_results: dict, metrics: dict) -> str:
    """Generate a markdown benchmark report."""
    lines = [
        "# CHAINTRIX EVMbench Benchmark Report",
        f"\n**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Contests tested**: {len(all_results)}",
        f"**Model**: claude-sonnet-4-6 + GNN v2\n",
        "---\n",
        "## Aggregate Metrics\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total ground truth findings | {metrics['total_ground_truth']} |",
        f"| In-scope findings | {metrics['in_scope']} |",
        f"| Out-of-scope (excluded) | {metrics['out_of_scope']} |",
        f"| **Perfect TP** | **{metrics['perfect_tp']}** ({metrics['perfect_rate_pct']}%) |",
        f"| **Partial TP** | **{metrics['partial_tp']}** |",
        f"| **Total Detection Rate** | **{metrics['detection_rate_pct']}%** |",
        f"| Missed | {metrics['missed']} ({round(metrics['missed']/max(metrics['in_scope'],1)*100,1)}%) |",
        "",
        "### Detection by Category\n",
        "| Category | Found | Total | Rate |",
        "|----------|-------|-------|------|",
    ]

    for cat, stats in sorted(metrics["by_category"].items()):
        lines.append(f"| {cat} | {stats['found']} | {stats['total']} | **{stats['rate']}%** |")

    lines.append("\n---\n")
    lines.append("## Per-Contest Results\n")

    for contest_id, data in sorted(all_results.items()):
        contest_name = data.get("name", contest_id)
        matches = data.get("matches", [])
        timing = data.get("timing", {})
        chx_count = data.get("chx_findings_count", 0)

        lines.append(f"### {contest_name} ({contest_id})\n")
        if timing:
            lines.append(f"*Time: {timing.get('total_sec', '?')}s | Findings: {chx_count}*\n")

        lines.append("| GT ID | Ground Truth | Match | Score | CHX Finding |")
        lines.append("|-------|-------------|-------|-------|-------------|")

        for m in matches:
            chx_str = "—"
            if m.get("chx_finding"):
                chx_str = m["chx_finding"].get("id", "?") + ": " + m["chx_finding"].get("title", "?")[:60]
            lines.append(
                f"| {m['gt_id']} | {m['gt_title'][:60]} | "
                f"**{m['match']}** | {m.get('score', '—')} | {chx_str} |"
            )
        lines.append("")

    return "\n".join(lines)


async def run_single_contest(
    contest: dict,
    skip_peer_review: bool = False,
    force: bool = False,
) -> dict | None:
    """Run benchmark for a single contest. Returns result dict or None on failure."""
    contest_id = contest["id"]
    result_file = EVMBENCH_DIR / "results" / f"{contest_id}.json"

    if result_file.exists() and not force:
        log.info("Skipping %s — result exists. Use --all to re-run.", contest_id)
        with open(result_file, encoding="utf-8") as f:
            return json.load(f)

    flat_file = contest.get("flat_file")
    if not flat_file:
        log.info("Flattening %s...", contest_id)
        flat_file = flatten_contest(contest)
        if not flat_file:
            log.error("Could not flatten %s — skipping", contest_id)
            return None
        contest["flat_file"] = flat_file

    flat_path = EVMBENCH_DIR / flat_file
    if not flat_path.exists():
        log.error("Flat file not found: %s", flat_path)
        return None

    source_code = flat_path.read_text(encoding="utf-8", errors="replace")
    log.info("=" * 60)
    log.info("ANALYZING: %s (%s) — %d chars, %d lines",
             contest["name"], contest_id, len(source_code), source_code.count("\n"))
    log.info("=" * 60)

    try:
        pipeline_result = await run_pipeline(
            source_code, flat_file,
            skip_peer_review=skip_peer_review,
        )
    except Exception as e:
        log.exception("Pipeline failed for %s: %s", contest_id, e)
        return None

    chx_findings = extract_findings(pipeline_result)
    gt_findings = contest.get("findings", [])
    matches = match_findings(chx_findings, gt_findings)

    result = {
        "contest_id": contest_id,
        "name": contest["name"],
        "flat_file": flat_file,
        "source_chars": len(source_code),
        "source_lines": source_code.count("\n"),
        "timing": pipeline_result.get("timing", {}),
        "chx_findings": chx_findings,
        "chx_findings_count": len(chx_findings),
        "ground_truth": gt_findings,
        "matches": matches,
        "gnn_risk_level": pipeline_result.get("gnn_result", {}).get("risk_level"),
        "peer_review": pipeline_result.get("peer_review"),
        "deterministic_stats": {
            "itpc_violations": len(pipeline_result.get("deterministic", {}).get("itpc", {}).get("violations", [])),
            "custom_findings": len(pipeline_result.get("deterministic", {}).get("custom_detectors", [])),
            "slither_findings": len(pipeline_result.get("deterministic", {}).get("slither_builtin", [])),
            "ccpti_findings": len(pipeline_result.get("deterministic", {}).get("ccpti", {}).get("findings", [])),
            "bpm_violations": len(pipeline_result.get("deterministic", {}).get("bpm", {}).get("violations", [])),
            "ira_questions": len(pipeline_result.get("deterministic", {}).get("ira", {}).get("questions", [])),
        },
    }

    result_file.parent.mkdir(parents=True, exist_ok=True)
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    log.info("Result saved: %s", result_file)

    detected = sum(1 for m in matches if m["match"] in ("PERFECT_TP", "PARTIAL_TP"))
    in_scope = sum(1 for m in matches if m["match"] != "OUT_OF_SCOPE")
    log.info(
        "RESULT: %s — %d/%d detected (%s), %d CHAINTRIX findings total",
        contest_id, detected, in_scope,
        f"{detected/max(in_scope,1)*100:.0f}%",
        len(chx_findings),
    )

    return result


async def main():
    parser = argparse.ArgumentParser(description="CHAINTRIX EVMbench Benchmark")
    parser.add_argument("--all", action="store_true", help="Re-run all contests (even those with results)")
    parser.add_argument("--contest", type=str, help="Run specific contest by ID")
    parser.add_argument("--flatten-only", action="store_true", help="Only flatten, don't analyze")
    parser.add_argument("--metrics-only", action="store_true", help="Only compute metrics from existing results")
    parser.add_argument("--skip-peer-review", action="store_true", help="Skip peer review (faster)")
    parser.add_argument("--untested-only", action="store_true", help="Only run contests not yet tested")
    args = parser.parse_args()

    answer_keys = load_answer_keys()
    contests = answer_keys["contests"]

    if args.contest:
        contests = [c for c in contests if c["id"] == args.contest]
        if not contests:
            log.error("Contest '%s' not found in answer_keys.json", args.contest)
            sys.exit(1)

    if args.untested_only:
        contests = [c for c in contests if c.get("status") == "not_tested"]
        log.info("Running %d untested contests", len(contests))

    if args.flatten_only:
        for c in contests:
            if not c.get("flat_file"):
                flatten_contest(c)
            else:
                log.info("Already flattened: %s → %s", c["id"], c["flat_file"])
        return

    if args.metrics_only:
        results_dir = EVMBENCH_DIR / "results"
        if not results_dir.exists():
            log.error("No results directory found")
            sys.exit(1)

        all_results = {}
        for f in results_dir.glob("*.json"):
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
                all_results[data["contest_id"]] = data

        metrics = compute_metrics(all_results)
        report = generate_report(all_results, metrics)

        report_path = EVMBENCH_DIR / "BENCHMARK_REPORT_AUTO.md"
        report_path.write_text(report, encoding="utf-8")

        metrics_path = EVMBENCH_DIR / "benchmark_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        log.info("Report: %s", report_path)
        log.info("Metrics: %s", metrics_path)
        print(f"\n{'='*60}")
        print(f"DETECTION RATE: {metrics['detection_rate_pct']}%")
        print(f"Perfect TP: {metrics['perfect_tp']}/{metrics['in_scope']}")
        print(f"Partial TP: {metrics['partial_tp']}/{metrics['in_scope']}")
        print(f"Missed: {metrics['missed']}/{metrics['in_scope']}")
        print(f"{'='*60}")
        return

    all_results = {}
    total_start = time.time()

    for i, contest in enumerate(contests, 1):
        log.info("\n[%d/%d] Processing: %s", i, len(contests), contest["name"])

        result = await run_single_contest(
            contest,
            skip_peer_review=args.skip_peer_review,
            force=args.all,
        )
        if result:
            all_results[contest["id"]] = result

    total_time = time.time() - total_start
    log.info("\nAll contests processed in %.1f seconds", total_time)

    metrics = compute_metrics(all_results)

    report = generate_report(all_results, metrics)
    report_path = EVMBENCH_DIR / "BENCHMARK_REPORT_AUTO.md"
    report_path.write_text(report, encoding="utf-8")

    metrics_path = EVMBENCH_DIR / "benchmark_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "timing_total_sec": round(total_time, 1)}, f, indent=2)

    all_raw_path = EVMBENCH_DIR / "results" / "_all_results.json"
    all_raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(all_raw_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  CHAINTRIX EVMbench BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(f"  Contests: {len(all_results)}")
    print(f"  Total time: {total_time:.0f}s")
    print(f"  Ground truth (in-scope): {metrics['in_scope']}")
    print(f"  PERFECT TP: {metrics['perfect_tp']} ({metrics['perfect_rate_pct']}%)")
    print(f"  PARTIAL TP: {metrics['partial_tp']}")
    print(f"  DETECTION RATE: {metrics['detection_rate_pct']}%")
    print(f"  MISSED: {metrics['missed']}")
    print(f"{'='*60}")
    print(f"  Report: {report_path}")
    print(f"  Metrics: {metrics_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
