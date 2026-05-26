"""
Slither Function Mapper
========================
Maps function indices to names using Slither's real AST parser.
Falls back to regex if Slither/solc isn't available.

Usage:
    python slither_map.py path/to/Contract.sol
    python slither_map.py path/to/Contract.sol --contract AlchemistV2
    python slither_map.py v2-foundry/src/AlchemistV2.sol v2-foundry/src/TransmuterV2.sol
    python slither_map.py usx-contracts/src/USX.sol usx-contracts/src/TreasuryDiamond.sol
"""

import sys
import os
import re
import argparse
from pathlib import Path

_FUNC_RE = re.compile(
    r'function\s+(\w+)\s*\(([^)]*)\)\s*'
    r'([^{]{0,300})'
    r'\{',
    re.MULTILINE,
)


def try_slither(sol_path: str, contract_name: str = None):
    """Try to parse with Slither. Returns list of func dicts or None."""
    try:
        from slither.slither import Slither as SlitherCore
    except ImportError:
        return None

    try:
        sl = SlitherCore(sol_path)
    except Exception as e:
        print(f"  Slither failed to parse: {e}")
        return None

    results = []
    for c in sl.contracts_derived:
        if contract_name and c.name != contract_name:
            continue

        print(f"\n  Contract: {c.name} (via Slither AST)")
        print(f"  {'Idx':<5s} {'Name':<35s} {'Vis':<10s} {'Pay':<5s} {'Mods':<30s} "
              f"{'Reads':<5s} {'Writes':<6s} {'ExtCalls':<8s} {'Guard':<6s}")
        print(f"  {'-'*5} {'-'*35} {'-'*10} {'-'*5} {'-'*30} "
              f"{'-'*5} {'-'*6} {'-'*8} {'-'*6}")

        for i, f in enumerate(c.functions):
            if f.is_constructor or f.is_fallback or f.is_receive:
                tag = f" [{f.name}]" if f.is_constructor else ""
                print(f"  {i:<5d} (constructor/fallback{tag})")
                continue

            vis = f.visibility
            pay = "yes" if getattr(f, 'payable', getattr(f, 'is_payable', False)) else ""
            mods = ", ".join(m.name for m in f.modifiers) or "-"
            n_reads = len(f.state_variables_read)
            n_writes = len(f.state_variables_written)

            ext_calls = []
            for node in f.nodes:
                for call in node.external_calls_as_expressions:
                    call_str = str(call)
                    for ctype in ('call', 'send', 'transfer', 'delegatecall'):
                        if ctype in call_str.lower():
                            ext_calls.append(ctype)
                            break

            has_guard = any(
                'nonReentrant' in m.name or 'reentrancy' in m.name.lower()
                or 'locked' in m.name.lower() or m.name == 'lock'
                for m in f.modifiers
            )
            guard = "yes" if has_guard else ""

            print(f"  {i:<5d} {f.name:<35s} {vis:<10s} {pay:<5s} {mods:<30s} "
                  f"{n_reads:<5d} {n_writes:<6d} {len(ext_calls):<8d} {guard:<6s}")

            results.append({
                'idx': i, 'name': f.name, 'visibility': vis,
                'payable': bool(pay), 'modifiers': mods,
                'reads': n_reads, 'writes': n_writes,
                'ext_calls': len(ext_calls), 'guard': has_guard,
            })

        # State variables
        print(f"\n  State Variables ({len(c.state_variables)}):")
        for sv in c.state_variables:
            print(f"    {sv.name}: {sv.type}")

    return results if results else None


def regex_fallback(sol_path: str, contract_name: str = None):
    """Parse with regex when Slither isn't available."""
    with open(sol_path, "r", encoding="utf-8") as f:
        code = f.read()

    # Try to find the target contract block
    contract_re = re.compile(r'contract\s+(\w+)[^{]*\{')
    contracts_found = [(m.group(1), m.start()) for m in contract_re.finditer(code)]

    if contract_name:
        print(f"\n  Contract: {contract_name} (via regex fallback — install slither for better results)")
    else:
        names = [n for n, _ in contracts_found]
        print(f"\n  Contracts found: {', '.join(names)} (via regex fallback)")

    print(f"  {'Idx':<5s} {'Name':<35s} {'Public':<7s} {'Pay':<5s} {'Guard':<6s} "
          f"{'ACL':<5s} {'Lines':<12s}")
    print(f"  {'-'*5} {'-'*35} {'-'*7} {'-'*5} {'-'*6} {'-'*5} {'-'*12}")

    for i, m in enumerate(_FUNC_RE.finditer(code)):
        name = m.group(1)
        params = m.group(2)
        mods = m.group(3)

        is_public = bool(re.search(r'\b(public|external)\b', mods))
        is_payable = 'payable' in mods
        has_guard = bool(re.search(r'nonReentrant|reentrancyGuard|locked|\block\b', mods, re.I))
        has_acl = bool(re.search(
            r'onlyOwner|onlyAdmin|onlyGovernance|onlyKeeper|onlyAllocator|'
            r'onlyReporter|onlyTreasury|onlyWhitelisted|onlyAlchemist|onlyRole|'
            r'onlySentinel',
            mods, re.I))

        start_line = code[:m.start()].count('\n')

        # Find function end
        start = m.end()
        depth, pos = 1, start
        while pos < len(code) and depth > 0:
            if code[pos] == '{':
                depth += 1
            elif code[pos] == '}':
                depth -= 1
            pos += 1
        end_line = code[:pos].count('\n')

        vis = "public" if is_public else "internal"
        pay = "yes" if is_payable else ""
        guard = "yes" if has_guard else ""
        acl = "yes" if has_acl else ""
        lines = f"{start_line}-{end_line}"

        print(f"  {i:<5d} {name:<35s} {vis:<7s} {pay:<5s} {guard:<6s} {acl:<5s} {lines:<12s}")


def process_file(sol_path: str, contract_name: str = None):
    print(f"\n{'='*80}")
    print(f"  FILE: {sol_path}")
    print(f"{'='*80}")

    if not os.path.exists(sol_path):
        print(f"  ERROR: File not found")
        return

    result = try_slither(sol_path, contract_name)
    if result is None:
        regex_fallback(sol_path, contract_name)


def main():
    parser = argparse.ArgumentParser(description="Map Solidity function indices to names")
    parser.add_argument("files", nargs="+", help="Solidity files to analyze")
    parser.add_argument("--contract", type=str, default=None,
                        help="Specific contract name to analyze")
    args = parser.parse_args()

    for f in args.files:
        process_file(f, args.contract)


if __name__ == "__main__":
    main()
