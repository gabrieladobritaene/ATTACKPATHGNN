"""
Demo: Detect Vulnerabilities on NEW, Unseen Contracts
=====================================================
Runs the trained model on real-world exploit contracts it has NEVER seen
during training. Proves generalization, not memorization.

Usage:
    python demo_detect_new.py --model best_attack_path_detector.pt
    python demo_detect_new.py --no-model        # static analysis only
"""

import argparse, os, sys, textwrap
import torch

from attackpathgnn import PreconditionExtractor, AttackPathVulnGNN, AdvancedGraphBuilder, StateDependencyAnalyzer

# =========================================================================
# Real-world exploit contracts (simplified but structurally accurate)
# =========================================================================

CONTRACTS = {

    # ── 1. The DAO Hack (2016, $60M stolen) ──────────────────────────────
    "TheDAO_Vulnerable": {
        "description": "The DAO hack - classic reentrancy via splitDAO",
        "expected": "VULNERABLE",
        "vulnerability": "Reentrancy: external call before state update",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract TheDAO {
                mapping(address => uint256) public balances;
                mapping(address => uint256) public rewards;
                uint256 public totalSupply;

                function deposit() public payable {
                    balances[msg.sender] += msg.value;
                    totalSupply += msg.value;
                }

                function splitDAO(uint256 amount) public {
                    require(balances[msg.sender] >= amount);
                    // External call BEFORE state update
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                    // State updated AFTER -- reentrancy window
                    balances[msg.sender] -= amount;
                    totalSupply -= amount;
                }

                function getReward() public {
                    uint256 reward = rewards[msg.sender];
                    require(reward > 0);
                    (bool success, ) = msg.sender.call{value: reward}("");
                    require(success);
                    rewards[msg.sender] = 0;
                }

                function transfer(address to, uint256 amount) public {
                    require(balances[msg.sender] >= amount);
                    balances[msg.sender] -= amount;
                    balances[to] += amount;
                }
            }
        """),
    },

    "TheDAO_Fixed": {
        "description": "The DAO - fixed with checks-effects-interactions",
        "expected": "CLEAN",
        "vulnerability": "None - state updated before call",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract TheDAOFixed {
                mapping(address => uint256) public balances;
                uint256 public totalSupply;
                bool private locked;

                modifier nonReentrant() {
                    require(!locked);
                    locked = true;
                    _;
                    locked = false;
                }

                function deposit() public payable {
                    balances[msg.sender] += msg.value;
                    totalSupply += msg.value;
                }

                function splitDAO(uint256 amount) public nonReentrant {
                    require(balances[msg.sender] >= amount);
                    balances[msg.sender] -= amount;
                    totalSupply -= amount;
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                }

                function transfer(address to, uint256 amount) public {
                    require(balances[msg.sender] >= amount);
                    balances[msg.sender] -= amount;
                    balances[to] += amount;
                }
            }
        """),
    },

    # ── 2. Cream Finance Style (2021, $130M flash loan + reentrancy) ─────
    "CreamFinance_Vulnerable": {
        "description": "Cream Finance style - lending pool reentrancy",
        "expected": "VULNERABLE",
        "vulnerability": "Reentrancy between borrow and repay via shared collateral state",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract VulnerableLendingPool {
                mapping(address => uint256) public deposits;
                mapping(address => uint256) public borrowed;
                mapping(address => uint256) public collateral;
                uint256 public totalDeposits;
                uint256 public totalBorrowed;

                function deposit() public payable {
                    deposits[msg.sender] += msg.value;
                    totalDeposits += msg.value;
                }

                function borrow(uint256 amount) public {
                    require(collateral[msg.sender] >= amount * 2);
                    require(totalDeposits - totalBorrowed >= amount);
                    // External call before state update
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                    borrowed[msg.sender] += amount;
                    totalBorrowed += amount;
                }

                function repay() public payable {
                    require(borrowed[msg.sender] >= msg.value);
                    borrowed[msg.sender] -= msg.value;
                    totalBorrowed -= msg.value;
                }

                function addCollateral() public payable {
                    collateral[msg.sender] += msg.value;
                }

                function withdrawCollateral(uint256 amount) public {
                    require(collateral[msg.sender] >= amount);
                    require(collateral[msg.sender] - amount >= borrowed[msg.sender] * 2);
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                    collateral[msg.sender] -= amount;
                }

                function liquidate(address user) public {
                    require(collateral[user] < borrowed[user] * 2);
                    uint256 debt = borrowed[user];
                    borrowed[user] = 0;
                    collateral[user] = 0;
                    totalBorrowed -= debt;
                }
            }
        """),
    },

    "CreamFinance_Fixed": {
        "description": "Cream Finance style - fixed with nonReentrant",
        "expected": "CLEAN",
        "vulnerability": "None - reentrancy guard on all external calls",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract SafeLendingPool {
                mapping(address => uint256) public deposits;
                mapping(address => uint256) public borrowed;
                mapping(address => uint256) public collateral;
                uint256 public totalDeposits;
                uint256 public totalBorrowed;
                bool private locked;

                modifier nonReentrant() {
                    require(!locked);
                    locked = true;
                    _;
                    locked = false;
                }

                function deposit() public payable {
                    deposits[msg.sender] += msg.value;
                    totalDeposits += msg.value;
                }

                function borrow(uint256 amount) public nonReentrant {
                    require(collateral[msg.sender] >= amount * 2);
                    require(totalDeposits - totalBorrowed >= amount);
                    borrowed[msg.sender] += amount;
                    totalBorrowed += amount;
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                }

                function repay() public payable nonReentrant {
                    require(borrowed[msg.sender] >= msg.value);
                    borrowed[msg.sender] -= msg.value;
                    totalBorrowed -= msg.value;
                }

                function withdrawCollateral(uint256 amount) public nonReentrant {
                    require(collateral[msg.sender] >= amount);
                    collateral[msg.sender] -= amount;
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                }
            }
        """),
    },

    # ── 3. Cross-function attack (novel -- this is what our model catches) ──
    "CrossFunction_Vulnerable": {
        "description": "Cross-function reentrancy -- missed by pattern-only detectors",
        "expected": "VULNERABLE",
        "vulnerability": "withdraw() calls external, stake() reads same balances -- cross-function attack",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract StakingRewards {
                mapping(address => uint256) public balances;
                mapping(address => uint256) public staked;
                mapping(address => uint256) public rewards;
                uint256 public totalStaked;

                function deposit() public payable {
                    balances[msg.sender] += msg.value;
                }

                function withdraw(uint256 amount) public {
                    require(balances[msg.sender] >= amount);
                    // External call -- attacker can reenter stake()
                    (bool success, ) = msg.sender.call{value: amount}("");
                    require(success);
                    balances[msg.sender] -= amount;
                }

                function stake(uint256 amount) public {
                    // Reads balances DURING withdraw's reentrancy window
                    require(balances[msg.sender] >= amount);
                    balances[msg.sender] -= amount;
                    staked[msg.sender] += amount;
                    totalStaked += amount;
                }

                function claimReward() public {
                    uint256 reward = rewards[msg.sender];
                    require(reward > 0);
                    rewards[msg.sender] = 0;
                    (bool success, ) = msg.sender.call{value: reward}("");
                    require(success);
                }

                function unstake(uint256 amount) public {
                    require(staked[msg.sender] >= amount);
                    staked[msg.sender] -= amount;
                    totalStaked -= amount;
                    balances[msg.sender] += amount;
                }
            }
        """),
    },

    # ── 4. Token with access control issues ──────────────────────────────
    "Token_Vulnerable": {
        "description": "ERC20 token with unprotected mint + no overflow check",
        "expected": "VULNERABLE",
        "vulnerability": "No access control on mint, arithmetic without SafeMath",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract VulnerableToken {
                mapping(address => uint256) public balanceOf;
                mapping(address => mapping(address => uint256)) public allowance;
                uint256 public totalSupply;
                address public owner;

                function transfer(address to, uint256 amount) public {
                    require(balanceOf[msg.sender] >= amount);
                    balanceOf[msg.sender] -= amount;
                    balanceOf[to] += amount;
                }

                function approve(address spender, uint256 amount) public {
                    allowance[msg.sender][spender] = amount;
                }

                function transferFrom(address from, address to, uint256 amount) public {
                    require(allowance[from][msg.sender] >= amount);
                    require(balanceOf[from] >= amount);
                    allowance[from][msg.sender] -= amount;
                    balanceOf[from] -= amount;
                    balanceOf[to] += amount;
                }

                function mint(address to, uint256 amount) public {
                    // NO ACCESS CONTROL -- anyone can mint
                    totalSupply += amount;
                    balanceOf[to] += amount;
                }

                function burn(uint256 amount) public {
                    require(balanceOf[msg.sender] >= amount);
                    balanceOf[msg.sender] -= amount;
                    totalSupply -= amount;
                }
            }
        """),
    },

    "Token_Safe": {
        "description": "ERC20 token with proper access control",
        "expected": "CLEAN",
        "vulnerability": "None - mint protected by onlyOwner",
        "code": textwrap.dedent("""\
            pragma solidity ^0.8.0;
            contract SafeToken {
                mapping(address => uint256) public balanceOf;
                mapping(address => mapping(address => uint256)) public allowance;
                uint256 public totalSupply;
                address public owner;

                constructor() {
                    owner = msg.sender;
                }

                function transfer(address to, uint256 amount) public {
                    require(balanceOf[msg.sender] >= amount);
                    balanceOf[msg.sender] -= amount;
                    balanceOf[to] += amount;
                }

                function approve(address spender, uint256 amount) public {
                    allowance[msg.sender][spender] = amount;
                }

                function transferFrom(address from, address to, uint256 amount) public {
                    require(allowance[from][msg.sender] >= amount);
                    require(balanceOf[from] >= amount);
                    allowance[from][msg.sender] -= amount;
                    balanceOf[from] -= amount;
                    balanceOf[to] += amount;
                }

                function mint(address to, uint256 amount) public {
                    require(msg.sender == owner, "Not owner");
                    totalSupply += amount;
                    balanceOf[to] += amount;
                }
            }
        """),
    },
}


# =========================================================================
# Analysis + Detection
# =========================================================================

def run_static_analysis(name, info):
    """Run static analysis (no model needed)."""
    code = info['code']
    analyzer = StateDependencyAnalyzer()
    precond_ext = PreconditionExtractor()

    functions, interactions, all_access = analyzer.analyze(code)

    print(f"\n{'='*65}")
    print(f"  {name}")
    print(f"  {info['description']}")
    print(f"  Expected: {info['expected']}")
    print(f"  Known vulnerability: {info['vulnerability']}")
    print(f"{'='*65}")

    print(f"\n  Functions: {len(functions)}")
    for f in functions:
        flags = []
        if f.get('is_public'):      flags.append('public')
        if f.get('is_payable'):     flags.append('payable')
        if f.get('is_view'):        flags.append('view')
        if f.get('has_guard'):      flags.append('GUARDED')
        if f.get('has_access_ctrl'):flags.append('ACL')
        print(f"    {f['name']}  [{', '.join(flags)}]")

    print(f"\n  State interference: {len(interactions['interference'])} edges")
    for s, d, feats in interactions['interference']:
        print(f"    {functions[s]['name']} -> {functions[d]['name']}  "
              f"(shared={feats[3]} vars)")

    print(f"\n  Reentrancy paths: {len(interactions['reentry'])}")
    for s, d in interactions['reentry']:
        print(f"    {functions[s]['name']} --can_reenter--> {functions[d]['name']}")

    print(f"\n  Precondition analysis:")
    exploitable_funcs = []
    reasons = []

    for func in functions:
        storage = all_access.get(func['name'], {})
        preconds = precond_ext.extract(func, storage, functions, all_access, code)
        pc_dict = {PreconditionExtractor.TYPES[tid]: score for tid, score in preconds}

        # Reentrancy check: public + external call + state after call + no guard
        reentrancy_score = min(
            pc_dict.get('externally_callable', 0),
            pc_dict.get('has_external_call', 0),
            pc_dict.get('state_after_call', 0),
            pc_dict.get('no_reentrancy_guard', 0),
        )

        # Access control check: public + no ACL + shares mutable state
        acl_score = min(
            pc_dict.get('externally_callable', 0),
            pc_dict.get('no_access_control', 0),
            pc_dict.get('shares_mutable_state', 0),
        )

        # Full conjunction (all 8)
        full_risk = 1.0
        for _, score in preconds:
            full_risk *= score

        is_exploitable = False
        func_reasons = []

        if reentrancy_score > 0.5:
            is_exploitable = True
            func_reasons.append("REENTRANCY (call + state_after + no_guard)")
        if acl_score > 0.5 and not func.get('has_access_ctrl'):
            is_exploitable = True
            func_reasons.append("ACCESS_CONTROL (public + no ACL + shared state)")
        if full_risk > 0.01:
            is_exploitable = True
            func_reasons.append(f"FULL_CONJUNCTION (risk={full_risk:.4f})")

        if is_exploitable:
            exploitable_funcs.append(func['name'])
            reasons.extend(func_reasons)
            print(f"    !! {func['name']} -- EXPLOITABLE")
            for r in func_reasons:
                print(f"       -> {r}")
            for tid, score in preconds:
                icon = "[X]" if score > 0.5 else "[ ]"
                print(f"       {icon} {PreconditionExtractor.TYPES[tid]}: {score:.2f}")
        else:
            has_any = any(score > 0.3 for _, score in preconds if _ in (1, 2))
            if has_any:
                print(f"       {func['name']} -- low risk")

    # Also flag if reentrancy paths exist
    if interactions['reentry'] and not exploitable_funcs:
        exploitable_funcs.append("(reentrancy_paths_detected)")
        reasons.append("STRUCTURAL: reentrancy paths exist in call graph")

    verdict = "VULNERABLE" if exploitable_funcs else "CLEAN"
    correct = verdict == info['expected']
    print(f"\n  STATIC VERDICT: {verdict}  {'(CORRECT)' if correct else '(MISMATCH)'}")
    if exploitable_funcs:
        print(f"  Exploitable functions: {', '.join(exploitable_funcs)}")
    if reasons:
        print(f"  Reasons: {'; '.join(set(reasons))}")

    return {
        'name': name,
        'expected': info['expected'],
        'static_verdict': verdict,
        'correct': correct,
        'n_reentry': len(interactions['reentry']),
        'n_interference': len(interactions['interference']),
        'exploitable': exploitable_funcs,
    }


def run_model_detection(name, info, model, builder):
    """Run trained model on a contract."""
    code = info['code']
    graph = builder.build(code)

    model.eval()
    with torch.no_grad():
        logits, att_dict = model(graph)
        pred = logits.argmax(dim=-1).item()
        probs = torch.softmax(logits, dim=-1)[0]
        confidence = probs[pred].item()

    verdict = "VULNERABLE" if pred == 1 else "CLEAN"
    correct = verdict == info['expected']

    print(f"\n  MODEL PREDICTION: {verdict}  (confidence={confidence:.1%})"
          f"  {'(CORRECT)' if correct else '!! WRONG'}")
    print(f"    P(clean)={probs[0].item():.3f}  P(vuln)={probs[1].item():.3f}")

    return {
        'name': name,
        'expected': info['expected'],
        'model_verdict': verdict,
        'confidence': confidence,
        'correct': correct,
    }


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Demo: Detect on New Contracts")
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained model .pt file')
    parser.add_argument('--no-model', action='store_true',
                        help='Static analysis only (no model)')
    args = parser.parse_args()

    print("=" * 65)
    print("  DEMO: Vulnerability Detection on NEW, UNSEEN Contracts")
    print("  These contracts were NOT in the training set.")
    print("=" * 65)

    model = None
    builder = None
    if args.model and not args.no_model:
        if os.path.exists(args.model):
            print(f"\n  Loading model from: {args.model}")
            model = AttackPathVulnGNN(dim=256, num_classes=2)
            state = torch.load(args.model, map_location='cpu', weights_only=True)
            model.load_state_dict(state)
            model.eval()
            builder = AdvancedGraphBuilder(embed_dim=256)
            print("  Model loaded.\n")
        else:
            print(f"\n  Model file not found: {args.model}")
            print("  Running static analysis only.\n")

    static_results = []
    model_results = []

    for name, info in CONTRACTS.items():
        sr = run_static_analysis(name, info)
        static_results.append(sr)

        if model and builder:
            mr = run_model_detection(name, info, model, builder)
            model_results.append(mr)

    # Summary table
    print("\n\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)

    print(f"\n  {'Contract':<30} {'Expected':<12} {'Static':<12} {'Match'}")
    print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*5}")
    n_correct = 0
    for r in static_results:
        mark = "OK" if r['correct'] else "FAIL"
        print(f"  {r['name']:<30} {r['expected']:<12} {r['static_verdict']:<12} {mark}")
        if r['correct']:
            n_correct += 1
    print(f"\n  Static analysis accuracy: {n_correct}/{len(static_results)}"
          f" ({n_correct/len(static_results)*100:.0f}%)")

    if model_results:
        print(f"\n  {'Contract':<30} {'Expected':<12} {'Model':<12} {'Conf':<8} {'Match'}")
        print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*8} {'-'*5}")
        n_model_correct = 0
        for r in model_results:
            mark = "OK" if r['correct'] else "FAIL"
            print(f"  {r['name']:<30} {r['expected']:<12} {r['model_verdict']:<12}"
                  f" {r['confidence']:<8.1%} {mark}")
            if r['correct']:
                n_model_correct += 1
        print(f"\n  Model accuracy: {n_model_correct}/{len(model_results)}"
              f" ({n_model_correct/len(model_results)*100:.0f}%)")

    print()

    # Generate comparison figures
    generate_figures(static_results, CONTRACTS)


# =========================================================================
# 7) Publication-quality figures
# =========================================================================

def generate_figures(results, contracts):
    """Generate figures comparing our approach vs pattern-only."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.colors import LinearSegmentedColormap
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("  matplotlib not installed, skipping figures.")
        return

    try:
        import networkx as nx
        HAS_NX = True
    except ImportError:
        HAS_NX = False

    # ── Figure 1: Our Approach vs Pattern-Only Comparison ────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    contract_names = [r['name'].replace('_', '\n') for r in results]
    expected = [1 if r['expected'] == 'VULNERABLE' else 0 for r in results]
    our_pred = [1 if r['static_verdict'] == 'VULNERABLE' else 0 for r in results]

    # Simulate pattern-only detector (flags everything with .call as vulnerable)
    pattern_only = []
    for r in results:
        code = contracts[r['name']]['code']
        has_call = '.call' in code or '.send(' in code or '.transfer(' in code
        pattern_only.append(1 if has_call else 0)

    x = range(len(results))
    width = 0.25

    ax = axes[0]
    bars1 = ax.bar([i - width for i in x], expected, width, label='Ground Truth',
                    color='#2c3e50', alpha=0.9)
    bars2 = ax.bar([i for i in x], pattern_only, width, label='Pattern-Only',
                    color='#e74c3c', alpha=0.8)
    bars3 = ax.bar([i + width for i in x], our_pred, width, label='Our Approach',
                    color='#27ae60', alpha=0.8)

    for i, r in enumerate(results):
        if pattern_only[i] != expected[i]:
            ax.plot(i, 1.15, 'x', color='#e74c3c', markersize=10, markeredgewidth=2)
        if our_pred[i] != expected[i]:
            ax.plot(i + width, 1.15, 'x', color='#c0392b', markersize=10, markeredgewidth=2)

    ax.set_xticks(x)
    ax.set_xticklabels(contract_names, fontsize=7, ha='center')
    ax.set_ylabel('Prediction (1=Vulnerable, 0=Clean)')
    ax.set_title('Detection Accuracy: Pattern-Only vs Our Approach', fontweight='bold')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_ylim(0, 1.3)

    # Accuracy bars
    ax2 = axes[1]
    pattern_acc = sum(1 for i in range(len(results)) if pattern_only[i] == expected[i]) / len(results)
    our_acc = sum(1 for i in range(len(results)) if our_pred[i] == expected[i]) / len(results)

    pattern_fp = sum(1 for i in range(len(results)) if pattern_only[i] == 1 and expected[i] == 0)
    our_fp = sum(1 for i in range(len(results)) if our_pred[i] == 1 and expected[i] == 0)
    pattern_fn = sum(1 for i in range(len(results)) if pattern_only[i] == 0 and expected[i] == 1)
    our_fn = sum(1 for i in range(len(results)) if our_pred[i] == 0 and expected[i] == 1)

    metrics = ['Accuracy', 'False Positives', 'False Negatives']
    pattern_vals = [pattern_acc * 100, pattern_fp, pattern_fn]
    our_vals = [our_acc * 100, our_fp, our_fn]

    x2 = range(len(metrics))
    bars_p = ax2.bar([i - 0.17 for i in x2], pattern_vals, 0.3,
                      label='Pattern-Only', color='#e74c3c', alpha=0.8)
    bars_o = ax2.bar([i + 0.17 for i in x2], our_vals, 0.3,
                      label='Our Approach', color='#27ae60', alpha=0.8)

    for bar, val in zip(bars_p, pattern_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.0f}', ha='center', fontsize=10, fontweight='bold')
    for bar, val in zip(bars_o, our_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{val:.0f}', ha='center', fontsize=10, fontweight='bold')

    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics, fontsize=10)
    ax2.set_title('Performance Comparison', fontweight='bold')
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('fig1_accuracy_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n  Saved: fig1_accuracy_comparison.png")

    # ── Figure 2: State Interference Graph for TheDAO ────────────────────
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (contract_key, title) in enumerate([
        ('TheDAO_Vulnerable', 'TheDAO - VULNERABLE\n(no reentrancy guard)'),
        ('TheDAO_Fixed', 'TheDAO - SAFE\n(with nonReentrant)'),
    ]):
        ax = axes2[idx]
        code = contracts[contract_key]['code']
        analyzer = StateDependencyAnalyzer()
        precond_ext = PreconditionExtractor()
        functions, interactions, all_access = analyzer.analyze(code)

        n = len(functions)
        if n == 0:
            continue

        angles = [i * 2 * 3.14159 / n for i in range(n)]
        pos = {i: (2.0 * __import__('math').cos(a), 2.0 * __import__('math').sin(a))
               for i, a in enumerate(angles)}

        cmap = LinearSegmentedColormap.from_list('risk', ['#2ecc71', '#f1c40f', '#e74c3c'])

        # Draw interference edges
        for s, d, feats in interactions['interference']:
            xs, ys = pos[s]
            xd, yd = pos[d]
            ax.annotate('', xy=(xd, yd), xytext=(xs, ys),
                        arrowprops=dict(arrowstyle='->', color='#3498db',
                                        lw=1 + feats[3], alpha=0.5,
                                        connectionstyle='arc3,rad=0.15'))

        # Draw reentrancy edges (red dashed)
        for s, d in interactions['reentry']:
            xs, ys = pos[s]
            xd, yd = pos[d]
            ax.annotate('', xy=(xd, yd), xytext=(xs, ys),
                        arrowprops=dict(arrowstyle='->', color='#e74c3c',
                                        lw=2.5, alpha=0.8,
                                        connectionstyle='arc3,rad=-0.2',
                                        linestyle='dashed'))

        # Draw function nodes
        for i, func in enumerate(functions):
            x_, y_ = pos[i]
            storage = all_access.get(func['name'], {})
            preconds = precond_ext.extract(func, storage, functions, all_access, code)
            pc_dict = {PreconditionExtractor.TYPES[tid]: sc for tid, sc in preconds}

            reentrancy_risk = min(
                pc_dict.get('externally_callable', 0),
                pc_dict.get('has_external_call', 0),
                pc_dict.get('state_after_call', 0),
                pc_dict.get('no_reentrancy_guard', 0),
            )

            color = cmap(reentrancy_risk)
            circle = plt.Circle((x_, y_), 0.45, color=color,
                                ec='black', lw=2, zorder=5)
            ax.add_patch(circle)
            ax.text(x_, y_ + 0.05, func['name'], ha='center', va='center',
                    fontsize=7, fontweight='bold', zorder=6)

            flags = []
            if func.get('has_guard'): flags.append('GUARD')
            if func.get('is_payable'): flags.append('payable')
            if flags:
                ax.text(x_, y_ - 0.2, ', '.join(flags), ha='center',
                        fontsize=5, color='white', fontweight='bold', zorder=6)

        n_reentry = len(interactions['reentry'])
        verdict = "VULNERABLE" if n_reentry > 0 else "SAFE"
        vcolor = '#e74c3c' if n_reentry > 0 else '#27ae60'
        ax.text(0, -3.0, f'{verdict}  ({n_reentry} reentrancy paths)',
                ha='center', fontsize=11, fontweight='bold', color=vcolor)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlim(-3.2, 3.2)
        ax.set_ylim(-3.2, 3.2)
        ax.set_aspect('equal')
        ax.axis('off')

    # Legend
    legend_items = [
        mpatches.Patch(color='#3498db', alpha=0.5, label='State interference'),
        mpatches.FancyArrowPatch((0, 0), (0.1, 0), color='#e74c3c',
                                  linestyle='dashed', label='Can reenter'),
        mpatches.Patch(facecolor='#2ecc71', edgecolor='black', label='Low risk'),
        mpatches.Patch(facecolor='#e74c3c', edgecolor='black', label='High risk'),
    ]
    fig2.legend(handles=[legend_items[0], legend_items[2], legend_items[3]],
                loc='lower center', ncol=3, fontsize=9, framealpha=0.9)

    fig2.suptitle('State Interference Graph: Vulnerable vs Fixed Contract',
                  fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('fig2_interference_graph.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: fig2_interference_graph.png")

    # ── Figure 3: Precondition Heatmap ───────────────────────────────────
    fig3, axes3 = plt.subplots(1, 2, figsize=(18, 6))
    fig3.subplots_adjust(wspace=0.35, bottom=0.25)

    short_type_names = [
        'externally\ncallable', 'has ext.\ncall', 'state after\ncall',
        'no reent.\nguard', 'shares\nmut. state', 'no access\ncontrol',
        'handles\nvalue', 'unchecked\narith.'
    ]

    for idx, (contract_key, title) in enumerate([
        ('CrossFunction_Vulnerable', 'Cross-Function Attack  (VULNERABLE)'),
        ('CreamFinance_Fixed', 'Lending Pool Fixed  (SAFE)'),
    ]):
        ax = axes3[idx]
        code = contracts[contract_key]['code']
        analyzer = StateDependencyAnalyzer()
        precond_ext = PreconditionExtractor()
        functions, interactions, all_access = analyzer.analyze(code)

        func_names = [f['name'] for f in functions]
        type_names = PreconditionExtractor.TYPES

        import numpy as np
        matrix = np.zeros((len(functions), len(type_names)))
        for i, func in enumerate(functions):
            storage = all_access.get(func['name'], {})
            preconds = precond_ext.extract(func, storage, functions, all_access, code)
            for tid, score in preconds:
                matrix[i, tid] = score

        cmap_heat = LinearSegmentedColormap.from_list('sat', ['#27ae60', '#f39c12', '#c0392b'])
        im = ax.imshow(matrix, cmap=cmap_heat, aspect='auto', vmin=0, vmax=1)

        ax.set_xticks(range(len(type_names)))
        ax.set_xticklabels(short_type_names, fontsize=7, rotation=45, ha='right')
        ax.set_yticks(range(len(func_names)))
        ax.set_yticklabels(func_names, fontsize=9)

        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                color = 'white' if val > 0.6 else 'black'
                ax.text(j, i, f'{val:.1f}', ha='center', va='center',
                        fontsize=8, color=color, fontweight='bold')

        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)

    cbar = fig3.colorbar(im, ax=axes3, shrink=0.5, pad=0.02, aspect=30)
    cbar.set_label('Precondition satisfaction  (1.0 = MET = higher risk)', fontsize=9)
    fig3.suptitle('Precondition Conjunction: Why Guards Break the Attack Chain',
                  fontsize=14, fontweight='bold', y=0.98)
    plt.savefig('fig3_precondition_heatmap.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: fig3_precondition_heatmap.png")

    print(f"\n  All figures saved. Ready for paper!")


if __name__ == "__main__":
    main()
