"""Demonstration runner for the First-Order Logic Knowledge Base (Phase 4).

Evaluates all expected TRUE and NOT-ENTAILED queries from the assignment specification,
reporting proof explanations or first unprovable premises, and saves to docs/outputs/logic_demo.txt.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.logic.explain import explain_failure, explain_proof_tree
from src.logic.knowledge_base import KnowledgeBase
from src.logic.terms import Predicate


TRUE_QUERIES: List[Tuple[str, List[str]]] = [
    ("Instructor", ["DrKhan", "AI"]),
    ("UsesLab", ["DrKhan", "Lab1"]),
    ("UsesLab", ["Ali", "Lab1"]),
    ("Eligible", ["Ali", "AI"]),
    ("CanBook", ["DrKhan", "Lab1"]),
    ("CanBook", ["Hina", "SeminarSpace1"]),
    ("RegisteredUser", ["Ali"]),
    ("RegisteredUser", ["Sara"]),
    ("RegisteredUser", ["DrKhan"]),
    ("RegisteredUser", ["Hina"]),
    ("MayRequestUrgentService", ["Ali"]),
    ("MayRequestUrgentService", ["Sara"]),
    ("MayRequestUrgentService", ["DrKhan"]),
    ("MayRequestUrgentService", ["Hina"]),
]

FALSE_QUERIES: List[Tuple[str, List[str]]] = [
    ("Eligible", ["Sara", "AI"]),
    ("CanBook", ["Ali", "Lab1"]),
    ("CanBook", ["Sara", "Lab1"]),
    ("CanBook", ["Hina", "Lab1"]),
    ("CanBook", ["DrKhan", "SeminarSpace1"]),
    ("UsesLab", ["Sara", "Lab1"]),
    ("Eligible", ["DrKhan", "AI"]),
]


def evaluate_logic_query(
    kb: KnowledgeBase, predicate_name: str, args: List[str]
) -> Dict[str, Any]:
    """Evaluate a single ground FOL query against a KnowledgeBase and extract proof details.

    Args:
        kb: Initialized KnowledgeBase instance.
        predicate_name: Predicate symbol name (e.g. 'Eligible', 'CanBook').
        args: List of ground constant arguments.

    Returns:
        Dictionary with query string, entailment boolean, explanation, proof tree, and missing premise.
    """
    query = Predicate(predicate_name, args)
    entailed = kb.engine.entails(query)
    proof_tree: Optional[Dict[str, Any]] = None
    missing_premise: Optional[str] = None
    if entailed:
        proof_tree = kb.engine.get_proof_tree(query)
        explanation = explain_proof_tree(proof_tree)
    else:
        _, _, missing_premise = kb.engine.backward_chain(query)
        explanation = explain_failure(repr(query), missing_premise)
    return {
        "query": repr(query),
        "entailed": entailed,
        "explanation": explanation,
        "proof_tree": proof_tree,
        "missing_premise": missing_premise,
    }


def evaluate_logic_demo_queries(kb: Optional[KnowledgeBase] = None) -> Dict[str, Any]:
    """Evaluate all expected TRUE_QUERIES and FALSE_QUERIES for logic demos and UIs.

    Args:
        kb: Optional KnowledgeBase instance (defaults to loading standard campus KB).

    Returns:
        Dictionary containing evaluated true_queries and false_queries result lists.
    """
    active_kb = kb or KnowledgeBase()
    return {
        "true_queries": [
            evaluate_logic_query(active_kb, pred_name, args) for pred_name, args in TRUE_QUERIES
        ],
        "false_queries": [
            evaluate_logic_query(active_kb, pred_name, args) for pred_name, args in FALSE_QUERIES
        ],
    }


def run_logic_demo(output_path: Optional[Path] = None) -> str:
    """Execute all expected FOL entailment queries and produce a formatted demonstration report.

    Args:
        output_path: Optional destination path for logic_demo.txt.

    Returns:
        Formatted demonstration report text.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    if output_path is None:
        output_path = project_root / "docs" / "outputs" / "logic_demo.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kb = KnowledgeBase()
    evaluated = evaluate_logic_demo_queries(kb)
    lines: List[str] = []

    lines.append("=" * 78)
    lines.append("  SMART CAMPUS AI - FIRST-ORDER LOGIC (FOL) ENTAILMENT DEMO")
    lines.append("=" * 78)
    lines.append(f"Base Facts Loaded: {len(kb.facts)} | Rules Loaded: {len(kb.rules)}")
    lines.append(f"Total Entailed Ground Facts (Fixpoint): {len(kb.engine.proof_records)}")
    lines.append("")

    lines.append("-" * 78)
    lines.append("1. EXPECTED TRUE ENTAILMENTS (With Proof Lineage)")
    lines.append("-" * 78)
    for row in evaluated["true_queries"]:
        status_str = "TRUE" if row["entailed"] else "UNEXPECTED FALSE"
        lines.append(f"[{status_str}] Query: {row['query']}")
        lines.append(f"       Proof: {row['explanation']}")

    lines.append("")
    lines.append("-" * 78)
    lines.append("2. EXPECTED NOT-ENTAILED QUERIES (Closed-World Assumption & Missing Premise)")
    lines.append("-" * 78)
    for (pred_name, args), row in zip(FALSE_QUERIES, evaluated["false_queries"]):
        if not row["entailed"]:
            explanation = row["explanation"]
            status_str = "FALSE (Not Entailed)"
        else:
            explanation = "UNEXPECTEDLY PROVED!"
            status_str = "UNEXPECTED TRUE"
        lines.append(f"[{status_str}] Query: {row['query']}")
        lines.append(f"       Reason: {explanation}")
        if pred_name == "CanBook" and args == ["Ali", "Lab1"]:
            uses_lab = Predicate("UsesLab", ["Ali", "Lab1"])
            uses_holds = kb.engine.entails(uses_lab)
            lines.append(
                f"       Semantic Separation Check: UsesLab(Ali, Lab1) is {'TRUE' if uses_holds else 'FALSE'} "
                f"(via R3 [DIAGRAM]), confirming Ali may USE Lab1, but booking is NOT granted because "
                f"no rule derives CanBook from UsesLab."
            )

    lines.append("=" * 78)
    report = "\n".join(lines)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return report
