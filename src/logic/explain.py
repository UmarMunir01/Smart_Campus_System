"""Proof explanation and textual synthesis for logical authorization decisions.

Formats recursive proof trees into clear academic sentences detailing rule firings,
axioms, and specific missing premises for failed queries.
"""

from typing import Any, Dict, List, Optional


def format_rule_tag(rule_id: str, rule_source: Optional[str]) -> str:
    """Format a rule ID with its explicit evidence tag (DIAGRAM or DESIGN EXTENSION).

    Args:
        rule_id: Rule identifier (e.g. R1, B1).
        rule_source: Source metadata string from the rule definition.

    Returns:
        Formatted string like 'R1 [DIAGRAM]' or 'B1 [DESIGN EXTENSION]'.
    """
    if rule_source and "DESIGN EXTENSION" in rule_source.upper():
        return f"{rule_id} [DESIGN EXTENSION]"
    if rule_id in {"E1", "E2", "E3", "E4", "B1", "B2"}:
        return f"{rule_id} [DESIGN EXTENSION]"
    return f"{rule_id} [DIAGRAM]"


def explain_proof_tree(proof_tree: Optional[Dict[str, Any]]) -> str:
    """Format a nested proof tree into a readable step-by-step logical explanation.

    Example output:
        "CanBook(DrKhan, Lab1) holds via rule B1 [DESIGN EXTENSION] because
         Instructor(DrKhan, AI) [derived by R2 [DIAGRAM]] and CourseLab(AI, Lab1) [fact]."

    Args:
        proof_tree: Dictionary representation of proof tree from InferenceEngine.

    Returns:
        Human-readable explanation string.
    """
    if not proof_tree:
        return "No proof tree available."

    if proof_tree.get("is_axiom"):
        return f"{proof_tree['fact']} is an established base fact in the knowledge base."

    rule_id = proof_tree.get("rule_id", "UnknownRule")
    rule_source = proof_tree.get("rule_source")
    tagged_rule = format_rule_tag(rule_id, rule_source)

    fact = proof_tree.get("fact", "")
    premises = proof_tree.get("premises", [])

    premise_explanations: List[str] = []
    for p in premises:
        p_fact = p.get("fact", "")
        if p.get("is_axiom"):
            premise_explanations.append(f"{p_fact} [fact]")
        else:
            p_rule = p.get("rule_id", "rule")
            p_src = p.get("rule_source")
            p_tagged = format_rule_tag(p_rule, p_src)
            premise_explanations.append(f"{p_fact} [derived by {p_tagged}]")

    premises_str = " and ".join(premise_explanations)
    return f"{fact} holds via rule {tagged_rule} because {premises_str}."


def explain_failure(query_str: str, missing_premise: Optional[str] = None) -> str:
    """Generate a clear explanation for why a query could not be logically proven.

    Args:
        query_str: The goal predicate string that failed to prove.
        missing_premise: The first unsatisfied premise identified during backward search.

    Returns:
        Clear diagnostic explanation string.
    """
    if missing_premise and missing_premise != query_str:
        return (
            f"Cannot prove {query_str}: Missing required premise '{missing_premise}' "
            f"under the Closed-World Assumption."
        )
    return (
        f"Cannot prove {query_str}: No fact or applicable rule supports this statement "
        f"in the campus knowledge base."
    )
