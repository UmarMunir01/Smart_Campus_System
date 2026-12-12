"""Inference engine implementing Forward and Backward Chaining over Horn clauses.

Forward chaining derives all entailed ground facts to a fixpoint while tracking
derivation trees. Backward chaining performs goal-directed proofs and pinpoints
the first unprovable premise for failed queries.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

from src.logic.terms import Predicate, Rule, unify


def match_premises(
    premises: List[Predicate],
    known_facts: Set[Predicate],
    theta: Optional[Dict[str, str]] = None,
) -> List[Tuple[Dict[str, str], List[Predicate]]]:
    """Find all substitutions satisfying a list of antecedent premises against known facts.

    Args:
        premises: List of atomic premises to satisfy.
        known_facts: Set of currently known ground facts.
        theta: Current substitution bindings (default empty dict).

    Returns:
        List of tuples: (successful_substitution_dict, list_of_matched_ground_facts).
    """
    if theta is None:
        theta = {}

    if not premises:
        return [(theta, [])]

    first_premise = premises[0]
    rest_premises = premises[1:]

    subst_premise = first_premise.substitute(theta)
    results: List[Tuple[Dict[str, str], List[Predicate]]] = []

    for fact in known_facts:
        new_theta = unify(subst_premise, fact, dict(theta))
        if new_theta is not None:
            rest_matches = match_premises(rest_premises, known_facts, new_theta)
            for r_theta, r_facts in rest_matches:
                results.append((r_theta, [fact] + r_facts))

    return results


class InferenceEngine:
    """Performs forward deduction to fixpoint and backward goal-directed proofs."""

    def __init__(self, facts: List[Predicate], rules: List[Rule]) -> None:
        """Initialize engine with base facts and Horn rules.

        Args:
            facts: Initial ground facts from knowledge base.
            rules: Definite Horn rules for deductive reasoning.

        Returns:
            None.
        """
        self.base_facts = set(facts)
        self.rules = list(rules)
        self.derived_facts: Set[Predicate] = set()
        self.proof_records: Dict[Predicate, Dict[str, Any]] = {}
        self.run_forward_chaining()

    def run_forward_chaining(self) -> Set[Predicate]:
        """Derive all entailed ground facts to a fixpoint, recording rule lineage.

        Args:
            None.

        Returns:
            Set of all known and entailed ground predicates.
        """
        known_facts: Set[Predicate] = set(self.base_facts)

        # Base facts have axiom proof trees
        for fact in self.base_facts:
            self.proof_records[fact] = {
                "fact": fact,
                "is_axiom": True,
                "rule_id": None,
                "premises": [],
            }

        added = True
        while added:
            added = False
            for rule in self.rules:
                matches = match_premises(rule.body, known_facts)
                for theta, matched_premises in matches:
                    head_inst = rule.head.substitute(theta)
                    if head_inst.is_ground() and head_inst not in known_facts:
                        known_facts.add(head_inst)
                        self.derived_facts.add(head_inst)
                        self.proof_records[head_inst] = {
                            "fact": head_inst,
                            "is_axiom": False,
                            "rule_id": rule.rule_id,
                            "rule": rule,
                            "premises": matched_premises,
                        }
                        added = True

        return known_facts

    def entails(self, query: Predicate) -> bool:
        """Check if a ground query predicate is entailed under the Closed-World Assumption.

        Args:
            query: Ground predicate to query.

        Returns:
            True if the query is in the fixpoint fact set, False otherwise.
        """
        return query in self.proof_records

    def get_proof_tree(self, fact: Predicate) -> Optional[Dict[str, Any]]:
        """Retrieve recursive proof tree dictionary for an entailed ground fact.

        Args:
            fact: Entailed ground fact.

        Returns:
            Nested proof tree dictionary or None if unprovable.
        """
        if fact not in self.proof_records:
            return None

        record = self.proof_records[fact]
        if record["is_axiom"]:
            return {
                "fact": repr(fact),
                "is_axiom": True,
                "rule_id": None,
                "premises": [],
            }

        premises_trees = [
            self.get_proof_tree(p) for p in record["premises"]
        ]
        return {
            "fact": repr(fact),
            "is_axiom": False,
            "rule_id": record["rule_id"],
            "rule_description": record["rule"].description,
            "rule_source": record["rule"].source,
            "premises": [t for t in premises_trees if t is not None],
        }

    def backward_chain(
        self, query: Predicate, depth: int = 0, max_depth: int = 10
    ) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
        """Prove a goal using backward chaining, identifying the first unprovable premise on failure.

        Supports unifying variables in rule bodies against known/derived facts and selects
        the missing premise from the rule branch that matched the deepest number of premises.

        Args:
            query: Target goal predicate.
            depth: Current recursion depth.
            max_depth: Maximum recursion depth to prevent infinite loops.

        Returns:
            Tuple of (proved: bool, proof_tree_dict_or_None, first_missing_premise_string_or_None).
        """
        if depth > max_depth:
            return False, None, f"Max depth exceeded trying to prove {query}"

        # 1. Base case: goal unifies directly with a base axiom
        for fact in self.base_facts:
            if fact == query:
                return (
                    True,
                    {"fact": repr(query), "is_axiom": True, "premises": []},
                    None,
                )

        # 2. Check rules whose head unifies with the query
        best_failed_depth = -1
        best_missing: Optional[str] = None

        for rule in self.rules:
            theta = unify(rule.head, query)
            if theta is None:
                continue

            # Recursively resolve body premises sequentially, propagating variable bindings
            proved, sub_proofs, matched_count, branch_missing = self._prove_body(
                rule.body, theta, depth + 1, max_depth
            )

            if proved:
                return (
                    True,
                    {
                        "fact": repr(query),
                        "is_axiom": False,
                        "rule_id": rule.rule_id,
                        "rule_description": rule.description,
                        "premises": sub_proofs,
                    },
                    None,
                )

            if matched_count > best_failed_depth and branch_missing is not None:
                best_failed_depth = matched_count
                best_missing = branch_missing

        if best_missing is None:
            best_missing = repr(query)

        return False, None, best_missing

    def _prove_body(
        self,
        body: List[Predicate],
        theta: Dict[str, str],
        depth: int,
        max_depth: int,
    ) -> Tuple[bool, List[Dict[str, Any]], int, Optional[str]]:
        """Recursively prove a conjunction of rule premises while propagating substitutions.

        Args:
            body: Remaining list of premise predicates to satisfy.
            theta: Current variable substitution mapping.
            depth: Current recursion depth.
            max_depth: Maximum recursion depth.

        Returns:
            Tuple of (all_proved, sub_proof_trees, matched_count, missing_premise).
        """
        if not body:
            return True, [], 0, None

        first_atom = body[0].substitute(theta)
        rest_atoms = body[1:]

        # If first_atom contains free variables, try unifying against all derived/base facts
        if not first_atom.is_ground():
            best_matched = -1
            best_missing: Optional[str] = None
            for known_fact in self.proof_records:
                new_theta = unify(first_atom, known_fact, dict(theta))
                if new_theta is not None:
                    first_tree = self.get_proof_tree(known_fact)
                    rest_ok, rest_trees, rest_matched, rest_missing = self._prove_body(
                        rest_atoms, new_theta, depth, max_depth
                    )
                    if rest_ok:
                        trees = [first_tree] + rest_trees if first_tree else rest_trees
                        return True, trees, 1 + len(rest_atoms), None
                    if 1 + rest_matched > best_matched:
                        best_matched = 1 + rest_matched
                        best_missing = rest_missing
            return (
                False,
                [],
                max(0, best_matched),
                best_missing or repr(first_atom),
            )

        # Ground subgoal: prove recursively
        sub_proved, sub_tree, sub_missing = self.backward_chain(
            first_atom, depth, max_depth
        )
        if not sub_proved:
            return False, [], 0, sub_missing or repr(first_atom)

        rest_ok, rest_trees, rest_matched, rest_missing = self._prove_body(
            rest_atoms, theta, depth, max_depth
        )
        if rest_ok:
            trees = [sub_tree] + rest_trees if sub_tree else rest_trees
            return True, trees, 1 + len(rest_atoms), None

        return False, [], 1 + rest_matched, rest_missing
