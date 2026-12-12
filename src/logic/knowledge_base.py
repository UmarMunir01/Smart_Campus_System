"""First-Order Logic Knowledge Base and Authorization Gatekeeper.

Enforces:
1. KB Consistency checks at load (predicates, arities, disjoint role integrity).
2. Closed-World Assumption.
3. Role consistency validation before permission checking.
4. Semantic separation: UsesLab vs. CanBook (no derivation rule connecting them).
5. Sole authorization gatekeeper: authorize(request) returns ApprovalResult.
6. Read-only eligibility_hint(request) returning 0 or 1 without side effects.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.enums import RequestType, Role
from src.common.exceptions import KBConsistencyError
from src.common.models import ApprovalResult, UserRequest
from src.logic.explain import explain_failure, explain_proof_tree, format_rule_tag
from src.logic.inference import InferenceEngine
from src.logic.terms import Predicate, Rule


class KnowledgeBase:
    """Manages first-order logic facts, Horn rules, and role authorization."""

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        """Initialize and validate the knowledge base from JSON.

        Args:
            kb_path: Optional path to knowledge_base.json.

        Returns:
            None.

        Raises:
            KBConsistencyError: If predicate signatures, arities, or role disjointness fail.
        """
        project_root = Path(__file__).resolve().parent.parent.parent
        self.kb_path = kb_path or (project_root / "data" / "knowledge_base.json")

        self.declared_predicates: Dict[str, int] = {}
        self.facts: List[Predicate] = []
        self.rules: List[Rule] = []

        self.load_and_validate_kb()
        self.engine = InferenceEngine(self.facts, self.rules)
        self._verify_entailed_role_disjointness()

    def _record_user_role(
        self, user_roles: Dict[str, str], user: str, role_name: str
    ) -> None:
        """Verify and record a user's role ensuring Student, Staff, and Instructor are disjoint.

        Args:
            user_roles: Mapping of user identifiers to previously recorded role labels.
            user: User identifier string.
            role_name: Role category ('Student', 'Staff', or 'Instructor').

        Returns:
            None.

        Raises:
            KBConsistencyError: If the user holds conflicting roles.
        """
        if user in user_roles and user_roles[user] != role_name:
            raise KBConsistencyError(
                f"Disjoint role violation for user '{user}': "
                f"Cannot hold multiple roles ({user_roles[user]} and {role_name})"
            )
        user_roles[user] = role_name

    def _verify_entailed_role_disjointness(self) -> None:
        """Verify no user ends up holding multiple disjoint roles after forward chaining.

        Args:
            None.

        Returns:
            None.

        Raises:
            KBConsistencyError: If derived facts assign conflicting roles to any user.
        """
        user_roles: Dict[str, str] = {}
        for fact in self.engine.proof_records:
            if fact.name in ("Student", "Staff") and fact.args:
                self._record_user_role(user_roles, fact.args[0], fact.name)
            elif fact.name in ("Instructor", "Teaches") and fact.args:
                self._record_user_role(user_roles, fact.args[0], "Instructor")

    def load_and_validate_kb(self) -> None:
        """Load JSON knowledge base and enforce predicate arity and role disjointness consistency.

        Args:
            None.

        Returns:
            None.

        Raises:
            KBConsistencyError: If any consistency violation or malformed JSON is detected.
        """
        if not self.kb_path.exists():
            raise KBConsistencyError(f"Knowledge base file missing at: {self.kb_path}")
        if self.kb_path.is_dir():
            raise KBConsistencyError(f"Knowledge base path is a directory: {self.kb_path}")

        try:
            with open(self.kb_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise KBConsistencyError(
                f"Failed to parse knowledge base JSON at '{self.kb_path}': {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise KBConsistencyError("Knowledge base JSON root must be an object dictionary.")

        # 1. Load declared predicates and arities
        try:
            preds_data = data.get("predicates", {})
            for name, meta in preds_data.items():
                self.declared_predicates[name] = int(meta["arity"])

            # 2. Load and validate facts
            user_roles: Dict[str, str] = {}
            for f_data in data.get("facts", []):
                p_name = f_data["predicate"]
                args = f_data["args"]
                self._validate_atom_signature(p_name, args, "fact")
                fact = Predicate(p_name, args)
                self.facts.append(fact)

                # Enforce single-role disjointness check at load time
                if p_name in ("Student", "Staff") and args:
                    self._record_user_role(user_roles, args[0], p_name)
                elif p_name in ("Teaches", "Instructor") and args:
                    self._record_user_role(user_roles, args[0], "Instructor")

            # 3. Load and validate rules
            for r_data in data.get("rules", []):
                r_id = r_data["id"]
                head_data = r_data["head"]
                self._validate_atom_signature(
                    head_data["predicate"], head_data["args"], f"rule {r_id} head"
                )
                head = Predicate(head_data["predicate"], head_data["args"])

                body: List[Predicate] = []
                for b_data in r_data.get("body", []):
                    self._validate_atom_signature(
                        b_data["predicate"], b_data["args"], f"rule {r_id} body"
                    )
                    body.append(Predicate(b_data["predicate"], b_data["args"]))

                rule = Rule(
                    rule_id=r_id,
                    head=head,
                    body=body,
                    source=r_data.get("source", "[PDF-DIAGRAM]"),
                    description=r_data.get("description", ""),
                )
                self.rules.append(rule)
        except KBConsistencyError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise KBConsistencyError(
                f"Malformed knowledge base schema in '{self.kb_path}': {exc}"
            ) from exc

    def _validate_atom_signature(
        self, predicate_name: str, args: List[str], context: str
    ) -> None:
        """Verify that a predicate is declared and has matching arity.

        Args:
            predicate_name: Name of predicate to check.
            args: Argument list.
            context: Context string for error messages.

        Returns:
            None.

        Raises:
            KBConsistencyError: If undeclared or arity mismatch occurs.
        """
        if predicate_name not in self.declared_predicates:
            raise KBConsistencyError(
                f"Undeclared predicate '{predicate_name}' used in {context}."
            )
        expected_arity = self.declared_predicates[predicate_name]
        if len(args) != expected_arity:
            raise KBConsistencyError(
                f"Arity mismatch for predicate '{predicate_name}' in {context}: "
                f"expected {expected_arity}, got {len(args)}"
            )

    def verify_role_consistency(self, user_id: str, claimed_role: Role) -> Tuple[bool, str]:
        """Check if user exists in the KB and matches their claimed role before checking permissions.

        Args:
            user_id: ID of the user.
            claimed_role: Role enum claimed in the request.

        Returns:
            Tuple of (is_consistent: bool, explanation_string).
        """
        # A user must exist under some role predicate
        is_student = self.engine.entails(Predicate("Student", [user_id]))
        is_staff = self.engine.entails(Predicate("Staff", [user_id]))

        # An instructor is established if Teaches(user, course) or Instructor(user, course) is entailed
        is_instructor = any(
            f.name == "Instructor" and f.args[0] == user_id
            for f in self.engine.proof_records
        ) or any(
            f.name == "Teaches" and f.args[0] == user_id
            for f in self.engine.proof_records
        )

        user_exists = is_student or is_staff or is_instructor
        if not user_exists:
            return (
                False,
                f"Unknown user '{user_id}': User has no record or registration in the campus knowledge base.",
            )

        if claimed_role == Role.STUDENT:
            if not is_student:
                actual = "Instructor" if is_instructor else "Staff"
                return (
                    False,
                    f"Role mismatch: User '{user_id}' claimed role 'student', but records establish role as '{actual}'.",
                )
        elif claimed_role == Role.INSTRUCTOR:
            if not is_instructor:
                actual = "Student" if is_student else "Staff"
                return (
                    False,
                    f"Role mismatch: User '{user_id}' claimed role 'instructor', but records establish role as '{actual}'.",
                )
        elif claimed_role == Role.STAFF:
            if not is_staff:
                actual = "Student" if is_student else "Instructor"
                return (
                    False,
                    f"Role mismatch: User '{user_id}' claimed role 'staff', but records establish role as '{actual}'.",
                )

        return True, "User identity and claimed role verified."

    def eligibility_hint(self, request: UserRequest) -> int:
        """Provide a read-only advisory hint (0 or 1) for the ANN feature vector.

        CRITICAL INTEGRITY RULES:
        - Performs NO authorization.
        - Produces NO ApprovalResult object.
        - Has zero side-effects on KB state.

        Args:
            request: Validated UserRequest instance.

        Returns:
            1 if relevant registration/booking rule is entailed, 0 otherwise.
        """
        user_id = request.user_id

        if request.request_type == RequestType.URGENT_SERVICE_REQUEST:
            query = Predicate("RegisteredUser", [user_id])
            return 1 if self.engine.entails(query) else 0

        elif request.request_type == RequestType.FULL_SERVICE_REQUEST:
            if request.resource_id:
                query = Predicate("CanBook", [user_id, request.resource_id])
                return 1 if self.engine.entails(query) else 0

        return 0

    def authorize(self, request: UserRequest) -> ApprovalResult:
        """Sole authorization decision gatekeeper. Validates request and returns an ApprovalResult.

        CRITICAL NON-NEGOTIABLE RULE 3:
        Logic/KB is the ONLY authorization gatekeeper.
        If a request is not allowed, execution stops and rejection is explained.
        Never reads ANN output or ANN feature vector.

        Args:
            request: Validated UserRequest instance.

        Returns:
            ApprovalResult dataclass containing approval flag, explanation, and proof tree.
        """
        user_id = request.user_id
        claimed_role = request.role
        req_type = request.request_type

        # 1. First run user existence and role-consistency verification
        role_ok, role_msg = self.verify_role_consistency(user_id, claimed_role)
        if not role_ok:
            res = ApprovalResult(
                approved=False,
                query=f"RoleVerification({user_id}, {claimed_role.value})",
                explanation=role_msg,
                proof_tree=None,
                missing_premise=role_msg,
                applied_rules=[],
                user_id=user_id,
                resource_id=request.resource_id,
            )
            res._issued_by_authorize = True
            return res

        # 2. Determine target query based on request type
        target_predicate: Optional[Predicate] = None

        if req_type == RequestType.ELIGIBILITY_CHECK:
            course = request.course_id or "AI"
            target_predicate = Predicate("Eligible", [user_id, course])

        elif req_type in (RequestType.BOOKING_OR_SCHEDULING, RequestType.FULL_SERVICE_REQUEST):
            resource = request.resource_id or "Lab1"
            target_predicate = Predicate("CanBook", [user_id, resource])

        elif req_type == RequestType.URGENT_SERVICE_REQUEST:
            target_predicate = Predicate("MayRequestUrgentService", [user_id])

        else:
            res = ApprovalResult(
                approved=True,
                query=f"PassThrough({req_type.value})",
                explanation=f"Request type '{req_type.value}' does not require logical gatekeeping.",
                proof_tree=None,
                missing_premise=None,
                applied_rules=[],
                user_id=user_id,
                resource_id=request.resource_id,
            )
            res._issued_by_authorize = True
            return res

        # 3. Check entailment via Forward Chaining proof tree or Backward Chaining search
        query_str = repr(target_predicate)

        if self.engine.entails(target_predicate):
            proof_tree = self.engine.get_proof_tree(target_predicate)
            explanation = explain_proof_tree(proof_tree)

            # Collect rule IDs used in the proof tree
            applied_rules = []
            def collect_rules(tree: Optional[Dict[str, Any]]) -> None:
                """Recursively extract rule IDs from a proof tree structure.

                Args:
                    tree: Proof tree dictionary.

                Returns:
                    None.
                """
                if tree and tree.get("rule_id"):
                    applied_rules.append(tree["rule_id"])
                for sub in tree.get("premises", []) if tree else []:
                    collect_rules(sub)
            collect_rules(proof_tree)

            res = ApprovalResult(
                approved=True,
                query=query_str,
                explanation=explanation,
                proof_tree=proof_tree,
                missing_premise=None,
                applied_rules=applied_rules,
                user_id=user_id,
                resource_id=request.resource_id,
            )
            res._issued_by_authorize = True
            return res
        else:
            # Backward chain to identify the specific missing premise
            proved, _, missing_premise = self.engine.backward_chain(target_predicate)
            explanation = explain_failure(query_str, missing_premise)

            # Explanatory note only when UsesLab holds for Booking/Full denial (never alters decision)
            if req_type in (RequestType.BOOKING_OR_SCHEDULING, RequestType.FULL_SERVICE_REQUEST):
                uses_pred = Predicate("UsesLab", [user_id, request.resource_id or "Lab1"])
                if self.engine.entails(uses_pred):
                    uses_tree = self.engine.get_proof_tree(uses_pred) or {}
                    rule_tag = format_rule_tag(
                        uses_tree.get("rule_id", "R3"),
                        uses_tree.get("rule_source"),
                    )
                    explanation += (
                        f"\nUser may USE this resource (via {rule_tag}) "
                        f"but is not authorized to BOOK it."
                    )

            res = ApprovalResult(
                approved=False,
                query=query_str,
                explanation=explanation,
                proof_tree=None,
                missing_premise=missing_premise,
                applied_rules=[],
                user_id=user_id,
                resource_id=request.resource_id,
            )
            res._issued_by_authorize = True
            return res
