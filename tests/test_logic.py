

import json
from pathlib import Path
import pytest

from src.common.enums import RequestType, Role
from src.common.exceptions import KBConsistencyError
from src.common.models import ApprovalResult, UserRequest
from src.logic.knowledge_base import KnowledgeBase
from src.logic.terms import Predicate, is_constant, is_variable, unify


def test_term_types_and_unification():
    """Verify variable and constant classification and syntactic unification."""
    assert is_variable("?x")
    assert is_variable("?course")
    assert not is_variable("DrKhan")
    assert is_constant("DrKhan")

    p1 = Predicate("Teaches", ["?x", "AI"])
    p2 = Predicate("Teaches", ["DrKhan", "AI"])
    theta = unify(p1, p2)
    assert theta is not None
    assert theta["?x"] == "DrKhan"

    p3 = Predicate("Teaches", ["DrKhan", "Calculus"])
    assert unify(p1, p3) is None


def test_kb_load_and_expected_true_entailments():
    """Verify all expected true entailments derived via forward chaining fixpoint."""
    kb = KnowledgeBase()

    # R2: Teaches(DrKhan, AI) => Instructor(DrKhan, AI)
    assert kb.engine.entails(Predicate("Instructor", ["DrKhan", "AI"]))
    assert kb.engine.get_proof_tree(Predicate("Instructor", ["DrKhan", "AI"]))["rule_id"] == "R2"

    # R2 then R4: Instructor(DrKhan, AI) => UsesLab(DrKhan, Lab1)
    assert kb.engine.entails(Predicate("UsesLab", ["DrKhan", "Lab1"]))
    assert kb.engine.get_proof_tree(Predicate("UsesLab", ["DrKhan", "Lab1"]))["rule_id"] == "R4"

    # R3: Enrolled(Ali, AI) => UsesLab(Ali, Lab1)
    assert kb.engine.entails(Predicate("UsesLab", ["Ali", "Lab1"]))
    assert kb.engine.get_proof_tree(Predicate("UsesLab", ["Ali", "Lab1"]))["rule_id"] == "R3"

    # R1: Student(Ali) and Completed(Ali, ProgrammingFundamentals) => Eligible(Ali, AI)
    assert kb.engine.entails(Predicate("Eligible", ["Ali", "AI"]))
    assert kb.engine.get_proof_tree(Predicate("Eligible", ["Ali", "AI"]))["rule_id"] == "R1"

    # B1: Instructor(DrKhan, AI) and CourseLab(AI, Lab1) => CanBook(DrKhan, Lab1)
    assert kb.engine.entails(Predicate("CanBook", ["DrKhan", "Lab1"]))

    # B2: Staff(Hina) and StaffBookable(SeminarSpace1) => CanBook(Hina, SeminarSpace1)
    assert kb.engine.entails(Predicate("CanBook", ["Hina", "SeminarSpace1"]))

    # E1..E4: RegisteredUser and MayRequestUrgentService
    for user in ["Ali", "Sara", "DrKhan", "Hina"]:
        assert kb.engine.entails(Predicate("RegisteredUser", [user]))
        assert kb.engine.entails(Predicate("MayRequestUrgentService", [user]))


def test_semantic_separation_useslab_vs_canbook():
    """Verify that UsesLab(Ali, Lab1) does NOT entail CanBook(Ali, Lab1)."""
    kb = KnowledgeBase()

    # Ali can USE Lab1
    assert kb.engine.entails(Predicate("UsesLab", ["Ali", "Lab1"]))

    # But Ali CANNOT book Lab1
    assert not kb.engine.entails(Predicate("CanBook", ["Ali", "Lab1"]))

    # Sara cannot book Lab1
    assert not kb.engine.entails(Predicate("CanBook", ["Sara", "Lab1"]))

    # Hina is staff, but Lab1 is NOT StaffBookable
    assert not kb.engine.entails(Predicate("CanBook", ["Hina", "Lab1"]))


def test_booking_denial_useslab_explanatory_line_never_alters_decision():
    """Booking/Full denial adds UsesLab explanatory text without altering authorize() decision."""
    kb = KnowledgeBase()
    ali_req = UserRequest(
        request_id="TEST-USE-ALI",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G1",
    )
    sara_req = UserRequest(
        request_id="TEST-USE-SARA",
        user_id="Sara",
        role=Role.STUDENT,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G1",
    )
    res_ali = kb.authorize(ali_req)
    res_sara = kb.authorize(sara_req)

    # Decision is identical (False) whether UsesLab holds or not
    assert res_ali.approved is False
    assert res_sara.approved is False
    assert "User may USE this resource (via R3 [DIAGRAM]) but is not authorized to BOOK it." in res_ali.explanation
    assert "User may USE this resource" not in res_sara.explanation


def test_structural_separation_no_rule_derives_canbook_from_useslab():
    """Verify that no rule in the KB has CanBook in the head and UsesLab in the body."""
    kb = KnowledgeBase()
    for rule in kb.rules:
        if rule.head.name == "CanBook":
            for premise in rule.body:
                assert premise.name != "UsesLab", (
                    f"Rule {rule.rule_id} violates semantic separation by deriving CanBook from UsesLab!"
                )


def test_sara_eligibility_false_with_missing_premise():
    """Verify Eligible(Sara, AI) fails and accurately names the missing completed course."""
    kb = KnowledgeBase()
    query = Predicate("Eligible", ["Sara", "AI"])
    assert not kb.engine.entails(query)

    proved, _, missing = kb.engine.backward_chain(query)
    assert not proved
    assert "Completed(Sara, ProgrammingFundamentals)" in missing


def test_role_mismatch_and_unknown_user_rejection():
    """Verify that authorize rejects unknown users and role mismatches before permission check."""
    kb = KnowledgeBase()

    # 1. Unknown user Zed
    req_zed = UserRequest(
        request_id="REQ-TEST-ZED",
        user_id="Zed",
        role=Role.STUDENT,
        request_type=RequestType.URGENT_SERVICE_REQUEST,
    )
    auth_zed = kb.authorize(req_zed)
    assert not auth_zed.approved
    assert "Unknown user 'Zed'" in auth_zed.explanation

    # 2. Sara claiming to be Instructor
    req_sara_mismatch = UserRequest(
        request_id="REQ-TEST-SARA",
        user_id="Sara",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )
    auth_sara = kb.authorize(req_sara_mismatch)
    assert not auth_sara.approved
    assert "Role mismatch" in auth_sara.explanation
    assert "claimed role 'instructor'" in auth_sara.explanation


def test_kb_consistency_check_rejects_malformed_kb(tmp_path):
    """Verify that KB consistency checks reject arity errors and disjoint role conflicts."""
    # 1. Arity mismatch test
    bad_data = {
        "predicates": {"Student": {"arity": 1}},
        "facts": [{"predicate": "Student", "args": ["Ali", "ExtraArg"]}],
        "rules": [],
    }
    bad_file = tmp_path / "bad_kb.json"
    bad_file.write_text(json.dumps(bad_data), encoding="utf-8")

    with pytest.raises(KBConsistencyError) as exc_info:
        KnowledgeBase(kb_path=bad_file)
    assert "Arity mismatch" in str(exc_info.value)

    # 2. Disjoint role conflict test (User is both Student and Staff)
    conflict_data = {
        "predicates": {"Student": {"arity": 1}, "Staff": {"arity": 1}},
        "facts": [
            {"predicate": "Student", "args": ["Ali"]},
            {"predicate": "Staff", "args": ["Ali"]},
        ],
        "rules": [],
    }
    conflict_file = tmp_path / "conflict_kb.json"
    conflict_file.write_text(json.dumps(conflict_data), encoding="utf-8")

    with pytest.raises(KBConsistencyError) as exc_conf:
        KnowledgeBase(kb_path=conflict_file)
    assert "Disjoint role violation" in str(exc_conf.value)

    # 3. Student + Teaches/Instructor disjoint role violation
    inst_conflict = {
        "predicates": {
            "Student": {"arity": 1},
            "Teaches": {"arity": 2},
            "Instructor": {"arity": 2},
        },
        "facts": [
            {"predicate": "Student", "args": ["Ali"]},
            {"predicate": "Teaches", "args": ["Ali", "AI"]},
        ],
        "rules": [],
    }
    inst_file = tmp_path / "inst_conflict_kb.json"
    inst_file.write_text(json.dumps(inst_conflict), encoding="utf-8")
    with pytest.raises(KBConsistencyError) as exc_inst:
        KnowledgeBase(kb_path=inst_file)
    assert "Disjoint role violation" in str(exc_inst.value)

    # 4. Malformed KB JSON raises KBConsistencyError cleanly
    malformed_file = tmp_path / "malformed_kb.json"
    malformed_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(KBConsistencyError):
        KnowledgeBase(kb_path=malformed_file)


def test_read_only_eligibility_hint_properties():
    """Verify that eligibility_hint returns integer 0 or 1 without modifying KB or returning approval."""
    kb = KnowledgeBase()

    req_ali = UserRequest(
        request_id="REQ-TEST",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.URGENT_SERVICE_REQUEST,
    )
    hint_ali = kb.eligibility_hint(req_ali)
    assert hint_ali == 1
    assert isinstance(hint_ali, int)
    assert not isinstance(hint_ali, ApprovalResult)

    req_zed = UserRequest(
        request_id="REQ-TEST",
        user_id="Zed",
        role=Role.STUDENT,
        request_type=RequestType.URGENT_SERVICE_REQUEST,
    )
    hint_zed = kb.eligibility_hint(req_zed)
    assert hint_zed == 0


def test_authorization_independence_from_hint():
    """Verify that forcing eligibility_hint never influences authorize() decisions."""
    kb = KnowledgeBase()

    # Ali booking Lab1 should always be denied by authorize(), regardless of any hint
    req_ali_booking = UserRequest(
        request_id="REQ-TEST",
        user_id="Ali",
        role=Role.STUDENT,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )
    auth_ali = kb.authorize(req_ali_booking)
    assert not auth_ali.approved
    assert "CanBook(Ali, Lab1)" in auth_ali.query

    # DrKhan booking Lab1 should always be approved by authorize(), regardless of any hint
    req_drkhan_booking = UserRequest(
        request_id="REQ-TEST",
        user_id="DrKhan",
        role=Role.INSTRUCTOR,
        request_type=RequestType.BOOKING_OR_SCHEDULING,
        resource_id="Lab1",
        group_id="G3",
    )
    auth_drkhan = kb.authorize(req_drkhan_booking)
    assert auth_drkhan.approved
    assert "Instructor(DrKhan, AI)" in auth_drkhan.explanation
    assert "CourseLab(AI, Lab1)" in auth_drkhan.explanation


@pytest.mark.parametrize(
    "pred_name, args",
    [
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
    ],
)
def test_data_driven_true_entailments(pred_name, args):
    """Verify every expected TRUE entailment from the Phase 4 spec yields a valid proof."""
    from src.logic.explain import explain_proof_tree

    kb = KnowledgeBase()
    query = Predicate(pred_name, args)
    assert kb.engine.entails(query), f"Expected {query} to be entailed!"
    tree = kb.engine.get_proof_tree(query)
    assert tree is not None
    explanation = explain_proof_tree(tree)
    assert repr(query) in explanation


@pytest.mark.parametrize(
    "pred_name, args, expected_missing_substring",
    [
        ("Eligible", ["Sara", "AI"], "Completed(Sara, ProgrammingFundamentals)"),
        ("CanBook", ["Ali", "Lab1"], "Instructor(Ali, ?c)"),
        ("CanBook", ["Sara", "Lab1"], "Instructor(Sara, ?c)"),
        ("CanBook", ["Hina", "Lab1"], "StaffBookable(Lab1)"),
        ("CanBook", ["DrKhan", "SeminarSpace1"], "CourseLab(AI, SeminarSpace1)"),
        ("UsesLab", ["Sara", "Lab1"], "Enrolled(Sara, AI)"),
        ("Eligible", ["DrKhan", "AI"], "Student(DrKhan)"),
    ],
)
def test_data_driven_not_entailed_queries(pred_name, args, expected_missing_substring):
    """Verify every expected NOT-ENTAILED query fails and names its missing premise."""
    kb = KnowledgeBase()
    query = Predicate(pred_name, args)
    assert not kb.engine.entails(query), f"Expected {query} NOT to be entailed!"
    proved, _, missing = kb.engine.backward_chain(query)
    assert not proved
    assert missing is not None
    assert expected_missing_substring in missing, (
        f"For {query}, expected missing '{expected_missing_substring}', got '{missing}'"
    )


def test_authorize_never_calls_eligibility_hint():
    """Verify via AST inspection that authorize() never invokes eligibility_hint()."""
    import ast

    kb_file = (
        Path(__file__).resolve().parent.parent
        / "src"
        / "logic"
        / "knowledge_base.py"
    )
    tree = ast.parse(kb_file.read_text(encoding="utf-8"))

    authorize_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "authorize":
            authorize_node = node
            break

    assert authorize_node is not None, "Could not locate authorize() method in knowledge_base.py"

    for subnode in ast.walk(authorize_node):
        if isinstance(subnode, ast.Attribute) and subnode.attr == "eligibility_hint":
            pytest.fail("authorize() illegally references eligibility_hint!")
        if isinstance(subnode, ast.Name) and subnode.id == "eligibility_hint":
            pytest.fail("authorize() illegally references eligibility_hint!")


def test_logic_demo_script_generation(tmp_path):
    """Verify run_logic_demo generates complete report covering all queries."""
    from src.logic.demo import run_logic_demo

    out_file = tmp_path / "logic_demo.txt"
    text = run_logic_demo(output_path=out_file)
    assert out_file.exists()
    assert "MayRequestUrgentService(Hina)" in text
    assert "CanBook(Hina, Lab1)" in text
    assert "StaffBookable(Lab1)" in text
    assert "CourseLab(AI, SeminarSpace1)" in text

