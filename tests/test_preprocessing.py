"""Phase 2 Input and Preprocessing test suite.

Verifies:
1. Valid and invalid cases for every field and request type.
2. Normalization and alias resolution (case, whitespace, enums).
3. Rejection of a 'room' field if supplied.
4. Rejection of 'destination' in Full_Service_Request.
5. 7-dimensional feature vector ordering, range [0.0..1.0], and scaling.
6. Feature vector built ONLY for Urgent and Full requests (None for others).
7. Feature distance for Full_Service_Request uses resource's home_location.
8. Read-only eligibility hint integration.
9. All sample scenario files validate cleanly; invalid samples fail as expected.
"""

import json
from pathlib import Path
import pytest

from src.common.enums import RequestType, Role, RouteMode, ServiceType
from src.common.exceptions import UnknownLocationError, ValidationError
from src.preprocessing.feature_builder import (
    build_feature_vector,
    compute_euclidean_distance,
    compute_max_pairwise_distance,
)
from src.preprocessing.normalizer import (
    canonicalize_location_name,
    clean_string,
    normalize_request_payload,
)
from src.preprocessing.validator import (
    load_valid_graph_nodes,
    load_valid_resources,
    validate_request,
)


def test_clean_string():
    """Verify that clean_string strips whitespace and returns None for empty strings."""
    assert clean_string("  hello  ") == "hello"
    assert clean_string("") is None
    assert clean_string("   ") is None
    assert clean_string(None) is None


def test_canonicalize_location_name():
    """Verify location string normalization against graph nodes."""
    nodes = {"Main_Gate": {}, "AI_Lab": {}, "Student_Services": {}}
    assert canonicalize_location_name("main gate", nodes) == "Main_Gate"
    assert canonicalize_location_name("MAIN_GATE", nodes) == "Main_Gate"
    assert canonicalize_location_name("ai_lab", nodes) == "AI_Lab"
    assert canonicalize_location_name("student services", nodes) == "Student_Services"


def test_normalize_request_payload():
    """Verify normalization of roles, request types, slots, and group IDs."""
    raw = {
        "user_id": " Ali ",
        "role": " STUDENT ",
        "request_type": " navigation only ",
        "origin": " main gate ",
        "destination": " ai lab ",
        "group_id": " g3 ",
        "preferred_slot": " t2 ",
    }
    norm = normalize_request_payload(raw, {"Main_Gate": {}, "AI_Lab": {}})
    assert norm["user_id"] == "Ali"
    assert norm["role"] == "student"
    assert norm["request_type"] == "Navigation_Only"
    assert norm["origin"] == "Main_Gate"
    assert norm["destination"] == "AI_Lab"
    assert norm["group_id"] == "G3"
    assert norm["preferred_slot"] == "T2"


def test_validate_navigation_request_success():
    """Verify valid Navigation_Only request passes validation."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Navigation_Only",
        "origin": "Main_Gate",
        "destination": "AI_Lab",
        "route_mode": "fewest_stops",
    }
    req = validate_request(payload)
    assert req.user_id == "Ali"
    assert req.role == Role.STUDENT
    assert req.request_type == RequestType.NAVIGATION_ONLY
    assert req.origin == "Main_Gate"
    assert req.destination == "AI_Lab"
    assert req.route_mode == RouteMode.FEWEST_STOPS


def test_validate_eligibility_request_success():
    """Verify valid Eligibility_Check request passes validation."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Eligibility_Check",
        "course_id": "AI",
    }
    req = validate_request(payload)
    assert req.user_id == "Ali"
    assert req.course_id == "AI"
    assert req.request_type == RequestType.ELIGIBILITY_CHECK


def test_validate_booking_request_success():
    """Verify valid Booking_or_Scheduling request passes validation."""
    payload = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
        "preferred_slot": "T2",
    }
    req = validate_request(payload)
    assert req.resource_id == "Lab1"
    assert req.group_id == "G3"
    assert req.preferred_slot == "T2"


def test_validate_urgent_request_success():
    """Verify valid Urgent_Service_Request passes validation without destination and derives resource_id."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
    }
    req = validate_request(payload)
    assert req.service_type == ServiceType.MEDICAL
    assert req.resource_id == "MedicalSupport1"
    assert req.destination is None
    assert req.route_mode == RouteMode.SHORTEST_DISTANCE
    assert req.severity == 5
    assert req.time_sensitivity == 5
    assert req.crowd_level == 2


def test_urgent_derives_resource_id_from_service_type():
    """Verify Urgent_Service_Request derives resource_id for medical, security, and facilities."""
    mapping = [
        ("medical", "MedicalSupport1"),
        ("security", "SecuritySupport1"),
        ("facilities", "FacilitiesSupport1"),
    ]
    for svc, expected_res in mapping:
        req = validate_request({
            "user_id": "Ali",
            "role": "student",
            "request_type": "Urgent_Service_Request",
            "service_type": svc,
            "severity": 4,
            "time_sensitivity": 4,
            "crowd_level": 2,
            "origin": "Hostel",
        })
        assert req.resource_id == expected_res


def test_urgent_accepts_optional_route_mode():
    """Verify Urgent_Service_Request accepts optional route_mode (fewest_stops or shortest_distance)."""
    req_bfs = validate_request({
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
        "route_mode": "fewest_stops",
    })
    assert req_bfs.route_mode == RouteMode.FEWEST_STOPS

    req_default = validate_request({
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
    })
    assert req_default.route_mode == RouteMode.SHORTEST_DISTANCE


def test_validate_booking_with_route_guidance():
    """Verify Booking_or_Scheduling with route_guidance=True requires origin and rejects non-booleans."""
    payload_ok = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
        "route_guidance": True,
        "origin": "Main_Gate",
    }
    req_ok = validate_request(payload_ok)
    assert req_ok.route_guidance is True
    assert req_ok.origin == "Main_Gate"

    payload_missing_origin = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
        "route_guidance": True,
    }
    with pytest.raises(ValidationError) as exc_info:
        validate_request(payload_missing_origin)
    assert "origin" in str(exc_info.value).lower()

    for bad_val in ["yes", "true", 1, 0, []]:
        payload_bad_rg = {
            "user_id": "DrKhan",
            "role": "instructor",
            "request_type": "Booking_or_Scheduling",
            "resource_id": "Lab1",
            "group_id": "G3",
            "route_guidance": bad_val,
            "origin": "Main_Gate",
        }
        with pytest.raises(ValidationError) as exc_bad:
            validate_request(payload_bad_rg)
        assert "boolean" in str(exc_bad.value).lower()


def test_validate_full_service_request_success():
    """Verify valid Full_Service_Request passes validation without destination."""
    payload = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Full_Service_Request",
        "resource_id": "Lab1",
        "group_id": "G3",
        "preferred_slot": "T2",
        "severity": 3,
        "time_sensitivity": 3,
        "crowd_level": 3,
        "origin": "Main_Gate",
    }
    req = validate_request(payload)
    assert req.destination is None
    assert req.resource_id == "Lab1"


def test_rejection_of_room_field():
    """Verify that specifying a 'room' field raises a ValidationError."""
    payload = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
        "room": "AI_Lab_Room_1",
    }
    with pytest.raises(ValidationError) as exc_info:
        validate_request(payload)
    assert "room" in str(exc_info.value).lower()
    assert "exclusively by csp" in str(exc_info.value).lower()


def test_rejection_of_destination_in_full_and_urgent_service():
    """Verify that specifying 'destination' in Full_Service_Request or Urgent_Service_Request raises ValidationError."""
    payload_full = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Full_Service_Request",
        "resource_id": "Lab1",
        "group_id": "G3",
        "severity": 3,
        "time_sensitivity": 3,
        "crowd_level": 3,
        "origin": "Main_Gate",
        "destination": "AI_Lab",
    }
    with pytest.raises(ValidationError) as exc_full:
        validate_request(payload_full)
    assert "destination" in str(exc_full.value).lower()

    payload_urgent = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
        "destination": "Medical_Center",
    }
    with pytest.raises(ValidationError) as exc_urg:
        validate_request(payload_urgent)
    assert "destination" in str(exc_urg.value).lower()


def test_rejection_of_unknown_location():
    """Verify that unknown campus locations raise UnknownLocationError."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Navigation_Only",
        "origin": "Moon_Base",
        "destination": "AI_Lab",
    }
    with pytest.raises(UnknownLocationError) as exc_info:
        validate_request(payload)
    assert "Moon_Base" in str(exc_info.value)


def test_rejection_of_invalid_role():
    """Verify that roles outside student/instructor/staff raise ValidationError."""
    payload = {
        "user_id": "Ali",
        "role": "janitor",
        "request_type": "Navigation_Only",
        "origin": "Main_Gate",
        "destination": "AI_Lab",
    }
    with pytest.raises(ValidationError) as exc_info:
        validate_request(payload)
    assert "role" in str(exc_info.value).lower()


def test_rejection_of_out_of_range_ratings():
    """Verify that severity, time sensitivity, and crowd level outside 1..5 raise ValidationError."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 9,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
    }
    with pytest.raises(ValidationError) as exc_info:
        validate_request(payload)
    assert "severity" in str(exc_info.value).lower()


def test_rejection_of_invalid_group_and_slot():
    """Verify invalid group_id or preferred_slot raises ValidationError."""
    payload1 = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G7",
    }
    with pytest.raises(ValidationError) as exc_info1:
        validate_request(payload1)
    assert "group_id" in str(exc_info1.value).lower()

    payload2 = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
        "preferred_slot": "T5",
    }
    with pytest.raises(ValidationError) as exc_info2:
        validate_request(payload2)
    assert "preferred_slot" in str(exc_info2.value).lower()


def test_feature_vector_only_for_urgent_and_full():
    """Verify feature vector is None for Navigation, Eligibility, and Booking."""
    req_nav = validate_request({
        "user_id": "Ali",
        "role": "student",
        "request_type": "Navigation_Only",
        "origin": "Main_Gate",
        "destination": "AI_Lab",
    })
    assert build_feature_vector(req_nav) is None

    req_elig = validate_request({
        "user_id": "Ali",
        "role": "student",
        "request_type": "Eligibility_Check",
        "course_id": "AI",
    })
    assert build_feature_vector(req_elig) is None

    req_book = validate_request({
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Booking_or_Scheduling",
        "resource_id": "Lab1",
        "group_id": "G3",
    })
    assert build_feature_vector(req_book) is None


def test_feature_vector_urgent_calculation():
    """Verify feature vector construction for Urgent_Service_Request using service_type home_location."""
    payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
    }
    req = validate_request(payload)
    fv = build_feature_vector(req, eligibility_hint_fn=lambda r: 1)
    assert fv is not None
    features = fv.to_list()
    assert len(features) == 7

    # x1 Role: student -> 0.0
    assert features[0] == 0.0
    # x2 RequestType: Urgent -> 0.75
    assert features[1] == 0.75
    # x3 Severity: (5-1)/4 = 1.0
    assert features[2] == 1.0
    # x4 TimeSensitivity: (5-1)/4 = 1.0
    assert features[3] == 1.0
    # x5 CrowdLevel: (2-1)/4 = 0.25
    assert features[4] == 0.25
    # x6 Distance: between Hostel(2,0) and Medical_Center(1,1) (home_location of MedicalSupport1)
    nodes = load_valid_graph_nodes()
    max_d = compute_max_pairwise_distance(nodes)
    expected_dist = compute_euclidean_distance(
        (nodes["Hostel"]["x"], nodes["Hostel"]["y"]),
        (nodes["Medical_Center"]["x"], nodes["Medical_Center"]["y"]),
    ) / max_d
    assert abs(features[5] - expected_dist) < 1e-6
    # x7 Hint: passed as 1
    assert features[6] == 1.0


def test_feature_vector_full_service_uses_home_location():
    """Verify that Full_Service_Request feature distance uses resource home_location."""
    payload = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Full_Service_Request",
        "resource_id": "Lab1",
        "group_id": "G3",
        "severity": 3,
        "time_sensitivity": 3,
        "crowd_level": 3,
        "origin": "Main_Gate",
    }
    req = validate_request(payload)
    # Lab1 home_location is AI_Lab(9,2); Main_Gate is (0,4)
    nodes = load_valid_graph_nodes()
    resources = load_valid_resources()
    max_d = compute_max_pairwise_distance(nodes)

    mg_coord = (nodes["Main_Gate"]["x"], nodes["Main_Gate"]["y"])
    ai_coord = (nodes["AI_Lab"]["x"], nodes["AI_Lab"]["y"])
    expected_dist = compute_euclidean_distance(mg_coord, ai_coord) / max_d

    fv = build_feature_vector(req, nodes, resources, eligibility_hint_fn=lambda r: 1)
    assert fv is not None
    features = fv.to_list()

    # x1 Role: instructor -> 0.5
    assert features[0] == 0.5
    # x2 RequestType: Full -> 1.0
    assert features[1] == 1.0
    # x3, x4, x5: (3-1)/4 = 0.5
    assert features[2] == 0.5
    assert features[3] == 0.5
    assert features[4] == 0.5
    # x6 Distance
    assert abs(features[5] - expected_dist) < 1e-4
    # x7 Hint
    assert features[6] == 1.0


def test_all_sample_request_files_validate():
    """Verify that every S1..S5 sample JSON request file validates without raising errors."""
    sample_dir = (
        Path(__file__).resolve().parent.parent / "data" / "sample_requests"
    )
    sample_files = [
        "s1_navigation_ali.json",
        "s2a_eligibility_ali.json",
        "s2b_eligibility_sara.json",
        "s2c_eligibility_unknown_zed.json",
        "s2d_eligibility_mismatch_sara.json",
        "s3a_booking_drkhan.json",
        "s3b_booking_ali.json",
        "s3c_booking_hina.json",
        "s3d_booking_mismatch_sara.json",
        "s3e_booking_csp_failure_drkhan.json",
        "s3f_booking_with_route_drkhan.json",
        "s4_urgent_ali.json",
        "s4b_urgent_unknown_zed.json",
        "s5_full_drkhan.json",
        "s5b_full_denied_ali.json",
    ]
    for filename in sample_files:
        filepath = sample_dir / filename
        assert filepath.exists(), f"Missing sample file: {filename}"
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        req = validate_request(data)
        assert req is not None
        assert req.user_id is not None


def test_all_invalid_sample_files_raise_validation_error():
    """Verify that every invalid sample JSON request file raises an expected exception."""
    sample_dir = (
        Path(__file__).resolve().parent.parent / "data" / "sample_requests"
    )
    invalid_files = [
        "invalid_missing_course_id.json",
        "invalid_role_janitor.json",
        "invalid_origin_moon_base.json",
        "invalid_severity_9.json",
        "invalid_request_type_teleport.json",
        "invalid_resource_id_lab9.json",
        "invalid_group_id_g7.json",
        "invalid_room_supplied.json",
        "invalid_full_service_destination_supplied.json",
        "invalid_preferred_slot_t5.json",
    ]
    for filename in invalid_files:
        filepath = sample_dir / filename
        assert filepath.exists(), f"Missing invalid sample file: {filename}"
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        with pytest.raises((ValidationError, UnknownLocationError)):
            validate_request(data)


def test_non_dict_payload_raises_validation_error():
    """Verify that non-dict payloads (None, list, int, str, bool) raise ValidationError."""
    invalid_payloads = [
        None,
        [],
        [{"user_id": "Ali"}],
        "string_payload",
        12345,
        True,
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValidationError) as exc_info:
            validate_request(payload)
        assert "must be a json object dictionary" in str(exc_info.value).lower()


def test_empty_payload_raises_validation_error():
    """Verify that an empty payload dictionary raises ValidationError."""
    with pytest.raises(ValidationError) as exc_info:
        validate_request({})
    assert "mandatory" in str(exc_info.value).lower()


def test_wrong_types_for_rating_fields():
    """Verify handling of wrong types (bool, float, numeric string, None) for ratings."""
    base_payload = {
        "user_id": "Ali",
        "role": "student",
        "request_type": "Urgent_Service_Request",
        "service_type": "medical",
        "severity": 5,
        "time_sensitivity": 5,
        "crowd_level": 2,
        "origin": "Hostel",
    }

    # 1. Booleans should be rejected (not silently coerced to 1)
    payload_bool = dict(base_payload)
    payload_bool["severity"] = True
    with pytest.raises(ValidationError) as exc_bool:
        validate_request(payload_bool)
    assert "boolean" in str(exc_bool.value).lower()

    # 2. Floats should be rejected
    payload_float = dict(base_payload)
    payload_float["time_sensitivity"] = 3.5
    with pytest.raises(ValidationError) as exc_float:
        validate_request(payload_float)
    assert "float" in str(exc_float.value).lower()

    # 3. Numeric string coercion rule: integer strings (e.g. '4') are cleanly coerced to int
    payload_str_valid = dict(base_payload)
    payload_str_valid["crowd_level"] = "4"
    req = validate_request(payload_str_valid)
    assert req.crowd_level == 4
    assert isinstance(req.crowd_level, int)

    # 4. Non-integer numeric string (e.g. '4.2', 'abc') should be rejected
    payload_str_invalid = dict(base_payload)
    payload_str_invalid["crowd_level"] = "4.2"
    with pytest.raises(ValidationError) as exc_str:
        validate_request(payload_str_invalid)
    assert "integer" in str(exc_str.value).lower()

    # 5. None for a required rating field should be rejected
    payload_none = dict(base_payload)
    payload_none["severity"] = None
    with pytest.raises(ValidationError) as exc_none:
        validate_request(payload_none)
    assert "missing" in str(exc_none.value).lower() or "required" in str(exc_none.value).lower()


def test_preprocessing_does_not_import_logic():
    """Verify that src/preprocessing does not import any module from src.logic."""
    import ast
    preprocessing_dir = (
        Path(__file__).resolve().parent.parent / "src" / "preprocessing"
    )
    for py_file in preprocessing_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "logic" not in alias.name, (
                        f"{py_file.name} illegally imports '{alias.name}'"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert "logic" not in node.module, (
                        f"{py_file.name} illegally imports from '{node.module}'"
                    )

