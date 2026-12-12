"""Interactive Command-Line Interface and shared CLI execution core.

Serves as the single source of truth for all user-facing operations across CLI,
Tkinter GUI, and the Desktop Application UI:
1. Submit Structured Request (build_request_payload + execute_structured_request)
2. Run Sample Scenario JSON File (list_sample_files + execute_sample_file)
3. End-to-End Demo Verification (--demo -> evaluate_all_demos / run_all_demos)
4. Train & Benchmark ANN Models (--train-ann -> run_ann_training_cli + preview_ann_priority)
5. Module Demos: Logic/KB, CSP, Search (run_module_demo_cli)
6. Interactive CLI Menu Loop (run_interactive_cli)
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.common.enums import PipelineStatus, RequestType, Role, RouteMode, ServiceType
from src.common.exceptions import SmartCampusError
from src.preprocessing.feature_builder import build_feature_vector
from src.preprocessing.validator import SERVICE_TYPE_TO_RESOURCE, validate_request
from src.response.builder import format_final_response
from src.router.router import RequestRouter
from src.search.graph import CampusGraph


def get_sample_requests_dir() -> Path:
    """Return the workspace data/sample_requests directory path.

    Args:
        None.

    Returns:
        Path pointing to data/sample_requests.
    """
    return Path(__file__).resolve().parent.parent.parent / "data" / "sample_requests"


def list_sample_files(sample_dir: Optional[Path] = None) -> List[str]:
    """List sorted selectable scenario JSON filenames, excluding expected_outcomes.json.

    Args:
        sample_dir: Optional override directory containing scenario JSON files.

    Returns:
        Sorted list of scenario JSON filenames.
    """
    target_dir = sample_dir or get_sample_requests_dir()
    return sorted(
        [f.name for f in target_dir.glob("*.json") if f.name != "expected_outcomes.json"]
    )


def list_sample_metadata(sample_dir: Optional[Path] = None) -> List[Dict[str, str]]:
    """Return lightweight scenario metadata including expected outcome labels from expected_outcomes.json.

    Args:
        sample_dir: Optional override directory containing scenario JSON files.

    Returns:
        List of dictionaries with filename, category, and expected_status per scenario.
    """
    target_dir = sample_dir or get_sample_requests_dir()
    expected_path = target_dir / "expected_outcomes.json"
    expected_map: Dict[str, Any] = {}
    if expected_path.exists():
        try:
            with open(expected_path, "r", encoding="utf-8") as f:
                expected_map = json.load(f)
        except (OSError, json.JSONDecodeError):
            expected_map = {}

    items: List[Dict[str, str]] = []
    for fname in list_sample_files(target_dir):
        if fname.startswith("invalid_"):
            items.append(
                {"filename": fname, "category": "invalid", "expected_status": "invalid"}
            )
            continue

        req_id = ""
        try:
            with open(target_dir / fname, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    req_id = str(raw.get("request_id", ""))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            req_id = ""

        exp_status = str(expected_map.get(req_id, {}).get("expected_status", "completed"))
        items.append(
            {"filename": fname, "category": exp_status, "expected_status": exp_status}
        )
    return items


def _coerce_optional_int(val: Any) -> Any:
    """Convert digit-only strings from dropdown/CLI inputs cleanly into integers.

    Args:
        val: Raw input value from form or prompt.

    Returns:
        Integer value if convertible, otherwise the original value.
    """
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return val


def build_request_payload(form_values: Dict[str, Any]) -> Dict[str, Any]:
    """Construct a clean structured request dictionary from CLI or GUI selections.

    Args:
        form_values: Dictionary of user-selected field values.

    Returns:
        Structured dictionary ready for RequestRouter.process_request().
    """
    req_type = str(form_values.get("request_type", "")).strip()
    payload: Dict[str, Any] = {
        "user_id": str(form_values.get("user_id", "")).strip(),
        "role": str(form_values.get("role", "")).strip(),
        "request_type": req_type,
    }

    if req_type == RequestType.NAVIGATION_ONLY.value:
        payload["origin"] = form_values.get("origin")
        payload["destination"] = form_values.get("destination")
        payload["route_mode"] = form_values.get("route_mode")
    elif req_type == RequestType.ELIGIBILITY_CHECK.value:
        payload["course_id"] = str(form_values.get("course_id", "")).strip()
    elif req_type == RequestType.BOOKING_OR_SCHEDULING.value:
        payload["resource_id"] = form_values.get("resource_id")
        payload["group_id"] = form_values.get("group_id")
        slot = form_values.get("preferred_slot")
        if slot and slot != "(None)":
            payload["preferred_slot"] = slot
        if form_values.get("route_guidance") in (True, "true", "True", "Yes"):
            payload["route_guidance"] = True
            payload["origin"] = form_values.get("origin")
            payload["route_mode"] = form_values.get("route_mode")
    elif req_type == RequestType.URGENT_SERVICE_REQUEST.value:
        payload["service_type"] = form_values.get("service_type")
        payload["severity"] = _coerce_optional_int(form_values.get("severity"))
        payload["time_sensitivity"] = _coerce_optional_int(form_values.get("time_sensitivity"))
        payload["crowd_level"] = _coerce_optional_int(form_values.get("crowd_level"))
        payload["origin"] = form_values.get("origin")
        payload["route_mode"] = form_values.get("route_mode")
    elif req_type == RequestType.FULL_SERVICE_REQUEST.value:
        payload["resource_id"] = form_values.get("resource_id")
        payload["group_id"] = form_values.get("group_id")
        slot = form_values.get("preferred_slot")
        if slot and slot != "(None)":
            payload["preferred_slot"] = slot
        payload["severity"] = _coerce_optional_int(form_values.get("severity"))
        payload["time_sensitivity"] = _coerce_optional_int(form_values.get("time_sensitivity"))
        payload["crowd_level"] = _coerce_optional_int(form_values.get("crowd_level"))
        payload["origin"] = form_values.get("origin")
        payload["route_mode"] = form_values.get("route_mode")

    return payload


def execute_structured_request(router: RequestRouter, payload: Any) -> Dict[str, Any]:
    """Execute a structured request dictionary via RequestRouter and format the CLI response.

    Args:
        router: Initialized RequestRouter instance.
        payload: Raw request dictionary or payload object.

    Returns:
        Dictionary containing FinalResponse model, dict, formatted CLI text, and feature vector.
    """
    response = router.process_request(payload)
    formatted_text = format_final_response(response)
    return {
        "final_response": response,
        "response": response.to_dict(),
        "formatted_text": formatted_text,
        "feature_vector": router.last_feature_vector,
    }


def execute_sample_file(
    router: RequestRouter, filename: str, sample_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Execute a named sample scenario file using RequestRouter.process_file().

    Args:
        router: Initialized RequestRouter instance.
        filename: Basename of the sample file inside data/sample_requests.
        sample_dir: Optional override directory containing scenario JSON files.

    Returns:
        Dictionary containing FinalResponse model, dict, formatted CLI text, payload preview,
        and extracted feature vector.

    Raises:
        ValueError: If the requested filename does not resolve to an existing file in sample_dir.
    """
    base_dir = sample_dir or get_sample_requests_dir()
    clean_name = Path(filename).name
    target_path = base_dir / clean_name
    if not target_path.exists() or target_path.parent.resolve() != base_dir.resolve():
        raise ValueError(f"Unknown sample file: '{filename}'")

    response = router.process_file(target_path)
    formatted_text = format_final_response(response)

    payload_preview: Any = {}
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            payload_preview = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        payload_preview = {}

    return {
        "filename": clean_name,
        "final_response": response,
        "response": response.to_dict(),
        "formatted_text": formatted_text,
        "feature_vector": router.last_feature_vector,
        "payload": payload_preview if isinstance(payload_preview, dict) else {},
    }


def evaluate_all_demos(
    output_path: Optional[Path] = None, router: Optional[RequestRouter] = None
) -> Dict[str, Any]:
    """Execute all 25 sample/invalid scenarios, verify against expected_outcomes.json, and format output.

    Args:
        output_path: Optional destination path for demo_output.txt.
        router: Optional RequestRouter instance to reuse.

    Returns:
        Dictionary with total_checked, mismatches, structured rows, and full formatted report.
    """
    project_root = Path(__file__).resolve().parent.parent.parent
    sample_dir = project_root / "data" / "sample_requests"
    if output_path is None:
        output_path = project_root / "docs" / "outputs" / "demo_output.txt"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(sample_dir / "expected_outcomes.json", "r", encoding="utf-8") as f:
        expected_map = json.load(f)

    active_router = router or RequestRouter()
    sample_files = sorted(sample_dir.glob("s*.json"))
    invalid_files = sorted(sample_dir.glob("invalid_*.json"))

    lines: List[str] = []
    lines.append("=" * 78)
    lines.append("  SMART CAMPUS AI - COMPREHENSIVE END-TO-END DEMO SUITE")
    lines.append("=" * 78)

    mismatches = 0
    summary_rows: List[str] = []
    transcripts: List[str] = []
    rows: List[Dict[str, Any]] = []

    for filepath in sample_files:
        response = active_router.process_file(filepath)
        req_id = response.request_id
        exp = expected_map.get(req_id)

        if exp is None:
            passed = False
            exp_status = "?"
            mismatches += 1
            summary_rows.append(
                f"[MISMATCH] {filepath.name:<40} | {req_id} missing from expected_outcomes.json"
            )
        else:
            exp_status = exp["expected_status"]
            status_ok = response.status.value == exp["expected_status"]
            exec_ok = response.modules_executed == exp["expected_modules_executed"]
            skip_ok = response.modules_skipped == exp["expected_modules_skipped"]
            passed = status_ok and exec_ok and skip_ok

            if passed:
                summary_rows.append(
                    f"[PASS]     {filepath.name:<40} | Status={response.status.value:<9} | Modules={response.modules_executed}"
                )
            else:
                mismatches += 1
                summary_rows.append(
                    f"[MISMATCH] {filepath.name:<40} | Got status={response.status.value} (exp {exp['expected_status']}), "
                    f"exec={response.modules_executed} (exp {exp['expected_modules_executed']})"
                )

        raw_payload: Dict[str, Any] = {}
        try:
            with open(filepath, "r", encoding="utf-8") as pf:
                loaded_p = json.load(pf)
                if isinstance(loaded_p, dict):
                    raw_payload = loaded_p
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw_payload = {}

        rows.append(
            {
                "filename": filepath.name,
                "request_id": req_id,
                "user_id": response.user_id,
                "role": response.role,
                "request_type": response.request_type,
                "status": response.status.value,
                "expected_status": exp_status,
                "modules_executed": list(response.modules_executed),
                "modules_skipped": list(response.modules_skipped),
                "failure_reason": response.failure_reason,
                "passed": passed,
                "explanation": response.explanation,
                "payload": raw_payload,
                "response": response.to_dict(),
            }
        )
        transcripts.append(f"\n>>> FILE: {filepath.name}")
        transcripts.append(format_final_response(response))

    for filepath in invalid_files:
        response = active_router.process_file(filepath)
        passed = (
            response.status == PipelineStatus.INVALID
            and response.modules_executed == ["Preprocessing", "Response"]
        )
        if passed:
            summary_rows.append(
                f"[PASS]     {filepath.name:<40} | Status=invalid   | Caught: {response.failure_reason}"
            )
        else:
            mismatches += 1
            summary_rows.append(
                f"[MISMATCH] {filepath.name:<40} | Expected invalid, got status={response.status.value}"
            )

        raw_invalid_payload: Dict[str, Any] = {}
        try:
            with open(filepath, "r", encoding="utf-8") as pf:
                loaded_inv = json.load(pf)
                if isinstance(loaded_inv, dict):
                    raw_invalid_payload = loaded_inv
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raw_invalid_payload = {}

        rows.append(
            {
                "filename": filepath.name,
                "request_id": response.request_id,
                "user_id": response.user_id,
                "role": response.role,
                "request_type": response.request_type,
                "status": response.status.value,
                "expected_status": "invalid",
                "modules_executed": list(response.modules_executed),
                "modules_skipped": list(response.modules_skipped),
                "failure_reason": response.failure_reason,
                "passed": passed,
                "explanation": response.explanation,
                "payload": raw_invalid_payload,
                "response": response.to_dict(),
            }
        )
        transcripts.append(f"\n>>> INVALID SAMPLE: {filepath.name}")
        transcripts.append(format_final_response(response))

    total_checked = len(sample_files) + len(invalid_files)
    lines.append(
        f"Total Scenarios Checked: {total_checked} "
        f"(Valid/Denied/Failed: {len(sample_files)}, Invalid: {len(invalid_files)})"
    )
    lines.append(f"Total Outcome Mismatches: {mismatches}")
    lines.append("-" * 78)
    lines.extend(summary_rows)
    lines.append("=" * 78)
    lines.append("\nDETAILED EXECUTION TRANSCRIPTS:")
    lines.extend(transcripts)

    report = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return {
        "total_checked": total_checked,
        "mismatches": mismatches,
        "rows": rows,
        "report": report,
    }


def run_all_demos(output_path: Optional[Path] = None) -> Tuple[str, int]:
    """Run all valid and invalid sample scenarios end-to-end and verify against expected_outcomes.json.

    Args:
        output_path: Optional destination path for demo_output.txt.

    Returns:
        Tuple of (formatted_report_string, mismatch_count).
    """
    result = evaluate_all_demos(output_path=output_path)
    return result["report"], result["mismatches"]


def run_ann_training_cli(save_models: bool = True) -> str:
    """Run ANN Perceptron and 7-4-3-4 MLP training & 5-seed benchmark (--train-ann).

    Args:
        save_models: Whether to persist retrained model JSON weights under data/models.

    Returns:
        Formatted ANN comparison report string.
    """
    from src.ann.train_eval import run_training_and_comparison

    return run_training_and_comparison(save_models=save_models)


def preview_ann_priority(router: RequestRouter, params: Dict[str, Any]) -> Dict[str, Any]:
    """Run live ANN priority scoring on dropdown inputs using the shared preprocessing + predictor.

    Args:
        router: Initialized RequestRouter instance.
        params: Dictionary of role, request_type, ratings, origin, resource/service, and hint.

    Returns:
        Dictionary with 7-element feature vector, MLP PriorityResult dict, and Perceptron explanation.

    Raises:
        SmartCampusError: If input parameters fail domain validation.
    """
    form_vals = dict(params)
    req_type_val = str(form_vals.get("request_type", RequestType.URGENT_SERVICE_REQUEST.value))
    form_vals.setdefault("user_id", "LivePreview")
    form_vals.setdefault("role", Role.STUDENT.value)
    form_vals["request_type"] = req_type_val
    form_vals.setdefault("group_id", "G3")

    payload = build_request_payload(form_vals)
    req = validate_request(
        payload,
        graph_nodes=router.graph.nodes,
        resources_catalog=router.resources_catalog,
    )
    if req.request_type == RequestType.URGENT_SERVICE_REQUEST and req.service_type is not None:
        req.resource_id = SERVICE_TYPE_TO_RESOURCE[req.service_type]

    hint_raw = params.get("eligibility_hint", None)
    hint_fn = (
        (lambda _req: 1 if int(hint_raw) else 0)
        if hint_raw is not None
        else router.kb.eligibility_hint
    )
    fv = build_feature_vector(
        req,
        graph_nodes=router.graph.nodes,
        resources_catalog=router.resources_catalog,
        eligibility_hint_fn=hint_fn,
    )
    if fv is None:
        raise SmartCampusError(f"Request type '{req.request_type.value}' does not use an ANN vector.")

    features = fv.to_list()
    priority = router.predictor.predict_priority(req, feature_vector=fv)
    perceptron_explain = router.predictor.perceptron.explain(features)
    return {
        "feature_vector": features,
        "priority": priority.to_dict(),
        "perceptron_explain": perceptron_explain,
    }


def run_module_demo_cli(module_key: str) -> str:
    """Execute one of the CLI Option 5 standalone module demonstrations ('logic', 'csp', 'search').

    Args:
        module_key: Case-insensitive module demo selector ('logic', 'csp', or 'search').

    Returns:
        Formatted demonstration report text generated by the selected module.

    Raises:
        ValueError: If module_key is not one of 'logic', 'csp', or 'search'.
    """
    normalized = module_key.strip().lower()
    if normalized in ("logic", "logic/kb", "logic/kb demo"):
        from src.logic.demo import run_logic_demo

        return run_logic_demo()
    if normalized in ("csp", "csp demo"):
        from src.csp.demo import run_csp_demo

        return run_csp_demo()
    if normalized in ("search", "search demo"):
        from src.search.demo import run_search_demo

        return run_search_demo()
    raise ValueError(f"Unsupported module demo '{module_key}'. Expected 'logic', 'csp', or 'search'.")


def _prompt_choice(prompt_title: str, options: List[str], allow_empty: bool = False) -> Optional[str]:
    """Prompt the user to choose an option from a numbered list, re-prompting on invalid input.

    Args:
        prompt_title: Header text for the prompt.
        options: List of string options to display with 1-based numbering.
        allow_empty: If True, pressing Enter returns None.

    Returns:
        Selected option string, or None if allow_empty and user pressed Enter.
    """
    if not options:
        print(f"\n{prompt_title} (no options available)")
        return None
    print(f"\n{prompt_title}")
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx}. {opt}")

    while True:
        suffix = " (or press Enter to skip)" if allow_empty else ""
        raw = input(f"Enter choice [1-{len(options)}]{suffix}: ").strip()
        if allow_empty and not raw:
            return None
        try:
            choice = int(raw)
            if 1 <= choice <= len(options):
                return options[choice - 1]
        except ValueError:
            pass
        print(f"Invalid selection '{raw}'. Please enter a number between 1 and {len(options)}.")


def _prompt_int_range(prompt_text: str, min_val: int = 1, max_val: int = 5) -> int:
    """Prompt the user for an integer within [min_val, max_val], re-prompting on error.

    Args:
        prompt_text: Prompt label displayed to the user.
        min_val: Minimum accepted integer.
        max_val: Maximum accepted integer.

    Returns:
        Validated integer within range.
    """
    while True:
        raw = input(f"{prompt_text} [{min_val}-{max_val}]: ").strip()
        try:
            val = int(raw)
            if min_val <= val <= max_val:
                return val
        except ValueError:
            pass
        print(f"Invalid input '{raw}'. Please enter an integer from {min_val} to {max_val}.")


def _prompt_non_empty(prompt_text: str) -> str:
    """Prompt the user for a non-empty string, re-prompting if blank.

    Args:
        prompt_text: Prompt message.

    Returns:
        Non-empty stripped string.
    """
    while True:
        val = input(f"{prompt_text}: ").strip()
        if val:
            return val
        print("Input cannot be empty. Please try again.")


def _interactive_submit_request(router: RequestRouter, locations: List[str]) -> None:
    """Guide the user step-by-step to build and execute a structured campus request.

    Args:
        router: RequestRouter instance.
        locations: Sorted list of valid campus graph node names.

    Returns:
        None.
    """
    print("\n--- Submit New Structured Campus Request ---")
    form_values: Dict[str, Any] = {
        "user_id": _prompt_non_empty("Enter User ID (e.g., Ali, Sara, DrKhan, Hina, Zed)"),
        "role": _prompt_choice("Select User Role:", [r.value for r in Role]),
        "request_type": _prompt_choice("Select Request Type:", [rt.value for rt in RequestType]),
    }
    req_type = form_values["request_type"]

    if req_type == RequestType.NAVIGATION_ONLY.value:
        form_values["origin"] = _prompt_choice("Select Origin Location:", locations)
        form_values["destination"] = _prompt_choice("Select Destination Location:", locations)
        form_values["route_mode"] = _prompt_choice("Select Route Mode:", [m.value for m in RouteMode])

    elif req_type == RequestType.ELIGIBILITY_CHECK.value:
        form_values["course_id"] = _prompt_non_empty("Enter Course ID (e.g., AI)")

    elif req_type == RequestType.BOOKING_OR_SCHEDULING.value:
        form_values["resource_id"] = _prompt_choice("Select Resource:", ["Lab1", "SeminarSpace1"])
        form_values["group_id"] = _prompt_choice("Select Group ID:", ["G1", "G2", "G3", "G4", "G5", "G6"])
        slot = _prompt_choice("Select Preferred Slot:", ["T1", "T2", "T3", "T4"], allow_empty=True)
        if slot:
            form_values["preferred_slot"] = slot
        rg_choice = _prompt_choice("Need Route Guidance after booking?", ["No", "Yes"])
        if rg_choice == "Yes":
            form_values["route_guidance"] = True
            form_values["origin"] = _prompt_choice("Select Origin Location:", locations)
            form_values["route_mode"] = _prompt_choice("Select Route Mode:", [m.value for m in RouteMode])

    elif req_type == RequestType.URGENT_SERVICE_REQUEST.value:
        form_values["service_type"] = _prompt_choice("Select Service Type:", [s.value for s in ServiceType])
        form_values["severity"] = _prompt_int_range("Enter Severity", 1, 5)
        form_values["time_sensitivity"] = _prompt_int_range("Enter Time Sensitivity", 1, 5)
        form_values["crowd_level"] = _prompt_int_range("Enter Crowd Level", 1, 5)
        form_values["origin"] = _prompt_choice("Select Origin Location:", locations)
        form_values["route_mode"] = _prompt_choice("Select Route Mode:", [m.value for m in RouteMode])

    elif req_type == RequestType.FULL_SERVICE_REQUEST.value:
        form_values["resource_id"] = _prompt_choice("Select Resource:", ["Lab1", "SeminarSpace1"])
        form_values["group_id"] = _prompt_choice("Select Group ID:", ["G1", "G2", "G3", "G4", "G5", "G6"])
        slot = _prompt_choice("Select Preferred Slot:", ["T1", "T2", "T3", "T4"], allow_empty=True)
        if slot:
            form_values["preferred_slot"] = slot
        form_values["severity"] = _prompt_int_range("Enter Severity", 1, 5)
        form_values["time_sensitivity"] = _prompt_int_range("Enter Time Sensitivity", 1, 5)
        form_values["crowd_level"] = _prompt_int_range("Enter Crowd Level", 1, 5)
        form_values["origin"] = _prompt_choice("Select Origin Location:", locations)
        form_values["route_mode"] = _prompt_choice("Select Route Mode:", [m.value for m in RouteMode])

    payload = build_request_payload(form_values)
    result = execute_structured_request(router, payload)
    print("\n" + result["formatted_text"])


def run_interactive_cli() -> int:
    """Run the interactive command-line menu loop for the Smart Campus AI System.

    Args:
        None.

    Returns:
        Exit code 0 on clean exit.
    """
    router = RequestRouter()
    graph = CampusGraph()
    locations = sorted(list(graph.nodes.keys()))
    sample_dir = get_sample_requests_dir()

    try:
        while True:
            print("\n" + "=" * 60)
            print("  SMART CAMPUS AI DECISION SUPPORT SYSTEM (CLI)")
            print("=" * 60)
            print("  1. Submit New Structured Request (Interactive)")
            print("  2. Run a Sample Scenario JSON File")
            print("  3. Run Full End-to-End Demo Verification (--demo)")
            print("  4. Train & Benchmark ANN Models (--train-ann)")
            print("  5. Run Logic / CSP / Search Module Demos")
            print("  6. Exit")

            choice = input("\nSelect an option [1-6]: ").strip()

            if choice == "1":
                _interactive_submit_request(router, locations)
            elif choice == "2":
                selected = _prompt_choice("Select a Sample Scenario File:", list_sample_files(sample_dir))
                if selected:
                    result = execute_sample_file(router, selected, sample_dir=sample_dir)
                    print("\n" + result["formatted_text"])
            elif choice == "3":
                report, mismatches = run_all_demos()
                print(report)
                print(f"\nDemo Verification Complete. Mismatches: {mismatches}")
            elif choice == "4":
                print(run_ann_training_cli(save_models=True))
            elif choice == "5":
                sub = _prompt_choice(
                    "Select Module Demo:", ["Logic/KB Demo", "CSP Demo", "Search Demo"]
                )
                if sub:
                    print(run_module_demo_cli(sub))
            elif choice == "6":
                print("Exiting Smart Campus AI System. Goodbye!")
                return 0
            else:
                print(f"Invalid menu option '{choice}'. Please enter 1-6.")
    except (KeyboardInterrupt, EOFError):
        print("\nInput interrupted. Exiting Smart Campus AI System. Goodbye!")
        return 0
