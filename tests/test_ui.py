"""Tests for Phase 8 UI components: --demo runner, interactive CLI, and GUI payload builder."""

from pathlib import Path

from src.common.enums import RequestType
from src.ui.cli import (
    _prompt_choice,
    _prompt_int_range,
    run_all_demos,
    run_interactive_cli,
)
from src.ui.gui import build_payload_from_form


def test_run_all_demos_zero_mismatches_and_writes_output(tmp_path: Path) -> None:
    """run_all_demos executes all 25 sample scenarios with 0 mismatches and writes the output file."""
    out_file = tmp_path / "demo_output.txt"
    report, mismatches = run_all_demos(output_path=out_file)

    assert mismatches == 0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Total Scenarios Checked: 25" in content
    assert "Total Outcome Mismatches: 0" in content
    assert report == content


def test_build_payload_from_form_all_request_types() -> None:
    """build_payload_from_form constructs clean payloads for each supported request type."""
    nav = build_payload_from_form(
        {
            "user_id": "Ali",
            "role": "student",
            "request_type": RequestType.NAVIGATION_ONLY.value,
            "origin": "Main_Gate",
            "destination": "AI_Lab",
            "route_mode": "fastest",
        }
    )
    assert nav["origin"] == "Main_Gate"
    assert nav["destination"] == "AI_Lab"
    assert nav["route_mode"] == "fastest"

    booking_no_route = build_payload_from_form(
        {
            "user_id": "DrKhan",
            "role": "instructor",
            "request_type": RequestType.BOOKING_OR_SCHEDULING.value,
            "resource_id": "Lab1",
            "group_id": "G3",
            "preferred_slot": "(None)",
            "route_guidance": False,
        }
    )
    assert "preferred_slot" not in booking_no_route
    assert "route_guidance" not in booking_no_route

    booking_with_route = build_payload_from_form(
        {
            "user_id": "DrKhan",
            "role": "instructor",
            "request_type": RequestType.BOOKING_OR_SCHEDULING.value,
            "resource_id": "Lab1",
            "group_id": "G3",
            "preferred_slot": "T2",
            "route_guidance": True,
            "origin": "Main_Gate",
            "route_mode": "fastest",
        }
    )
    assert booking_with_route["preferred_slot"] == "T2"
    assert booking_with_route["route_guidance"] is True
    assert booking_with_route["origin"] == "Main_Gate"

    urgent = build_payload_from_form(
        {
            "user_id": "Ali",
            "role": "student",
            "request_type": RequestType.URGENT_SERVICE_REQUEST.value,
            "service_type": "medical",
            "severity": 5,
            "time_sensitivity": 5,
            "crowd_level": 2,
            "origin": "Hostel",
            "route_mode": "fastest",
        }
    )
    assert urgent["service_type"] == "medical"
    assert urgent["severity"] == 5
    assert "destination" not in urgent


def test_cli_prompts_reprompt_on_invalid_input(monkeypatch, capsys) -> None:
    """Interactive CLI helpers re-prompt on invalid input until valid input is entered."""
    inputs = iter(["abc", "99", "2"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    selected = _prompt_choice("Pick one:", ["Alpha", "Beta", "Gamma"])
    assert selected == "Beta"
    captured = capsys.readouterr().out
    assert "Invalid selection 'abc'" in captured
    assert "Invalid selection '99'" in captured

    int_inputs = iter(["zero", "0", "6", "4"])
    monkeypatch.setattr("builtins.input", lambda _: next(int_inputs))
    val = _prompt_int_range("Severity", 1, 5)
    assert val == 4
    captured_int = capsys.readouterr().out
    assert "Invalid input 'zero'" in captured_int
    assert "Invalid input '6'" in captured_int


def test_run_interactive_cli_invalid_menu_then_exit(monkeypatch, capsys) -> None:
    """run_interactive_cli re-prompts on invalid menu choices and exits cleanly on 6."""
    menu_inputs = iter(["bad", "6"])
    monkeypatch.setattr("builtins.input", lambda _: next(menu_inputs))
    code = run_interactive_cli()
    assert code == 0
    out = capsys.readouterr().out
    assert "Invalid menu option 'bad'" in out
    assert "Goodbye!" in out


def test_run_interactive_cli_handles_eof_and_keyboard_interrupt(monkeypatch, capsys) -> None:
    """run_interactive_cli exits cleanly without traceback on EOFError or KeyboardInterrupt."""
    def raise_eof(_prompt: str) -> str:
        """Simulate EOF interruption during CLI input."""
        raise EOFError()

    monkeypatch.setattr("builtins.input", raise_eof)
    assert run_interactive_cli() == 0
    assert "Input interrupted. Exiting Smart Campus AI System. Goodbye!" in capsys.readouterr().out

    def raise_kb(_prompt: str) -> str:
        """Simulate KeyboardInterrupt during CLI input."""
        raise KeyboardInterrupt()

    monkeypatch.setattr("builtins.input", raise_kb)
    assert run_interactive_cli() == 0
    assert "Input interrupted. Exiting Smart Campus AI System. Goodbye!" in capsys.readouterr().out


def test_booking_denial_useslab_note_appears_once_indented() -> None:
    """Denial response prints the UsesLab explanatory note once, indented under Proof / Reason."""
    from src.response.builder import format_final_response
    from src.router.router import RequestRouter

    project_root = Path(__file__).resolve().parent.parent
    router = RequestRouter()
    resp = router.process_file(project_root / "data" / "sample_requests" / "s3b_booking_ali.json")
    text = format_final_response(resp)
    note = "User may USE this resource (via R3 [DIAGRAM]) but is not authorized to BOOK it."
    assert text.count(note) == 1
    assert f"                   {note}" in text


def test_prompt_choice_handles_empty_options(capsys) -> None:
    """_prompt_choice returns None cleanly when passed an empty option list."""
    assert _prompt_choice("Empty List:", []) is None
    assert "no options available" in capsys.readouterr().out


def test_parse_arguments_supports_web_flag() -> None:
    """main.parse_arguments recognizes --web, --gui, and --tk flags cleanly."""
    from main import _ensure_valid_stdio_streams, parse_arguments
    from src.ui.cli import build_request_payload

    assert build_payload_from_form is build_request_payload
    assert callable(_ensure_valid_stdio_streams)

    ns_web = parse_arguments(["--web"])
    assert ns_web.web is True
    assert ns_web.gui is False
    assert ns_web.tk is False

    ns_gui = parse_arguments(["--gui"])
    assert ns_gui.gui is True
    assert ns_gui.web is False

    ns_tk = parse_arguments(["--tk"])
    assert ns_tk.tk is True

    launcher = Path(__file__).resolve().parent.parent / "Launch_Smart_Campus_GUI.bat"
    assert launcher.exists()
    bat_text = launcher.read_text(encoding="utf-8")
    assert "main.py" in bat_text and "--gui" in bat_text


def test_web_ui_server_endpoints_and_template1_html() -> None:
    """Web server serves Editorial UI with CLI-mapped left panel, dropdowns, and working JSON APIs."""
    import json
    import threading
    import urllib.error
    import urllib.request

    from src.ui.web import create_web_server

    shutdown_event = threading.Event()
    server, _ = create_web_server(port=0, shutdown_event=shutdown_event)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML serves Modern Slate & Indigo Studio theme, renamed workspaces, and zero <pre> dumps
        with urllib.request.urlopen(f"{base}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "#0F172A" in html and "#F1F5F9" in html and "#4F46E5" in html
            assert 'class="sidebar"' in html
            assert "<pre" not in html
            for workspace_tab in (
                "Command Center",
                "Scenario Explorer",
                "System Audit",
                "Neural Triage",
                "AI Engines",
                "Close Studio",
            ):
                assert workspace_tab in html
            for sub_tab in (
                "Spatial View",
                "Input Profile",
                "Decision Breakdown",
                "Knowledge &amp; Rules",
                "Resource Scheduler",
                "Pathfinding Studio",
            ):
                assert sub_tab in html
            assert 'id="f-user"' in html and "<select" in html
            assert 'id="f-origin"' in html and 'id="f-dest"' in html

        # 2. Bootstrap metadata
        with urllib.request.urlopen(f"{base}/api/bootstrap") as resp:
            boot = json.loads(resp.read().decode("utf-8"))
            assert len(boot["nodes"]) == 13
            assert len(boot["edges"]) == 19
            assert len(boot["samples"]) == 25
            assert len(boot["sample_meta"]) == 25
            meta_by_name = {m["filename"]: m["expected_status"] for m in boot["sample_meta"]}
            assert meta_by_name["s3b_booking_ali.json"] == "denied"
            assert meta_by_name["invalid_room_supplied.json"] == "invalid"

        def post_json(path: str, payload: dict):
            """Send JSON POST request to local test server."""
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode("utf-8"))

        # 3. Run live request & sample request
        run_res = post_json(
            "/api/run",
            {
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
            },
        )
        assert run_res["response"]["status"] == "completed"
        assert len(run_res["feature_vector"]) == 7
        assert len(run_res["history"]) >= 1

        sample_res = post_json("/api/run-sample", {"filename": "s3b_booking_ali.json"})
        assert sample_res["response"]["status"] == "denied"
        assert "R3 [DIAGRAM]" in sample_res["formatted_text"]

        # 4. Search comparison returns all 9 algorithms with expanded_nodes
        cmp_res = post_json(
            "/api/search-compare",
            {"origin": "Hostel", "destination": "AI_Lab", "depth_limit": 4},
        )
        algos = [r["algorithm"] for r in cmp_res["results"]]
        assert len(algos) == 9
        assert "BFS" in algos and "A*" in algos and "RBFS" in algos
        assert cmp_res["results"][0]["expanded_nodes"][0] == "Hostel"

        # 5. Logic query & batch endpoint
        lg_res = post_json("/api/logic-query", {"predicate": "Eligible", "args": ["Ali", "AI"]})
        assert lg_res["entailed"] is True
        assert lg_res["proof_tree"] is not None

        lg_batch = post_json("/api/logic-batch", {})
        assert len(lg_batch["true_queries"]) == 14
        assert len(lg_batch["false_queries"]) == 7

        # 6. CSP lab with 3-mode comparison & failure
        csp_ok = post_json(
            "/api/csp-solve",
            {"resource_id": "Lab1", "group_id": "G3", "preferred_slot": "T2", "compare_all": True},
        )
        assert csp_ok["ok"] is True
        assert csp_ok["allocation"]["allocated_slot"] == "T2"
        assert len(csp_ok["comparison"]) == 3

        csp_fail = post_json(
            "/api/csp-solve",
            {"resource_id": "Lab1", "group_id": "G3", "preferred_slot": "T1"},
        )
        assert csp_fail["ok"] is False

        # 7. ANN live prediction
        ann_res = post_json(
            "/api/ann-predict",
            {
                "role": "student",
                "request_type": "Urgent_Service_Request",
                "severity": 5,
                "time_sensitivity": 5,
                "crowd_level": 2,
                "origin": "Hostel",
                "service_type": "medical",
                "eligibility_hint": 1,
            },
        )
        assert ann_res["priority"]["priority_level"] == "Urgent"
        assert len(ann_res["feature_vector"]) == 7

        # 8. Demo all endpoint (shared CLI evaluate_all_demos + structured audit metadata)
        with urllib.request.urlopen(f"{base}/api/demo-all") as resp:
            demo_data = json.loads(resp.read().decode("utf-8"))
            assert demo_data["total_checked"] == 25
            assert demo_data["mismatches"] == 0
            assert len(demo_data["rows"]) == 25
            assert "payload" in demo_data["rows"][0]
            assert "response" in demo_data["rows"][0]

        # 9. AI Engine showcase endpoints (/api/module-demo)
        for mod_key, marker in [
            ("logic", "FIRST-ORDER LOGIC"),
            ("csp", "CSP SCHEDULER DEMONSTRATIONS"),
            ("search", "SEARCH & NAVIGATION DEMONSTRATIONS"),
        ]:
            mod_res = post_json("/api/module-demo", {"module": mod_key})
            assert mod_res["module"] == mod_key
            assert marker in mod_res["report"]
            assert mod_res["showcase"] is not None

        # 10. ANN 5-seed benchmark endpoint (structured analytics + report), error status codes, and /api/shutdown
        train_res = post_json("/api/ann-train", {})
        assert "MLP (4-Class Multiclass):" in train_res["report"]
        assert "PERCEPTRON:" in train_res["report"]
        assert "summary" in train_res
        assert len(train_res["summary"]["multi_seed"]["seeds"]) == 5
        assert len(train_res["summary"]["mlp"]["matrix"]) == 4

        try:
            urllib.request.urlopen(f"{base}/api/does-not-exist")
            raise AssertionError("Expected HTTP 404 for unknown endpoint")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404

        try:
            post_json("/api/run-sample", {"filename": "missing_sample.json"})
            raise AssertionError("Expected HTTP 400 for missing sample file")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        shut_res = post_json("/api/shutdown", {})
        assert shut_res["status"] == "shutting_down"
        assert shutdown_event.is_set() is True
    finally:
        server.shutdown()
        server.server_close()
