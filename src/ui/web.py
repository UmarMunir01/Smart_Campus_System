"""Local Desktop Application Server wrapping existing CLI workflows directly.

Thin HTTP adapter over src/ui/cli.py and existing phase modules (RequestRouter,
logic.demo, csp.demo, search.demo, ann.train_eval), serving the Template 1 Academic
Editorial application UI as a native browser/app desktop window without separate
duplicate pipeline logic.
"""

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.ann.train_eval import evaluate_training_and_comparison
from src.common.exceptions import SmartCampusError
from src.csp.demo import build_csp_showcase_cases, solve_csp_demo_case
from src.logic.demo import evaluate_logic_demo_queries, evaluate_logic_query
from src.router.router import RequestRouter
from src.search.demo import build_search_showcase_cases, compare_search_algorithms
from src.search.trace import capture_algorithm_trace
from src.ui.cli import (
    evaluate_all_demos,
    execute_sample_file,
    execute_structured_request,
    get_sample_requests_dir,
    list_sample_files,
    list_sample_metadata,
    preview_ann_priority,
    run_module_demo_cli,
)


class CampusWebService:
    """Thin HTTP facade delegating all operations directly to src/ui/cli.py and phase modules."""

    def __init__(self, router: Optional[RequestRouter] = None) -> None:
        """Initialize shared RequestRouter, static UI path, and session history.

        Args:
            router: Optional pre-configured RequestRouter instance.

        Returns:
            None.
        """
        self.router = router or RequestRouter()
        self.project_root = Path(__file__).resolve().parent.parent.parent
        self.sample_dir = get_sample_requests_dir()
        self.resources_path = self.project_root / "data" / "campus_resources.json"
        self.static_dir = Path(__file__).resolve().parent / "static"
        self.static_html_path = self.static_dir / "index.html"
        self.history: List[Dict[str, Any]] = []

    def _attach_route_step_log(self, response_dict: Dict[str, Any]) -> None:
        """Attach per-step traversal metadata to an executed route dictionary.

        Args:
            response_dict: Serialized FinalResponse dictionary.

        Returns:
            None.
        """
        route = response_dict.get("route")
        if not isinstance(route, dict):
            return
        path = route.get("path") or []
        if not path:
            return
        algo = str(route.get("algorithm_used", "A*"))
        route["step_log"] = capture_algorithm_trace(
            self.router.graph, str(path[0]), str(path[-1]), algo
        )

    def _record_history(
        self, payload: Any, response_dict: Dict[str, Any], formatted_text: str
    ) -> None:
        """Append a completed CLI/UI request execution to session history.

        Args:
            payload: Submitted request dictionary.
            response_dict: Serialized FinalResponse dictionary.
            formatted_text: Exact CLI formatted response text.

        Returns:
            None.
        """
        entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "request_id": response_dict.get("request_id", "REQ-LIVE"),
            "user_id": response_dict.get("user_id", "Unknown"),
            "request_type": response_dict.get("request_type", "Unknown"),
            "status": response_dict.get("status", "invalid"),
            "payload": payload if isinstance(payload, dict) else {},
            "response": response_dict,
            "formatted_text": formatted_text,
        }
        self.history.insert(0, entry)
        del self.history[25:]

    def get_bootstrap_data(self) -> Dict[str, Any]:
        """Return campus topology, resource catalog, sample scenario list, and KB metadata.

        Args:
            None.

        Returns:
            Dictionary containing graph nodes/edges, catalog, sample filenames, and KB facts/rules.
        """
        catalog: Dict[str, Any] = {}
        if self.resources_path.exists():
            with open(self.resources_path, "r", encoding="utf-8") as f:
                catalog = json.load(f)

        return {
            "nodes": self.router.graph.nodes,
            "edges": self.router.graph.edges,
            "k_scale": self.router.graph.k_scale,
            "rooms": catalog.get("rooms", {}),
            "slots": catalog.get("slots", {}),
            "samples": list_sample_files(self.sample_dir),
            "sample_meta": list_sample_metadata(self.sample_dir),
            "kb_facts": [repr(f) for f in self.router.kb.facts],
            "kb_rules": [
                {
                    "id": r.rule_id,
                    "source": r.source,
                    "description": r.description,
                }
                for r in self.router.kb.rules
            ],
            "history": self.history,
        }

    def run_payload(self, payload: Any) -> Dict[str, Any]:
        """Execute CLI Option 1 (Submit Structured Request) on the provided payload.

        Args:
            payload: Raw structured request dictionary.

        Returns:
            Dictionary with FinalResponse dict, CLI formatted text, feature vector, and history.
        """
        result = execute_structured_request(self.router, payload)
        resp_dict = result["response"]
        self._attach_route_step_log(resp_dict)
        formatted = result["formatted_text"]
        self._record_history(payload, resp_dict, formatted)
        return {
            "response": resp_dict,
            "formatted_text": formatted,
            "feature_vector": result["feature_vector"],
            "history": self.history,
        }

    def run_sample(self, filename: str) -> Dict[str, Any]:
        """Execute CLI Option 2 (Run Sample Scenario JSON File) cleanly via process_file.

        Args:
            filename: Basename of a JSON file inside data/sample_requests.

        Returns:
            Dictionary containing payload preview, FinalResponse dict, formatted CLI text, and history.

        Raises:
            ValueError: If filename is missing or attempts path traversal.
        """
        result = execute_sample_file(self.router, filename, sample_dir=self.sample_dir)
        resp_dict = result["response"]
        self._attach_route_step_log(resp_dict)
        formatted = result["formatted_text"]
        payload = result["payload"]
        self._record_history(payload, resp_dict, formatted)
        return {
            "filename": result["filename"],
            "payload": payload,
            "response": resp_dict,
            "formatted_text": formatted,
            "feature_vector": result["feature_vector"],
            "history": self.history,
        }

    def run_demo_suite(self) -> Dict[str, Any]:
        """Execute CLI Option 3 (--demo -> evaluate_all_demos) without duplicating logic.

        Args:
            None.

        Returns:
            Dictionary with total_checked, mismatches, per-scenario rows, and full report.
        """
        return evaluate_all_demos(router=self.router)

    def train_ann_benchmark(self) -> Dict[str, Any]:
        """Execute CLI Option 4 (--train-ann) returning both structured analytics and report text.

        Args:
            None.

        Returns:
            Dictionary containing structured ANN benchmark analytics and the CLI report text.
        """
        return evaluate_training_and_comparison(save_models=False)

    def predict_ann_live(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Run shared ANN advisory scoring via cli.preview_ann_priority.

        Args:
            params: Dictionary of role, request_type, ratings, origin, service/resource, and hint.

        Returns:
            Dictionary with feature vector, MLP PriorityResult, and Perceptron explanation.
        """
        return preview_ann_priority(self.router, params)

    def run_module_demo(self, module_key: str) -> Dict[str, Any]:
        """Execute CLI Option 5 (Logic / CSP / Search Module Demo) with structured visual showcase data.

        Args:
            module_key: 'logic', 'csp', or 'search'.

        Returns:
            Dictionary containing module identifier, structured showcase data, and CLI report text.
        """
        norm = module_key.strip().lower()
        report = run_module_demo_cli(module_key)
        showcase: Any = None
        if norm.startswith("csp"):
            showcase = build_csp_showcase_cases(self.router.kb)
        elif norm.startswith("search"):
            showcase = build_search_showcase_cases(self.router.graph)
        elif norm.startswith("logic"):
            showcase = evaluate_logic_demo_queries(self.router.kb)
        return {"module": module_key, "report": report, "showcase": showcase}

    def compare_search(
        self, origin: str, destination: str, depth_limit: int = 4
    ) -> Dict[str, Any]:
        """Delegate 9-algorithm comparison to src.search.demo.compare_search_algorithms.

        Args:
            origin: Starting campus node name.
            destination: Target campus node name.
            depth_limit: Depth limit for Depth-Limited Search (DLS).

        Returns:
            Dictionary containing search comparison rows with per-step trace logs.
        """
        return {
            "results": compare_search_algorithms(
                self.router.graph,
                origin,
                destination,
                depth_limit=depth_limit,
                include_trace=True,
            )
        }

    def run_single_search_trace(
        self, origin: str, destination: str, algorithm: str = "A*", depth_limit: int = 4
    ) -> Dict[str, Any]:
        """Execute a single search algorithm with full step_log for the interactive visualizer.

        Args:
            origin: Starting campus node name.
            destination: Target campus node name.
            algorithm: Algorithm identifier ('BFS', 'A*', 'UCS', 'DFS', 'DLS', 'IDS',
                'Bidirectional BFS', 'Greedy Best-First', 'RBFS').
            depth_limit: Depth limit when running DLS.

        Returns:
            Dictionary containing RouteResult metrics and step_log.
        """
        rows = compare_search_algorithms(
            self.router.graph,
            origin,
            destination,
            depth_limit=depth_limit,
            include_trace=True,
        )
        target = algorithm.strip()
        for row in rows:
            if row["algorithm"] == target or (
                target.startswith("DLS") and row["algorithm"].startswith("DLS")
            ):
                return row
        return rows[0] if rows else {"algorithm": algorithm, "path": [], "step_log": []}

    def query_logic(self, predicate_name: str, args: List[str]) -> Dict[str, Any]:
        """Delegate ground FOL evaluation cleanly to src.logic.demo.evaluate_logic_query.

        Args:
            predicate_name: Predicate symbol name.
            args: List of ground constant arguments.

        Returns:
            Dictionary containing query, entailment flag, proof tree, and explanation.
        """
        return evaluate_logic_query(self.router.kb, predicate_name, args)

    def run_logic_batch(self) -> Dict[str, Any]:
        """Delegate all 21 spec queries + CLI report directly to src.logic.demo.

        Args:
            None.

        Returns:
            Dictionary containing evaluated true/false queries plus the CLI logic_demo report.
        """
        evaluated = evaluate_logic_demo_queries(self.router.kb)
        evaluated["report"] = run_module_demo_cli("logic")
        return evaluated

    def solve_csp_lab(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Delegate interactive CSP booking/heuristic comparison to src.csp.demo.solve_csp_demo_case.

        Args:
            params: Dictionary with resource_id, group_id, preferred_slot, and heuristic flags.

        Returns:
            Dictionary with ok flag, allocation dict, heuristic comparison, or error string.
        """
        return solve_csp_demo_case(
            self.router.kb,
            resource_id=str(params.get("resource_id", "Lab1")),
            group_id=str(params.get("group_id", "G3")),
            preferred_slot=params.get("preferred_slot") or None,
            use_mrv=bool(params.get("use_mrv", True)),
            use_fc=bool(params.get("use_fc", True)),
            use_dh=bool(params.get("use_dh", True)),
            use_lcv=bool(params.get("use_lcv", True)),
            compare_all=bool(params.get("compare_all", False)),
        )


def _make_handler(service: CampusWebService, shutdown_event: Optional[threading.Event] = None):
    """Build a BaseHTTPRequestHandler subclass bound to a CampusWebService instance.

    Args:
        service: Shared CampusWebService instance.
        shutdown_event: Optional threading.Event triggered by /api/shutdown.

    Returns:
        Configured RequestHandler class.
    """

    class CampusRequestHandler(BaseHTTPRequestHandler):
        """HTTP request handler serving static UI assets and JSON API endpoints."""

        def log_message(self, format: str, *args: Any) -> None:
            """Suppress default stderr HTTP request logs to keep output clean.

            Args:
                format: Format string.
                *args: Format arguments.

            Returns:
                None.
            """
            return

        def _send_json(self, status: HTTPStatus, payload: Dict[str, Any]) -> None:
            """Serialize and transmit a JSON HTTP response.

            Args:
                status: HTTPStatus code.
                payload: Response dictionary.

            Returns:
                None.
            """
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status.value)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Any:
            """Read and parse JSON payload from the HTTP request body.

            Args:
                None.

            Returns:
                Decoded JSON value.
            """
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _send_static_file(self, rel_url_path: str) -> None:
            """Serve a validated static file from src/ui/static with safe MIME types.

            Args:
                rel_url_path: Request path beginning with '/static/'.

            Returns:
                None.
            """
            sub_rel = rel_url_path[len("/static/") :].lstrip("/")
            base_dir = service.static_dir.resolve()
            candidate = (base_dir / sub_rel).resolve()
            if base_dir not in candidate.parents or not candidate.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND, {"error": f"Static asset not found: {rel_url_path}"}
                )
                return

            suffix = candidate.suffix.lower()
            mime_map = {
                ".js": "application/javascript; charset=utf-8",
                ".mjs": "application/javascript; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".html": "text/html; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".svg": "image/svg+xml",
                ".png": "image/png",
            }
            content_type = mime_map.get(
                suffix, mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            )
            data = candidate.read_bytes()
            self.send_response(HTTPStatus.OK.value)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            """Handle GET requests for the static HTML UI and bootstrap/demo endpoints.

            Args:
                None.

            Returns:
                None.
            """
            clean_path = self.path.split("?", 1)[0]
            if clean_path in ("/", "/index.html"):
                html_bytes = service.static_html_path.read_bytes()
                self.send_response(HTTPStatus.OK.value)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif clean_path.startswith("/static/"):
                self._send_static_file(clean_path)
            elif clean_path == "/api/bootstrap":
                self._send_json(HTTPStatus.OK, service.get_bootstrap_data())
            elif clean_path == "/api/demo-all":
                self._send_json(HTTPStatus.OK, service.run_demo_suite())
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"})

        def do_POST(self) -> None:
            """Handle POST requests forwarding CLI menu actions cleanly.

            Args:
                None.

            Returns:
                None.
            """
            try:
                body = self._read_json_body()
                if self.path == "/api/run":
                    self._send_json(HTTPStatus.OK, service.run_payload(body))
                elif self.path == "/api/run-sample":
                    self._send_json(
                        HTTPStatus.OK, service.run_sample(str(body.get("filename", "")))
                    )
                elif self.path == "/api/module-demo":
                    self._send_json(
                        HTTPStatus.OK,
                        service.run_module_demo(str(body.get("module", "logic"))),
                    )
                elif self.path == "/api/search-compare":
                    self._send_json(
                        HTTPStatus.OK,
                        service.compare_search(
                            str(body.get("origin", "Main_Gate")),
                            str(body.get("destination", "AI_Lab")),
                            int(body.get("depth_limit", 4)),
                        ),
                    )
                elif self.path == "/api/search-run":
                    self._send_json(
                        HTTPStatus.OK,
                        service.run_single_search_trace(
                            str(body.get("origin", "Main_Gate")),
                            str(body.get("destination", "AI_Lab")),
                            str(body.get("algorithm", "A*")),
                            int(body.get("depth_limit", 4)),
                        ),
                    )
                elif self.path == "/api/logic-query":
                    self._send_json(
                        HTTPStatus.OK,
                        service.query_logic(
                            str(body.get("predicate", "Eligible")),
                            [str(a) for a in body.get("args", ["Ali", "AI"])],
                        ),
                    )
                elif self.path == "/api/logic-batch":
                    self._send_json(HTTPStatus.OK, service.run_logic_batch())
                elif self.path == "/api/csp-solve":
                    self._send_json(HTTPStatus.OK, service.solve_csp_lab(body))
                elif self.path == "/api/ann-predict":
                    self._send_json(HTTPStatus.OK, service.predict_ann_live(body))
                elif self.path == "/api/ann-train":
                    self._send_json(HTTPStatus.OK, service.train_ann_benchmark())
                elif self.path == "/api/shutdown":
                    self._send_json(HTTPStatus.OK, {"status": "shutting_down"})
                    if shutdown_event is not None:
                        shutdown_event.set()
                else:
                    self._send_json(
                        HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {self.path}"}
                    )
            except (json.JSONDecodeError, ValueError, KeyError, TypeError, SmartCampusError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return CampusRequestHandler


def _find_app_browser_executable() -> Optional[str]:
    """Locate Microsoft Edge or Google Chrome on the system for standalone app-window mode.

    Args:
        None.

    Returns:
        Executable path string if found, or None.
    """
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for path_str in candidates:
        if Path(path_str).exists():
            return path_str
    for name in ("msedge", "chrome", "google-chrome", "chromium"):
        found = shutil.which(name)
        if found:
            return found
    return None


def create_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    router: Optional[RequestRouter] = None,
    shutdown_event: Optional[threading.Event] = None,
) -> Tuple[ThreadingHTTPServer, CampusWebService]:
    """Create a configured ThreadingHTTPServer bound to host and port.

    Args:
        host: Bind address (defaults to localhost 127.0.0.1).
        port: TCP port (0 selects an ephemeral free port).
        router: Optional RequestRouter override.
        shutdown_event: Optional threading.Event triggered on /api/shutdown.

    Returns:
        Tuple of (ThreadingHTTPServer instance, CampusWebService instance).
    """
    service = CampusWebService(router=router)
    handler_cls = _make_handler(service, shutdown_event=shutdown_event)
    try:
        server = ThreadingHTTPServer((host, port), handler_cls)
    except OSError:
        server = ThreadingHTTPServer((host, 0), handler_cls)
    return server, service


def launch_web_ui(
    port: int = 8765, open_browser: bool = True, app_mode: bool = True
) -> int:
    """Start the local Smart Campus AI Application server and open it as a desktop window.

    Args:
        port: Preferred localhost TCP port (falls back cleanly if occupied).
        open_browser: Whether to open the UI window automatically.
        app_mode: Prefer dedicated browser app-window mode over a regular browser tab.

    Returns:
        Exit code 0 on clean shutdown.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    shutdown_event = threading.Event()
    server, _ = create_web_server(port=port, shutdown_event=shutdown_event)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}/"

    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    print(f"Smart Campus AI Application running at: {url}")
    app_proc: Optional[subprocess.Popen] = None
    temp_profile_dir: Optional[Path] = None

    if open_browser:
        browser_exe = _find_app_browser_executable() if app_mode else None
        if browser_exe:
            temp_profile_dir = Path(tempfile.mkdtemp(prefix="smart_campus_app_"))
            app_proc = subprocess.Popen(
                [
                    browser_exe,
                    f"--app={url}",
                    f"--user-data-dir={temp_profile_dir}",
                    "--window-size=1380,860",
                    "--no-first-run",
                    "--no-default-browser-check",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("Opened standalone desktop application window. Close the window to exit.")
        else:
            threading.Timer(0.3, lambda: webbrowser.open(url)).start()
            print("Opened in browser. Press Ctrl+C to stop the application.")

    start_time = time.monotonic()
    try:
        while not shutdown_event.is_set():
            if app_proc is not None:
                ret = app_proc.poll()
                if ret is not None:
                    # Only auto-exit if the window stayed open >= 1.5s (not handed off to another process)
                    if time.monotonic() - start_time >= 1.5:
                        break
                    app_proc = None
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\nStopping Smart Campus AI Application...")
    finally:
        server.shutdown()
        server.server_close()
        if temp_profile_dir and temp_profile_dir.exists():
            shutil.rmtree(temp_profile_dir, ignore_errors=True)

    return 0
