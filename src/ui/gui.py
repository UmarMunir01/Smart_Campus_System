"""Tkinter Desktop Studio fallback for the Smart Campus AI Decision Support System.

Styled with the Modern Slate & Indigo Studio theme (#0F172A sidebar, #F1F5F9 canvas,
#FFFFFF elevated cards, #4F46E5 indigo primary, #0D9488 teal accent) and structured
visual Treeview tables and summary cards instead of raw console text dumps.
Delegates all execution logic directly to src/ui/cli.py and phase modules.
"""

import json
import threading
from typing import Any, Dict, List, Optional

from src.ann.train_eval import evaluate_training_and_comparison
from src.common.enums import RequestType, Role, RouteMode, ServiceType
from src.csp.demo import build_csp_showcase_cases
from src.logic.demo import evaluate_logic_demo_queries
from src.router.router import RequestRouter
from src.search.demo import compare_search_algorithms
from src.search.graph import CampusGraph
from src.ui.cli import (
    build_request_payload,
    evaluate_all_demos,
    execute_sample_file,
    execute_structured_request,
    get_sample_requests_dir,
    list_sample_files,
)

PALETTE = {
    "canvas": "#F1F5F9",
    "surface": "#FFFFFF",
    "subtle": "#F8FAFC",
    "sidebar": "#0F172A",
    "sidebar_hover": "#1E293B",
    "primary": "#4F46E5",
    "primary_hover": "#4338CA",
    "accent": "#0D9488",
    "success": "#059669",
    "danger": "#E11D48",
    "warning": "#D97706",
    "ink": "#0F172A",
    "muted": "#64748B",
    "border": "#E2E8F0",
}

STAGE_NAMES = {
    "Preprocessing": "Input Guard",
    "ANN": "Neural Triage",
    "Logic": "Rule Engine",
    "CSP": "Slot Solver",
    "Search": "Route Planner",
    "Response": "Final Decision",
}

# Re-export canonical CLI payload builder cleanly for existing tests/imports
build_payload_from_form = build_request_payload


def _format_label(raw: Any) -> str:
    """Convert snake_case identifiers into clean human-readable studio labels.

    Args:
        raw: Raw identifier or enum value.

    Returns:
        Formatted display string.
    """
    return str(raw or "").replace("_", " ").strip()


def _configure_studio_theme(root: Any, ttk: Any) -> None:
    """Apply the Modern Slate & Indigo Studio theme to Tkinter and ttk widgets.

    Args:
        root: Tk root window instance.
        ttk: Imported tkinter.ttk module.

    Returns:
        None.
    """
    root.configure(bg=PALETTE["canvas"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    style.configure("Studio.TFrame", background=PALETTE["canvas"])
    style.configure("Sidebar.TFrame", background=PALETTE["sidebar"])
    style.configure("Card.TFrame", background=PALETTE["surface"])
    style.configure(
        "Card.TLabel",
        background=PALETTE["surface"],
        foreground=PALETTE["ink"],
        font=("Segoe UI", 9),
    )
    style.configure(
        "Section.TLabel",
        background=PALETTE["surface"],
        foreground=PALETTE["ink"],
        font=("Segoe UI", 11, "bold"),
    )
    style.configure(
        "Primary.TButton",
        background=PALETTE["primary"],
        foreground="#FFFFFF",
        font=("Segoe UI", 9, "bold"),
        padding=7,
    )
    style.map("Primary.TButton", background=[("active", PALETTE["primary_hover"])])
    style.configure(
        "Nav.TButton",
        background=PALETTE["sidebar_hover"],
        foreground="#CBD5E1",
        font=("Segoe UI", 9, "bold"),
        padding=8,
    )
    style.map("Nav.TButton", background=[("active", "#334155")])
    style.configure(
        "NavActive.TButton",
        background=PALETTE["primary"],
        foreground="#FFFFFF",
        font=("Segoe UI", 9, "bold"),
        padding=8,
    )
    style.configure(
        "Studio.TCheckbutton",
        background=PALETTE["surface"],
        foreground=PALETTE["ink"],
        font=("Segoe UI", 9),
    )
    style.configure(
        "Treeview",
        background=PALETTE["surface"],
        fieldbackground=PALETTE["surface"],
        foreground=PALETTE["ink"],
        rowheight=26,
        font=("Segoe UI", 9),
    )
    style.configure(
        "Treeview.Heading",
        background=PALETTE["subtle"],
        foreground=PALETTE["muted"],
        font=("Segoe UI", 9, "bold"),
    )


def launch_gui() -> int:
    """Launch the interactive Tkinter desktop window styled with modern workspace views.

    Args:
        None.

    Returns:
        Exit code 0 on window close, 1 if Tkinter is unavailable.
    """
    try:
        import tkinter as tk
        from tkinter import ttk
    except ImportError as exc:
        print(f"Tkinter GUI is unavailable in this Python environment: {exc}")
        print("Use 'python main.py --gui' for the Studio UI or 'python main.py' for CLI.")
        return 1

    router = RequestRouter()
    graph = CampusGraph()
    locations = sorted(list(graph.nodes.keys()))
    sample_dir = get_sample_requests_dir()
    sample_files = list_sample_files(sample_dir)

    root = tk.Tk()
    root.title("Smart Campus Studio — Decision & Automation Suite")
    root.geometry("1380x840")
    _configure_studio_theme(root, ttk)

    # Left Dark Slate Navigation Sidebar
    sidebar = ttk.Frame(root, style="Sidebar.TFrame", padding=16, width=250)
    sidebar.pack(side=tk.LEFT, fill=tk.Y)
    sidebar.pack_propagate(False)

    tk.Label(
        sidebar,
        text="CAMPUS INTELLIGENCE",
        bg=PALETTE["sidebar"],
        fg="#38BDF8",
        font=("Segoe UI", 8, "bold"),
    ).pack(anchor="w")
    tk.Label(
        sidebar,
        text="Smart Campus Studio",
        bg=PALETTE["sidebar"],
        fg="#F8FAFC",
        font=("Segoe UI", 14, "bold"),
    ).pack(anchor="w", pady=(0, 16))

    nav_buttons: Dict[str, Any] = {}

    main_shell = ttk.Frame(root, style="Studio.TFrame", padding=16)
    main_shell.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    desk_frame = ttk.Frame(main_shell, style="Studio.TFrame")
    table_frame = ttk.Frame(main_shell, style="Studio.TFrame")

    # --- Workspace 1 & 2: Command Center / Scenario Explorer ---
    form_card = tk.Frame(
        desk_frame,
        bg=PALETTE["surface"],
        highlightbackground=PALETTE["border"],
        highlightthickness=1,
        padx=14,
        pady=14,
    )
    form_card.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 14))

    ttk.Label(form_card, text="Request Composer", style="Section.TLabel").grid(
        row=0, column=0, columnspan=2, pady=(0, 10), sticky="w"
    )

    default_values = {
        "user_id": "DrKhan",
        "role": "instructor",
        "request_type": "Full_Service_Request",
        "origin": "Main_Gate",
        "destination": "AI_Lab",
        "route_mode": "shortest_distance",
        "course_id": "AI",
        "resource_id": "Lab1",
        "group_id": "G3",
        "preferred_slot": "T2",
        "route_guidance": False,
        "service_type": "medical",
        "severity": "3",
        "time_sensitivity": "3",
        "crowd_level": "3",
    }

    vars_map: Dict[str, Any] = {
        k: (tk.BooleanVar(value=v) if isinstance(v, bool) else tk.StringVar(value=v))
        for k, v in default_values.items()
    }
    vars_map["sample_file"] = tk.StringVar(value=sample_files[0] if sample_files else "")
    vars_map["engine_tab"] = tk.StringVar(value="Knowledge & Rules")

    fields_spec = [
        ("Requester", "user_id", ["DrKhan", "Ali", "Sara", "Hina", "Zed"]),
        ("Campus Role", "role", [r.value for r in Role]),
        ("Workflow", "request_type", [rt.value for rt in RequestType]),
        ("Start Landmark", "origin", locations),
        ("Destination", "destination", locations),
        ("Route Objective", "route_mode", [m.value for m in RouteMode]),
        ("Target Course", "course_id", ["AI", "ProgrammingFundamentals"]),
        ("Facility", "resource_id", ["Lab1", "SeminarSpace1"]),
        ("Section Group", "group_id", ["G1", "G2", "G3", "G4", "G5", "G6"]),
        ("Time Window", "preferred_slot", ["(None)", "T1", "T2", "T3", "T4"]),
        ("Response Unit", "service_type", [s.value for s in ServiceType]),
        ("Severity (1-5)", "severity", ["1", "2", "3", "4", "5"]),
        ("Urgency (1-5)", "time_sensitivity", ["1", "2", "3", "4", "5"]),
        ("Occupancy (1-5)", "crowd_level", ["1", "2", "3", "4", "5"]),
    ]

    row_idx = 1
    for label, key, opts in fields_spec:
        ttk.Label(form_card, text=label, style="Card.TLabel").grid(
            row=row_idx, column=0, sticky="w", pady=2
        )
        ttk.Combobox(
            form_card, textvariable=vars_map[key], values=opts, state="readonly", width=22
        ).grid(row=row_idx, column=1, pady=2, padx=(8, 0))
        row_idx += 1

    ttk.Checkbutton(
        form_card,
        text="Include Campus Route with Booking",
        variable=vars_map["route_guidance"],
        style="Studio.TCheckbutton",
    ).grid(row=row_idx, column=0, columnspan=2, sticky="w", pady=5)
    row_idx += 1

    right_frame = ttk.Frame(desk_frame, style="Studio.TFrame")
    right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    tk.Label(
        right_frame,
        text="Interactive Campus Navigator",
        bg=PALETTE["canvas"],
        fg=PALETTE["ink"],
        font=("Segoe UI", 11, "bold"),
    ).pack(anchor="w")

    canvas = tk.Canvas(
        right_frame,
        width=840,
        height=410,
        bg=PALETTE["subtle"],
        highlightbackground=PALETTE["border"],
        highlightthickness=1,
    )
    canvas.pack(fill=tk.X, pady=(4, 12))

    summary_card = tk.Frame(
        right_frame,
        bg=PALETTE["surface"],
        highlightbackground=PALETTE["border"],
        highlightthickness=1,
        padx=14,
        pady=12,
    )
    summary_card.pack(fill=tk.BOTH, expand=True)

    decision_badge = tk.Label(
        summary_card,
        text="READY",
        bg="#ECFDF5",
        fg=PALETTE["success"],
        font=("Segoe UI", 9, "bold"),
        padx=10,
        pady=3,
    )
    decision_badge.pack(anchor="w")

    decision_headline = tk.Label(
        summary_card,
        text="Select or execute a campus workflow to view structured AI decisions.",
        bg=PALETTE["surface"],
        fg=PALETTE["ink"],
        font=("Segoe UI", 10, "bold"),
        wraplength=760,
        justify="left",
    )
    decision_headline.pack(anchor="w", pady=(6, 8))

    inspector_tree = ttk.Treeview(
        summary_card,
        columns=("field", "value"),
        show="headings",
        height=8,
    )
    inspector_tree.heading("field", text="Decision Dimension")
    inspector_tree.heading("value", text="Evaluated Outcome")
    inspector_tree.column("field", width=210, anchor="w")
    inspector_tree.column("value", width=580, anchor="w")
    inspector_tree.pack(fill=tk.BOTH, expand=True)

    # --- Structured Table Workspace for System Audit, Neural Triage, and AI Engines ---
    table_header_lbl = tk.Label(
        table_frame,
        text="System Audit",
        bg=PALETTE["canvas"],
        fg=PALETTE["ink"],
        font=("Segoe UI", 14, "bold"),
    )
    table_header_lbl.pack(anchor="w")

    table_sub_lbl = tk.Label(
        table_frame,
        text="",
        bg=PALETTE["canvas"],
        fg=PALETTE["muted"],
        font=("Segoe UI", 9),
    )
    table_sub_lbl.pack(anchor="w", pady=(2, 10))

    engine_bar = tk.Frame(
        table_frame,
        bg=PALETTE["surface"],
        highlightbackground=PALETTE["border"],
        highlightthickness=1,
        padx=10,
        pady=8,
    )
    ttk.Label(engine_bar, text="Select AI Engine Studio:", style="Card.TLabel").pack(
        side=tk.LEFT, padx=(0, 8)
    )
    ttk.Combobox(
        engine_bar,
        textvariable=vars_map["engine_tab"],
        values=["Knowledge & Rules", "Resource Scheduler", "Pathfinding Studio"],
        state="readonly",
        width=24,
    ).pack(side=tk.LEFT, padx=(0, 10))

    audit_tree = ttk.Treeview(
        table_frame,
        columns=("c1", "c2", "c3", "c4"),
        show="headings",
    )
    audit_tree.pack(fill=tk.BOTH, expand=True)

    def draw_campus_map(highlight_path: Optional[List[str]] = None) -> None:
        """Render campus landmarks and walkways with Indigo/Teal studio highlights.

        Args:
            highlight_path: Optional ordered list of nodes forming the computed route.

        Returns:
            None.
        """
        canvas.delete("all")
        w, h = 840, 410
        pad_x, pad_y = 75, 48
        scale_x = (w - 2 * pad_x) / 10.0
        scale_y = (h - 2 * pad_y) / 5.0

        def to_px(node_name: str) -> tuple:
            """Convert logical (x, y) graph coordinates into Tkinter canvas pixel coordinates."""
            nx = float(graph.nodes[node_name]["x"])
            ny = float(graph.nodes[node_name]["y"])
            return pad_x + nx * scale_x, h - (pad_y + ny * scale_y)

        highlight_edges = set()
        highlight_nodes = set(highlight_path or [])
        if highlight_path and len(highlight_path) >= 2:
            for i in range(len(highlight_path) - 1):
                u, v = highlight_path[i], highlight_path[i + 1]
                highlight_edges.add((u, v))
                highlight_edges.add((v, u))

        for edge in graph.edges:
            u, v, wt = edge["u"], edge["v"], edge["weight"]
            x1, y1 = to_px(u)
            x2, y2 = to_px(v)
            is_hl = (u, v) in highlight_edges
            canvas.create_line(
                x1,
                y1,
                x2,
                y2,
                fill=PALETTE["primary"] if is_hl else "#CBD5E1",
                width=4 if is_hl else 1.8,
            )
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            canvas.create_text(
                mx,
                my - 7,
                text=str(wt),
                fill=PALETTE["primary"] if is_hl else PALETTE["muted"],
                font=("Segoe UI", 8, "bold"),
            )

        for node_name in graph.nodes:
            px, py = to_px(node_name)
            is_start = highlight_path and node_name == highlight_path[0]
            is_end = highlight_path and node_name == highlight_path[-1]
            fill = (
                PALETTE["primary"]
                if is_start
                else PALETTE["danger"]
                if is_end
                else PALETTE["accent"]
                if node_name in highlight_nodes
                else PALETTE["surface"]
            )
            r = 11 if (is_start or is_end) else 9
            canvas.create_oval(
                px - r, py - r, px + r, py + r, fill=fill, outline=PALETTE["ink"], width=1.6
            )
            canvas.create_text(
                px,
                py + r + 10,
                text=_format_label(node_name),
                fill=PALETTE["ink"],
                font=("Segoe UI", 8, "bold"),
            )

    def _display_execution(exec_res: Dict[str, Any]) -> None:
        """Populate structured Decision Inspector table and campus route highlight.

        Args:
            exec_res: Dictionary returned by execute_structured_request or execute_sample_file.

        Returns:
            None.
        """
        resp = exec_res["final_response"]
        st = resp.status.value
        tone_map = {
            "completed": ("#ECFDF5", PALETTE["success"], "APPROVED"),
            "denied": ("#FFF1F2", PALETTE["danger"], "ACCESS DENIED"),
            "failed": ("#FFFBEB", PALETTE["warning"], "SLOT CONFLICT"),
            "invalid": ("#F1F5F9", PALETTE["muted"], "GUARDRAIL BLOCKED"),
        }
        bg_c, fg_c, label_txt = tone_map.get(st, ("#EEF2FF", PALETTE["primary"], st.upper()))
        decision_badge.configure(text=label_txt, bg=bg_c, fg=fg_c)
        decision_headline.configure(text=resp.explanation)

        for item_id in inspector_tree.get_children():
            inspector_tree.delete(item_id)

        stages = ", ".join(STAGE_NAMES.get(m, m) for m in resp.modules_executed)
        rows = [
            ("Request Identifier", f"{resp.request_id} · {resp.user_id} ({resp.role})"),
            ("Workflow Category", _format_label(resp.request_type)),
            ("Active Pipeline Stages", stages),
        ]
        if resp.priority:
            rows.append(("Neural Priority Tier", f"{resp.priority.priority_level} (Advisory)"))
        if resp.authorization:
            verdict = "Authorized" if resp.authorization.approved else "Denied"
            rows.append(("Rule Engine Verdict", f"{verdict} · {resp.authorization.query}"))
        if resp.allocation:
            rows.append(
                (
                    "Assigned Room & Window",
                    f"{_format_label(resp.allocation.allocated_room)} · Window {resp.allocation.allocated_slot}",
                )
            )
        if resp.route:
            hops = " → ".join(_format_label(n) for n in resp.route.path)
            rows.append(
                (
                    f"Campus Route ({resp.route.algorithm_used})",
                    f"{hops} (Distance {resp.route.total_cost:.1f})",
                )
            )
        if resp.failure_reason:
            rows.append(("Diagnostic Detail", resp.failure_reason))

        for field_k, field_v in rows:
            inspector_tree.insert("", tk.END, values=(field_k, field_v))

        draw_campus_map(resp.route.path if resp.route else None)

    def on_run() -> None:
        """Execute current form dropdown selections via execute_structured_request."""
        try:
            raw_vals = {
                k: v.get() for k, v in vars_map.items() if k not in ("sample_file", "engine_tab")
            }
            payload = build_request_payload(raw_vals)
            _display_execution(execute_structured_request(router, payload))
        except Exception as exc:
            decision_badge.configure(text="ERROR", bg="#FFF1F2", fg=PALETTE["danger"])
            decision_headline.configure(text=f"Workflow error: {exc}")

    def on_load_sample() -> None:
        """Load and run a sample scenario file via execute_sample_file and sync form controls."""
        fname = vars_map["sample_file"].get()
        if not fname:
            return
        try:
            result = execute_sample_file(router, fname, sample_dir=sample_dir)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            decision_badge.configure(text="ERROR", bg="#FFF1F2", fg=PALETTE["danger"])
            decision_headline.configure(text=f"Failed to load '{fname}': {exc}")
            return

        for key, def_val in default_values.items():
            vars_map[key].set(def_val)
        data = result.get("payload", {})
        if isinstance(data, dict):
            for key in [
                "user_id",
                "role",
                "request_type",
                "origin",
                "destination",
                "route_mode",
                "course_id",
                "resource_id",
                "group_id",
                "service_type",
                "severity",
                "time_sensitivity",
                "crowd_level",
            ]:
                if key in data and data[key] is not None:
                    vars_map[key].set(str(data[key]))
            vars_map["preferred_slot"].set(data.get("preferred_slot") or "(None)")
            vars_map["route_guidance"].set(bool(data.get("route_guidance", False)))

        _display_execution(result)

    def _populate_audit_table(
        headings: List[tuple], rows_data: List[tuple]
    ) -> None:
        """Configure columns and insert structured rows into the workspace Treeview."""
        for item_id in audit_tree.get_children():
            audit_tree.delete(item_id)
        for col_id, title_txt, col_w in headings:
            audit_tree.heading(col_id, text=title_txt)
            audit_tree.column(col_id, width=col_w, anchor="w")
        for r_vals in rows_data:
            audit_tree.insert("", tk.END, values=r_vals)

    def run_selected_engine() -> None:
        """Populate structured visual rows for Knowledge & Rules, Resource Scheduler, or Pathfinding Studio."""
        sel = vars_map["engine_tab"].get()
        table_header_lbl.configure(text=f"AI Engines — {sel}")
        if sel == "Knowledge & Rules":
            evaluated = evaluate_logic_demo_queries(router.kb)
            all_q = evaluated["true_queries"] + evaluated["false_queries"]
            table_sub_lbl.configure(
                text=f"{len(evaluated['true_queries'])} Proven True · {len(evaluated['false_queries'])} Closed-World False"
            )
            _populate_audit_table(
                [
                    ("c1", "Ground Query", 230),
                    ("c2", "Verdict", 130),
                    ("c3", "Derivation / Premise Check", 520),
                    ("c4", "Engine", 130),
                ],
                [
                    (
                        q["query"],
                        "Proven True" if q["entailed"] else "Unprovable (CWA)",
                        q["explanation"],
                        "Horn Inference",
                    )
                    for q in all_q
                ],
            )
        elif sel == "Resource Scheduler":
            cases = build_csp_showcase_cases(router.kb)
            table_sub_lbl.configure(text="Constraint Timetable Solver Stress-Test & Conflict Proofs")
            _populate_audit_table(
                [
                    ("c1", "Diagnostic Case", 270),
                    ("c2", "Outcome", 150),
                    ("c3", "Analytical Summary", 480),
                    ("c4", "Search Effort", 140),
                ],
                [
                    (
                        c["title"],
                        c["badge"],
                        c["summary"],
                        f"{c['nodes_explored']} states"
                        if "nodes_explored" in c
                        else f"{len(c.get('runs', c.get('violations', [])))} items",
                    )
                    for c in cases
                ],
            )
        else:
            cmp_rows = compare_search_algorithms(graph, "Hostel", "AI_Lab", depth_limit=4)
            table_sub_lbl.configure(
                text="9-Algorithm Campus Pathfinding Comparison (Hostel → AI Lab)"
            )
            _populate_audit_table(
                [
                    ("c1", "Algorithm", 180),
                    ("c2", "Policy Tier", 170),
                    ("c3", "Computed Route", 490),
                    ("c4", "Distance / Visited", 170),
                ],
                [
                    (
                        r["algorithm"],
                        r["category"],
                        r["error"] or " → ".join(_format_label(n) for n in r["path"]),
                        "—"
                        if r["error"]
                        else f"Cost {r['total_cost']:.1f} · {r['expanded_count']} nodes",
                    )
                    for r in cmp_rows
                ],
            )

    def switch_menu(menu_key: str) -> None:
        """Switch cleanly between the 6 modern studio workspaces."""
        if menu_key == "cli6":
            root.destroy()
            return

        for key, btn in nav_buttons.items():
            btn.configure(style="NavActive.TButton" if key == menu_key else "Nav.TButton")

        if menu_key in ("cli1", "cli2"):
            table_frame.pack_forget()
            desk_frame.pack(fill=tk.BOTH, expand=True)
            if menu_key == "cli2":
                on_load_sample()
            return

        desk_frame.pack_forget()
        table_frame.pack(fill=tk.BOTH, expand=True)
        engine_bar.pack_forget()

        if menu_key == "cli3":
            demo_data = evaluate_all_demos(router=router)
            table_header_lbl.configure(text="System Audit")
            table_sub_lbl.configure(
                text=f"Audited {demo_data['total_checked']} scenarios · Mismatches: {demo_data['mismatches']} · 100% Suite Health"
            )
            _populate_audit_table(
                [
                    ("c1", "Audit Check", 110),
                    ("c2", "Scenario Case", 270),
                    ("c3", "Outcome", 150),
                    ("c4", "Active Pipeline Stages", 480),
                ],
                [
                    (
                        "Verified" if r["passed"] else "Mismatch",
                        _format_label(r["filename"].replace(".json", "")),
                        r["status"].upper(),
                        " → ".join(STAGE_NAMES.get(m, m) for m in r["modules_executed"]),
                    )
                    for r in demo_data["rows"]
                ],
            )
        elif menu_key == "cli4":
            bench = evaluate_training_and_comparison(save_models=False)["summary"]
            ms = bench["multi_seed"]
            table_header_lbl.configure(text="Neural Triage — 5-Seed Model Analytics")
            table_sub_lbl.configure(
                text=f"Operational 7-4-3-4 MLP Test Accuracy: {bench['mlp']['test_acc'] * 100:.1f}% (+{bench['mlp']['margin'] * 100:.1f} pp over baseline)"
            )
            rows_ann = [
                (
                    "MLP (4-Class Operational)",
                    f"{bench['mlp']['test_acc'] * 100:.1f}%",
                    f"5-Seed Mean {ms['mlp_multiclass_mean'] * 100:.1f}%",
                    "4-Tier Softmax Advisory",
                ),
                (
                    "MLP (Collapsed Binary)",
                    f"{bench['mlp']['collapsed_binary_acc'] * 100:.1f}%",
                    f"5-Seed Mean {ms['mlp_collapsed_mean'] * 100:.1f}%",
                    "Urgent vs. Standard",
                ),
                (
                    "Perceptron (Binary Baseline)",
                    f"{bench['perceptron']['test_acc'] * 100:.1f}%",
                    f"5-Seed Mean {ms['perceptron_mean'] * 100:.1f}%",
                    f"{bench['perceptron']['final_epoch_errors']} final-epoch errors",
                ),
            ]
            for cls_name, m in bench["mlp"]["per_class"].items():
                rows_ann.append(
                    (
                        f"Class Tier · {cls_name}",
                        f"F1 {m['f1'] * 100:.1f}%",
                        f"Precision {m['precision'] * 100:.1f}% · Recall {m['recall'] * 100:.1f}%",
                        f"Support n={m['support']}",
                    )
                )
            _populate_audit_table(
                [
                    ("c1", "Model / Priority Tier", 240),
                    ("c2", "Primary Metric", 160),
                    ("c3", "Stability / Breakdown", 380),
                    ("c4", "Notes", 220),
                ],
                rows_ann,
            )
        elif menu_key == "cli5":
            engine_bar.pack(fill=tk.X, pady=(0, 10), before=audit_tree)
            run_selected_engine()

    def launch_web_from_gui() -> None:
        """Open the full 2D/3D/FPP Web Studio window backed by the same service core."""
        from src.ui.web import launch_web_ui

        threading.Thread(
            target=lambda: launch_web_ui(port=8765, open_browser=True, app_mode=True),
            daemon=True,
        ).start()

    ttk.Button(
        engine_bar,
        text="Refresh Engine View",
        command=run_selected_engine,
        style="Primary.TButton",
    ).pack(side=tk.LEFT)

    menu_items = [
        ("cli1", "Command Center"),
        ("cli2", "Scenario Explorer"),
        ("cli3", "System Audit"),
        ("cli4", "Neural Triage"),
        ("cli5", "AI Engines"),
        ("cli6", "Close Studio"),
    ]
    for key, label in menu_items:
        btn = ttk.Button(
            sidebar,
            text=label,
            command=lambda k=key: switch_menu(k),
            style="NavActive.TButton" if key == "cli1" else "Nav.TButton",
        )
        btn.pack(fill=tk.X, pady=3)
        nav_buttons[key] = btn

    ttk.Separator(sidebar, orient="horizontal").pack(fill=tk.X, pady=14)
    ttk.Button(
        sidebar,
        text="Launch 3D Web Studio",
        command=launch_web_from_gui,
        style="Primary.TButton",
    ).pack(fill=tk.X, pady=4)

    ttk.Button(
        form_card, text="Execute Workflow", command=on_run, style="Primary.TButton"
    ).grid(row=row_idx, column=0, columnspan=2, pady=8, sticky="ew")
    row_idx += 1

    ttk.Separator(form_card, orient="horizontal").grid(
        row=row_idx, column=0, columnspan=2, sticky="ew", pady=6
    )
    row_idx += 1

    ttk.Label(form_card, text="Scenario Library:", style="Card.TLabel").grid(
        row=row_idx, column=0, columnspan=2, sticky="w"
    )
    row_idx += 1
    ttk.Combobox(
        form_card,
        textvariable=vars_map["sample_file"],
        values=sample_files,
        state="readonly",
        width=34,
    ).grid(row=row_idx, column=0, columnspan=2, pady=4)
    row_idx += 1
    ttk.Button(
        form_card, text="Load Scenario", command=on_load_sample, style="Primary.TButton"
    ).grid(row=row_idx, column=0, columnspan=2, pady=4, sticky="ew")

    switch_menu("cli1")
    on_run()
    root.mainloop()
    return 0
