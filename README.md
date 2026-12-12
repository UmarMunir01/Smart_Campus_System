# Smart Campus AI Decision Support and Automation System

**Course:** AL2002 Artificial Intelligence Lab (Fall 2026, NUCES)  
**Architecture:** One integrated pipeline platform where a structured user request is validated by **Preprocessing**, dispatched by the **Request Router** according to `request_type`, processed only by the required AI modules (**ANN**, **Logic/KB**, **CSP**, **Search**), and merged by the **Final Response Layer** into a single explained output.

> **Synthetic Data Warning:** All ANN training data (`data/ann_dataset.csv`), KB scenarios, and campus graph weights are **synthetic** for academic demonstration and do not represent real university data or real-world clinical/safety reliability.

---

## Python Compatibility & Tested Versions

- **Python Support:** Tested on 3.14.7; expected to work on 3.11+ (static scan only, not run). The codebase uses only standard library modules (no third-party runtime dependencies) and an AST/import scan confirms no Python 3.12+ syntax or stdlib features.

---

## Professor Requirements vs. Design Decisions

| Aspect | Professor Requirement (Brief / Diagrams) | Design Decision (Project Implementation) |
| :--- | :--- | :--- |
| **Pipeline Routing** | `request_type` determines which modules run; not every request runs every module. | 5 request types (`Navigation_Only`, `Eligibility_Check`, `Booking_or_Scheduling`, `Urgent_Service_Request`, `Full_Service_Request`) routed via `RequestRouter`. |
| **ANN Role** | Predicts priority **only**; never approves, rejects, or replaces Logic. | Pure-Python `7-4-3-4` MLP (operational) + binary Perceptron (baseline only); `PriorityPredictor` exposes zero authorization methods. |
| **Logic / KB** | Sole authorization gatekeeper; stops execution on denial and explains why. | Horn-clause Forward/Backward Chaining with Closed-World Assumption; soft `_issued_by_authorize` guard checked by CSP; `E1`–`E4` & `B1`–`B2` rules extend diagram `R1`–`R4`. |
| **CSP Scheduler** | Runs only when allocation is needed and **never** before Logic approval. | `G1`–`G6` scheduling + single-variable `U1` urgent service allocation using Backtracking + MRV + DH + LCV + Forward Checking. |
| **Search / Navigation** | BFS / UCS / A* on campus graph (`13` nodes, `19` edges, scaled Euclidean `h(n)`). | `K = 1/3` computed dynamically from loaded graph; `fewest_stops` uses BFS, `shortest_distance` uses A* (or UCS fallback); Master Diagram comparison algorithms (`DFS`, `DLS`, `IDS`, `Bidirectional`, `Greedy`, `RBFS`) isolated in `src/search/comparison.py`. |
| **Interface & Deliverables** | CLI/GUI, comprehensive tests (`146`), viva-ready explanations, submission ZIP, Word & PDF reports. | Single CLI logic core (`src/ui/cli.py`) powering Interactive CLI `1..6`, Editorial Desktop App (`--gui`/`--web`, `Launch_Smart_Campus_GUI.bat`), Tkinter fallback (`--tk`), and `tools/` report & ZIP builders. |

---

## Windows PowerShell Setup

Open PowerShell in the project root (`AI-Smester-Project`):

```powershell
# 1. If script execution is blocked when activating venv, allow local scripts once:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pytest for running the test suite (optional: python-docx for Word report generation)
pip install pytest
```

---

## Run Commands

```powershell
# Launch Desktop Application directly on Windows (no terminal typing)
Launch_Smart_Campus_GUI.bat

# Or launch Desktop App UI / classic Tkinter / interactive CLI from PowerShell:
python main.py --gui     # Desktop Application window (alias: --web)
python main.py --tk      # Classic Tkinter desktop fallback
python main.py           # Interactive CLI menu (1..6; Ctrl+C / EOF safe)

# Run all 25 end-to-end sample & invalid scenarios and write docs/outputs/demo_output.txt
python main.py --demo

# Run a single JSON request file end-to-end
python main.py --request data\sample_requests\s5_full_drkhan.json

# Train and benchmark ANN models (regenerates data/models/*.json and docs/outputs/ann_report.txt)
python main.py --train-ann

# Run individual module demos (writes docs/outputs/*_demo.txt)
python main.py --demo-logic
python main.py --demo-csp
python main.py --demo-search
```

---

## How to Run Tests

```powershell
python -m pytest -v
```

See [docs/testing.md](docs/testing.md) for a breakdown of all 12 test files.

---

## Folder Guide

```text
AI-Smester-Project/
├── Launch_Smart_Campus_GUI.bat # One-click Windows launcher for Desktop App UI
├── main.py                     # CLI, --demo, --request, --gui/--web & --tk entry point
├── src/
│   ├── common/                 # Enums, dataclasses, exceptions, logging setup
│   ├── preprocessing/          # Input normalization, validation, 7-feature builder
│   ├── ann/                    # Pure-Python Perceptron, 7-4-3-4 MLP, dataset, training/eval
│   ├── logic/                  # FOL terms, KB loader, forward/backward chaining, explanations
│   ├── csp/                    # CSPProblem, constraints, Backtracking + MRV/DH/LCV/FC solver
│   ├── search/                 # CampusGraph, BFS, UCS, A* (dynamic K), policy & comparison algos
│   ├── router/                 # RequestRouter orchestrating module pipelines
│   ├── response/               # FinalResponse builder and formatter
│   └── ui/                     # Shared CLI core, HTTP Desktop App server (static/index.html), Tkinter fallback
├── data/
│   ├── models/                 # Saved ANN weights (*.json) + README.md
│   ├── sample_requests/        # 15 scenario JSONs, 10 invalid JSONs, expected_outcomes.json
│   ├── ann_dataset.csv         # Synthetic 600-row dataset with config hash header
│   ├── campus_graph.json       # 13 nodes, 19 weighted edges, coordinates
│   ├── campus_resources.json   # Resources, rooms, capabilities, slots T1..T4
│   ├── csp_problem.json        # Groups G1..G6 and diagram constraints
│   └── knowledge_base.json     # Base facts and Horn rules (R1..R4, E1..E4, B1..B2)
├── tests/                      # 12 unit, integration, edge-case, consistency, quality test files (146 tests)
├── screenshots/                # Captured CLI, test, and Desktop App GUI PNG screenshots
├── docs/
│   ├── outputs/                # Generated demo transcripts and ANN report
│   ├── report/                 # Word & PDF report skeletons and generated reports
│   ├── testing.md              # Test suite coverage guide
│   ├── viva_prep.md            # Viva Q&A and 5-minute demo script
│   ├── screenshot_checklist.md # Numbered screenshot guide
│   └── requirements_traceability.md
├── submission/                 # Final packaged <ID1>_<ID2>_<ID3>_Project.zip output directory
└── tools/
    ├── make_submission_zip.py  # Builds submission/<IDs>_Project.zip
    └── build_report_docx.py    # Builds Word (.docx) + PDF report with screenshots & source code
```

---

## Assumptions

- Campus locations, rooms, and users are fixed to the curated JSON catalogs in `data/`.
- `data/models/*.json` and `data/ann_dataset.csv` are pre-generated; if missing, `PriorityPredictor` or `load_dataset` regenerates them deterministically using fixed seeds.
- Standard input/output uses UTF-8 encoding.

---

## Known Limitations

1. **Synthetic Labels from a Deterministic Rule:** `data/ann_dataset.csv` is generated by a linear scoring rule, so high test accuracy reflects rule recoverability rather than real-world campus reliability. Softmax outputs are class probabilities (not calibrated).
2. **Perceptron Non-Convergence in 50 Epochs:** Under fixed hyperparameters (`lr=0.1`, `epochs=50`), the binary Perceptron does not reach zero training error (`11` final-epoch errors on seed `42`).
3. **Soft Approval Guard:** `ApprovalResult._issued_by_authorize` is a Python attribute guard preventing accidental direct CSP calls without `authorize()`, not a cryptographic signature.
4. **Diagnostic CSP Conflict Explanation:** On unsatisfiable CSPs, the solver reports the most frequently triggered conflict as a diagnostic aid; the mathematical proof of no solution is the exhausted backtracking search, not a Minimal Unsatisfiable Core (MUS).
5. **Ordinal Encodings in ANN Features:** `role` and `request_type` are mapped to ordinal scalars in `[0, 1]` rather than one-hot vectors to keep the network compact (`7-4-3-4`).
6. **Closed-World Assumption (CWA):** Any fact not present in `data/knowledge_base.json` or derivable by its Horn rules is treated as false.
7. **Design Extensions Beyond the FOL Diagram:** Rules `E1`–`E4` (registration/urgent service eligibility) and `B1`–`B2` (booking authorization) extend the professor's original `R1`–`R4` diagram to connect Logic to all 5 pipeline request types.
