

import argparse
import os
import sys
from pathlib import Path

from src.common.logging_setup import setup_logging


def parse_arguments(args=None) -> argparse.Namespace:
    """Parse command line arguments for the application.

    Args:
        args: List of command-line argument strings, or None to read sys.argv.

    Returns:
        Parsed Namespace object containing active CLI flags.
    """
    parser = argparse.ArgumentParser(
        description="Smart Campus AI Decision Support and Automation System"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run comprehensive test scenarios and compare against expected outcomes",
    )
    parser.add_argument(
        "--request",
        type=str,
        help="Path to a JSON file containing a single structured user request",
    )
    parser.add_argument(
        "--train-ann",
        action="store_true",
        help="Train Perceptron and MLP priority models from scratch and print comparison",
    )
    parser.add_argument(
        "--demo-logic",
        action="store_true",
        help="Run all expected FOL KB true and not-entailed queries and write docs/outputs/logic_demo.txt",
    )
    parser.add_argument(
        "--demo-csp",
        action="store_true",
        help="Run all five Phase 5 CSP scheduler demonstrations and write docs/outputs/csp_demo.txt",
    )
    parser.add_argument(
        "--demo-search",
        action="store_true",
        help="Run Phase 6 BFS/UCS/A* search demonstrations and write docs/outputs/search_demo.txt",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the Smart Campus AI Desktop Application window",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the Smart Campus AI Application in browser/app mode",
    )
    parser.add_argument(
        "--tk",
        action="store_true",
        help="Launch the classic Tkinter desktop window instead of app-window mode",
    )
    return parser.parse_args(args)


def main() -> int:
    """Execute the main application flow based on command line arguments.

    Args:
        None.

    Returns:
        Exit code (0 for success, non-zero for failure).
    """
    logger = setup_logging()
    args = parse_arguments()
    logger.info("Application started with arguments: %s", args)

    if args.demo:
        from src.ui.cli import run_all_demos

        report, mismatches = run_all_demos()
        print(report)
        return 0 if mismatches == 0 else 1
    elif args.request:
        from src.response.builder import format_final_response
        from src.router.router import RequestRouter

        req_path = Path(args.request)
        router = RequestRouter()
        response = router.process_file(req_path)
        print(format_final_response(response))
        return 0
    elif args.train_ann:
        from src.ann.train_eval import run_training_and_comparison
        report = run_training_and_comparison()
        print(report)
        return 0
    elif args.demo_logic:
        from src.logic.demo import run_logic_demo
        report = run_logic_demo()
        print(report)
        return 0
    elif args.demo_csp:
        from src.csp.demo import run_csp_demo
        report = run_csp_demo()
        print(report)
        return 0
    elif args.demo_search:
        from src.search.demo import run_search_demo
        report = run_search_demo()
        print(report)
        return 0
    elif args.tk:
        _ensure_valid_stdio_streams()
        from src.ui.gui import launch_gui

        return launch_gui()
    elif args.gui or args.web:
        _ensure_valid_stdio_streams()
        from src.ui.web import launch_web_ui

        return launch_web_ui(app_mode=True)
    else:
        from src.ui.cli import run_interactive_cli

        return run_interactive_cli()


def _ensure_valid_stdio_streams() -> None:
    """Redirect None stdio streams to os.devnull when launched under windowless pythonw.exe.

    Args:
        None.

    Returns:
        None.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
