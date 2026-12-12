"""Logging configuration for the Smart Campus AI System.

Ensures all system activities and execution traces are recorded to a project-local
log file using relative paths discovered via pathlib.
"""

import logging
from pathlib import Path


def get_project_root() -> Path:
    """Find the root directory of the project relative to this file.

    Args:
        None.

    Returns:
        Path object pointing to the project root directory.
    """
    return Path(__file__).resolve().parent.parent.parent


def setup_logging(
    log_file_name: str = "campus_system.log",
    level: int = logging.INFO,
    console_output: bool = False,
) -> logging.Logger:
    """Configure system logger with file and optional console handlers.

    Args:
        log_file_name: Name of the log file stored in the project logs/ folder.
        level: Logging verbosity level (default INFO).
        console_output: Whether to also attach a console stream handler.

    Returns:
        Configured Logger instance for the smart campus application.
    """
    project_root = get_project_root()
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / log_file_name

    logger = logging.getLogger("smart_campus")
    logger.setLevel(level)

    # Avoid duplicate handlers for the same file if setup_logging is called multiple times
    existing_files = {
        Path(getattr(h, "baseFilename", "")).resolve()
        for h in logger.handlers
        if isinstance(h, logging.FileHandler)
    }
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if log_path.resolve() not in existing_files:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if console_output and not any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    ):
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
