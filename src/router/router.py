"""Request Router and unified pipeline orchestrator.

Routes validated requests strictly according to pipelines.py, enforces Logic as
the sole authorization gatekeeper, guards CSP execution, routes Search to the
allocated room's location, and catches all domain exceptions cleanly.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.ann.predictor import PriorityPredictor
from src.common.enums import ModuleName, PipelineStatus, RequestType
from src.common.exceptions import (
    NoRouteError,
    NoSolutionError,
    SmartCampusError,
    UnknownLocationError,
    ValidationError,
)
from src.common.logging_setup import setup_logging
from src.common.models import (
    AllocationResult,
    ApprovalResult,
    FinalResponse,
    PriorityResult,
    RouteResult,
    UserRequest,
)
from src.csp.problem import CSPProblem
from src.csp.solver import solve as default_csp_solve
from src.logic.knowledge_base import KnowledgeBase
from src.preprocessing.feature_builder import build_feature_vector
from src.preprocessing.validator import (
    load_valid_resources,
    validate_request,
)
from src.response.builder import build_final_response
from src.router.pipelines import ALL_PIPELINE_MODULES, get_planned_pipeline
from src.search.graph import CampusGraph
from src.search.policy import find_route


class RequestRouter:
    """Orchestrates end-to-end execution across Preprocessing, ANN, Logic, CSP, Search, and Response."""

    def __init__(
        self,
        kb: Optional[KnowledgeBase] = None,
        predictor: Optional[PriorityPredictor] = None,
        graph: Optional[CampusGraph] = None,
        resources_catalog: Optional[Dict[str, Any]] = None,
        csp_solver_fn: Optional[Callable[..., AllocationResult]] = None,
        csp_problem_factory: Optional[Callable[[UserRequest], CSPProblem]] = None,
    ) -> None:
        """Initialize the router with optional dependency overrides for testing.

        Args:
            kb: KnowledgeBase instance (defaults to standard campus KB).
            predictor: PriorityPredictor instance (defaults to trained Perceptron/MLP).
            graph: CampusGraph instance (defaults to data/campus_graph.json).
            resources_catalog: Optional override dictionary of campus resources.
            csp_solver_fn: Optional callable matching csp.solver.solve signature.
            csp_problem_factory: Optional factory building CSPProblem from UserRequest.

        Returns:
            None.
        """
        self.logger = setup_logging()
        self.kb = kb or KnowledgeBase()
        self.predictor = predictor or PriorityPredictor()
        self.graph = graph or CampusGraph()
        self.resources_catalog = (
            resources_catalog if resources_catalog is not None else load_valid_resources()
        )
        self.csp_solver_fn = csp_solver_fn or default_csp_solve
        self.csp_problem_factory = csp_problem_factory
        self.last_feature_vector: Optional[List[float]] = None

    def _compute_skipped(self, executed: List[str]) -> List[str]:
        """Return ordered list of pipeline modules that were not executed.

        Args:
            executed: List of module names that ran.

        Returns:
            List of skipped module names preserving canonical order.
        """
        return [m for m in ALL_PIPELINE_MODULES if m not in executed]

    def process_request(self, raw_payload: Any) -> FinalResponse:
        """Validate, route, and execute a raw structured request dictionary end-to-end.

        Args:
            raw_payload: Raw JSON-decoded request dictionary.

        Returns:
            FinalResponse dataclass containing only sections from executed modules.
        """
        raw_meta = raw_payload if isinstance(raw_payload, dict) else {}
        executed: List[str] = []
        self.last_feature_vector = None

        # --- 1. Preprocessing (Always First) ---
        try:
            request = validate_request(
                raw_payload,
                graph_nodes=self.graph.nodes,
                resources_catalog=self.resources_catalog,
            )
            executed.append(ModuleName.PREPROCESSING.value)
        except (ValidationError, UnknownLocationError) as exc:
            self.logger.warning("Preprocessing rejected request: %s", exc)
            executed.append(ModuleName.PREPROCESSING.value)
            executed.append(ModuleName.RESPONSE.value)
            return build_final_response(
                request=None,
                raw_metadata=raw_meta,
                status=PipelineStatus.INVALID,
                modules_executed=executed,
                modules_skipped=self._compute_skipped(executed),
                failed_at=ModuleName.PREPROCESSING.value,
                failure_reason=str(exc),
            )

        planned = get_planned_pipeline(request)
        priority_result: Optional[PriorityResult] = None
        approval: Optional[ApprovalResult] = None
        allocation: Optional[AllocationResult] = None
        route_result: Optional[RouteResult] = None

        # --- 2. ANN Priority Prediction (Optional per pipeline) ---
        if ModuleName.ANN.value in planned:
            fv = build_feature_vector(
                request,
                graph_nodes=self.graph.nodes,
                resources_catalog=self.resources_catalog,
                eligibility_hint_fn=self.kb.eligibility_hint,
            )
            self.last_feature_vector = fv.to_list() if fv is not None else None
            priority_result = self.predictor.predict_priority(
                request, feature_vector=fv, is_informational=False
            )
            executed.append(ModuleName.ANN.value)

        # --- 3. Logic / KB Authorization Gatekeeper (Optional per pipeline) ---
        if ModuleName.LOGIC.value in planned:
            approval = self.kb.authorize(request)
            executed.append(ModuleName.LOGIC.value)

            if not approval.approved:
                # Special rule: An 'ineligible' Eligibility_Check for a known student completes cleanly
                is_identity_error = (
                    "Unknown user" in approval.explanation
                    or "Role mismatch" in approval.explanation
                )
                if (
                    request.request_type == RequestType.ELIGIBILITY_CHECK
                    and not is_identity_error
                ):
                    executed.append(ModuleName.RESPONSE.value)
                    return build_final_response(
                        request=request,
                        raw_metadata=raw_meta,
                        status=PipelineStatus.COMPLETED,
                        modules_executed=executed,
                        modules_skipped=self._compute_skipped(executed),
                        authorization=approval,
                    )

                # Denied by Logic/KB: Halt before CSP and Search
                if priority_result is not None:
                    priority_result.is_informational = True
                    priority_result.explanation += (
                        " [Informational only - request denied by Logic/KB]"
                    )

                executed.append(ModuleName.RESPONSE.value)
                return build_final_response(
                    request=request,
                    raw_metadata=raw_meta,
                    status=PipelineStatus.DENIED,
                    modules_executed=executed,
                    modules_skipped=self._compute_skipped(executed),
                    priority=priority_result,
                    authorization=approval,
                    failed_at=ModuleName.LOGIC.value,
                    failure_reason=approval.explanation,
                )

        # --- 4. CSP Scheduler (Guarded: Runs ONLY if Logic approved) ---
        if ModuleName.CSP.value in planned:
            try:
                csp_prob = (
                    self.csp_problem_factory(request)
                    if self.csp_problem_factory is not None
                    else None
                )
                allocation = self.csp_solver_fn(request, approval, problem=csp_prob)
                executed.append(ModuleName.CSP.value)
            except (NoSolutionError, PermissionError, SmartCampusError) as exc:
                self.logger.warning("CSP scheduling failed: %s", exc)
                executed.append(ModuleName.CSP.value)
                if priority_result is not None:
                    priority_result.is_informational = True
                executed.append(ModuleName.RESPONSE.value)
                return build_final_response(
                    request=request,
                    raw_metadata=raw_meta,
                    status=PipelineStatus.FAILED,
                    modules_executed=executed,
                    modules_skipped=self._compute_skipped(executed),
                    priority=priority_result,
                    authorization=approval,
                    failed_at=ModuleName.CSP.value,
                    failure_reason=str(exc),
                )

        # --- 5. Search & Navigation (Runs if needed and upstream succeeded) ---
        if ModuleName.SEARCH.value in planned:
            if request.request_type == RequestType.NAVIGATION_ONLY:
                origin = request.origin
                destination = request.destination
            else:
                # Target is ALWAYS the allocated physical room's location, NOT home_location
                origin = request.origin
                destination = allocation.room_location if allocation else None

            try:
                route_result = find_route(
                    origin=str(origin),
                    destination=str(destination),
                    route_mode=request.route_mode,
                    graph=self.graph,
                )
                executed.append(ModuleName.SEARCH.value)
            except (UnknownLocationError, NoRouteError, SmartCampusError) as exc:
                self.logger.warning("Search failed: %s", exc)
                executed.append(ModuleName.SEARCH.value)
                executed.append(ModuleName.RESPONSE.value)
                return build_final_response(
                    request=request,
                    raw_metadata=raw_meta,
                    status=PipelineStatus.FAILED,
                    modules_executed=executed,
                    modules_skipped=self._compute_skipped(executed),
                    priority=priority_result,
                    authorization=approval,
                    allocation=allocation,
                    failed_at=ModuleName.SEARCH.value,
                    failure_reason=str(exc),
                )

        # --- 6. Final Response Layer (Always Last) ---
        executed.append(ModuleName.RESPONSE.value)
        return build_final_response(
            request=request,
            raw_metadata=raw_meta,
            status=PipelineStatus.COMPLETED,
            modules_executed=executed,
            modules_skipped=self._compute_skipped(executed),
            priority=priority_result,
            authorization=approval,
            allocation=allocation,
            route=route_result,
        )

    def _build_file_error_response(
        self, request_id: str, reason: str
    ) -> FinalResponse:
        """Construct a standardized INVALID FinalResponse for file-loading failures.

        Args:
            request_id: Diagnostic request identifier tag.
            reason: Human-readable explanation of the file or JSON error.

        Returns:
            FinalResponse with status INVALID halted at Preprocessing.
        """
        return build_final_response(
            request=None,
            raw_metadata={"request_id": request_id},
            status=PipelineStatus.INVALID,
            modules_executed=[ModuleName.PREPROCESSING.value, ModuleName.RESPONSE.value],
            modules_skipped=[
                ModuleName.ANN.value,
                ModuleName.LOGIC.value,
                ModuleName.CSP.value,
                ModuleName.SEARCH.value,
            ],
            failed_at=ModuleName.PREPROCESSING.value,
            failure_reason=reason,
        )

    def process_file(self, json_path: Path) -> FinalResponse:
        """Load a JSON request file from disk and execute it through the pipeline.

        Args:
            json_path: Path to the JSON file containing a structured user request.

        Returns:
            FinalResponse object summarizing the execution result.
        """
        if not json_path.exists():
            return self._build_file_error_response(
                "REQ-FILE-ERR", f"Request file not found: '{json_path}'"
            )
        if json_path.is_dir():
            return self._build_file_error_response(
                "REQ-FILE-ERR",
                f"Request path is a directory, expected a JSON file: '{json_path}'",
            )

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                raw_payload = json.load(f)
        except json.JSONDecodeError as exc:
            return self._build_file_error_response(
                "REQ-JSON-ERR", f"Malformed JSON in '{json_path}': {exc}"
            )
        except (UnicodeDecodeError, OSError) as exc:
            return self._build_file_error_response(
                "REQ-FILE-ERR", f"Unable to read request file '{json_path}': {exc}"
            )

        return self.process_request(raw_payload)
