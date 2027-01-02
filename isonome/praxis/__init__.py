"""πρᾶξις (Praxis) — tool use, execution, and action orchestration.

The Praxis pillar is the execution engine of the isonome framework.
It converts plans from Cognition (νοῦς) into executable action DAGs,
schedules execution modulated by three equilibrium tension axes, and
exports results to Mneme (μνήμη) for learning.

Core system: ActionOrchestrator — DAG-based scheduler with:
 - Risk-gated execution (autonomy_safety tension)
 - Variable parallelism (sequential_parallel tension)
 - Configurable verification depth (verify_execute tension)
 - Exponential backoff retry
 - Serialization for cross-session persistence

Delegation: DelegationGate — calibration-gated delegation controller:
 - When ECE exceeds threshold, high-risk actions are delegated
 - Overconfident: delegate MODERATE+ risk (system over-trusts itself)
 - Underconfident: delegate HIGH+ risk (system undervalues capability)
 - Well-calibrated: gate open, no delegation overhead

Integration: PraxisPillar — BasePillar wrapper for agent lifecycle.
"""

from isonome.praxis.delegation import (
    DelegationDecision,
    DelegationGate,
    DelegationMode,
    DelegationOutcome,
    DelegationRecord,
)
from isonome.praxis.orchestrator import (
    DESTRUCTIVE_RISK_FLOOR,
    READ_ONLY_RISK_CEILING,
    Action,
    ActionOrchestrator,
    ActionRisk,
    ActionState,
    ExecutionReport,
    ExecutionResult,
    RetryPolicy,
    derive_action_risk,
)
from isonome.praxis.dispatch import (
    INVALID_ARGS_CODE,
    TOOL_NOT_FOUND_CODE,
    InvalidToolArgsError,
    ToolDispatcher,
    UnknownToolError,
    validate_tool_args,
)
from isonome.praxis.calibration_cache import (
    CacheEntryAge,
    CacheKey,
    CalibrationCache,
    CertifiedPolicyPackage,
    is_certified_package,
)
from isonome.praxis.pillar import PraxisPillar
from isonome.praxis.tools import (
    DEFAULT_TOOL_NAMES,
    ToolAnnotations,
    ToolArgs,
    ToolCatalog,
    ToolSpec,
    default_tool_catalog,
    default_tool_specs,
    tools_list,
)

__all__ = [
    "Action",
    "ActionOrchestrator",
    "ActionRisk",
    "ActionState",
    "CacheEntryAge",
    "CacheKey",
    "CalibrationCache",
    "CertifiedPolicyPackage",
    "DEFAULT_TOOL_NAMES",
    "DelegationDecision",
    "DelegationOutcome",
    "DelegationGate",
    "DelegationMode",
    "DelegationRecord",
    "ExecutionReport",
    "ExecutionResult",
    "INVALID_ARGS_CODE",
    "InvalidToolArgsError",
    "PraxisPillar",
    "RetryPolicy",
    "TOOL_NOT_FOUND_CODE",
    "ToolAnnotations",
    "ToolArgs",
    "ToolCatalog",
    "ToolDispatcher",
    "ToolSpec",
    "UnknownToolError",
    "VLABase",
    "MockVLABackend",
    "OpenVLA",
    "LLaVARobot",
    "PiZeroFive",
    "default_tool_catalog",
    "default_tool_specs",
    "derive_action_risk",
    "DESTRUCTIVE_RISK_FLOOR",
    "READ_ONLY_RISK_CEILING",
    "is_certified_package",
    "tools_list",
    "validate_tool_args",
]

try:
    from isonome.praxis.vla import (
        VLABase,
        MockVLABackend,
        OpenVLA,
        LLaVARobot,
        PiZeroFive,
    )
except Exception:
    pass
