"""Isonome v0.2 state models — Frozen Brain + Learned Nervous System.

All tensor-bearing models use custom validators for torch.Tensor and override
model_dump() to serialize tensors as nested lists.
"""
from __future__ import annotations

import time
import warnings
from enum import Enum
from typing import TYPE_CHECKING, Any, List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from isonome.utils.optional_deps import torch as _torch

if TYPE_CHECKING:  # annotation-only; torch is an optional (vla) dependency
    import torch

    TensorLike = torch.Tensor
else:
    # pydantic resolves field annotations at class creation, so the name must
    # exist at runtime without importing torch (DEP-044).  The `mode="before"`
    # validators below coerce to a real tensor when one is needed.
    TensorLike = Any


# ---------------------------------------------------------------------------
# v0.2 State Models
# ---------------------------------------------------------------------------

class RawSensorState(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Uncorrected proprioception and camera frames. Never post-processed.
    
    This is RAW sensor data. The brain (VLA policy) receives RAW state only.
    Never feed post-kernel corrected states into the perception pipeline.
    """
    
    proprioception: TensorLike
    camera_frames: List[TensorLike] = Field(default_factory=list)
    timestamp: float = Field(default_factory=time.time)
    
    @field_validator("proprioception", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    @field_validator("camera_frames", mode="before")
    @classmethod
    def _validate_tensor_list(cls, v: Any) -> List[TensorLike]:
        if v is None:
            return []
        return [_torch().as_tensor(item) for item in v]
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["proprioception"] = self.proprioception.tolist()
        d["camera_frames"] = [f.tolist() for f in self.camera_frames]
        return d
        
        
class CanonicalActionChunk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """VLA-native action space. Body-agnostic.
    
    Output of the frozen VLA policy (e.g., π0.7). This is NOT motor commands
    for the specific robot — it lives in a canonical action space (typically
    14-DOF end-effector intent).
    """
    
    actions: TensorLike  # shape: [chunk_size, canonical_dim]
    is_frozen_policy_output: Literal[True] = True
    
    @field_validator("actions", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["actions"] = self.actions.tolist()
        return d
        
        
class CorrectedMotorCommand(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Robot-specific motor commands after kernel correction."""
    
    commands: TensorLike
    robot_hash: str = ""
    
    @field_validator("commands", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["commands"] = self.commands.tolist()
        return d
        
        
class CortexAdvice(BaseModel):
    """Natural language advice from Cortex to JEPA.
    
    Priority levels (ascending urgency):
    - low: informational, no action needed
    - medium: standard advisory (default)
    - high: significant issue requiring attention
    - critical: urgent safety or execution concern
    """
    
    text: str
    summary: str = ""  # Short summary for quick scanning
    priority: Literal["low", "medium", "high", "critical"] = "medium"
    target_layer: str = "jepa"  # Safety: only 'jepa' is valid from cortex
    
    
class ExecutionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """What actually happened after motor execution."""
    
    final_proprioception: TensorLike
    success: bool = True
    error_metric: float = 0.0
    
    @field_validator("final_proprioception", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["final_proprioception"] = self.final_proprioception.tolist()
        return d
        
        
class Discrepancy(BaseModel):
    """A single observed difference between intent and outcome."""
    
    intended: CanonicalActionChunk
    actual: ExecutionResult
    raw_state: RawSensorState
    timestamp: float = Field(default_factory=time.time)
    
    
class JointLimits(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Per-joint safety limits.

    ``max_velocity`` is a per-joint *rate* bound in command units per second
    (DEP-074).  ``None`` (the default) means "no rate bound": only the
    stateless position box is enforced, byte-identical to the pre-074 enforcer.
    """
    
    lower: TensorLike
    upper: TensorLike
    max_velocity: TensorLike | None = None
    
    @field_validator("lower", "upper", "max_velocity", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor | None:
        if v is None:
            return None
        return _torch().as_tensor(v)

    @model_validator(mode="after")
    def _validate_rate_bound(self) -> "JointLimits":
        """A declared rate bound must be usable: right dof, non-negative."""
        if self.max_velocity is not None:
            if self.max_velocity.shape != self.lower.shape:
                raise ValueError(
                    f"max_velocity shape {tuple(self.max_velocity.shape)} must "
                    f"match the limits' dof {tuple(self.lower.shape)}"
                )
            if bool((self.max_velocity < 0).any()):
                raise ValueError("max_velocity must be non-negative")
        return self
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["lower"] = self.lower.tolist()
        d["upper"] = self.upper.tolist()
        if self.max_velocity is None:
            # keep the pre-074 payload shape when no rate bound is declared
            d.pop("max_velocity", None)
        else:
            d["max_velocity"] = self.max_velocity.tolist()
        return d
        
        
class MotorCommandChunk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """A chunk of motor commands at policy frequency."""
    
    commands: TensorLike  # shape: [chunk_size, robot_dof]
    
    @field_validator("commands", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["commands"] = self.commands.tolist()
        return d
        
        
class MotorCommand(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Single-step motor command at control frequency."""
    
    command: TensorLike
    
    @field_validator("command", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["command"] = self.command.tolist()
        return d
        
        
class LegacyMotorCommand(BaseModel):
    """Deprecated v0.1 motor command — dict of joint positions.
    
    Kept for backward compatibility with ``isonome.bridge.sim.SimBridge``
    and ``isonome.bridge.hardware.HardwareBridge``.
    """
    
    joint_positions: dict[str, float] = Field(default_factory=dict)
    joint_velocities: dict[str, float] = Field(default_factory=dict)
    joint_efforts: dict[str, float] = Field(default_factory=dict)
    emergency_stop: bool = False
    
    
class SafeMotorCommand(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    """Motor command after safety enforcement.

    ``clamp_reason`` names *which* bound changed the command, so a failed check
    is visible rather than reported as a bare flag (DEP-074): ``"position"``,
    ``"rate"`` or ``"rate+position"``; ``None`` when nothing was clamped.
    """
    
    command: TensorLike
    was_clamped: bool = False
    emergency_stop: bool = False
    clamp_reason: str | None = None
    
    @field_validator("command", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)
        
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["command"] = self.command.tolist()
        return d
        
        
# ---------------------------------------------------------------------------
# Coordination Models — Chamber 3: FSM + Action Merger
# ---------------------------------------------------------------------------

class MergeStrategy(str, Enum):
    """Strategy used by ActionMerger to combine partial actions."""

    PRIORITY = "priority"
    WEIGHTED_AVERAGE = "weighted_average"
    NULLSPACE = "nullspace"


class PartialAction(BaseModel):
    """Action contribution from a single agent / subsystem.

    ``dof_slice`` maps this agent's command tensor into the full robot's
    joint vector.  For example, ``slice(0, 3)`` means this agent controls
    the first three DOFs.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent_id: str
    commands: TensorLike  # shape: [..., agent_dof]
    dof_slice: slice = slice(0, 0)  # maps into full robot command vector
    priority: int = 0  # higher = more important (for PRIORITY strategy)
    weight: float = 1.0  # blend weight (for WEIGHTED_AVERAGE strategy)
    active: bool = True

    @field_validator("commands", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["commands"] = self.commands.tolist()
        # slice is not JSON-serializable by default
        d["dof_slice"] = [self.dof_slice.start, self.dof_slice.stop, self.dof_slice.step]
        return d


class FullAction(BaseModel):
    """Merged motor command produced by the ActionMerger."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    commands: TensorLike  # shape: [..., total_dof]
    source_map: dict[str, slice] = Field(default_factory=dict)
    merged_from: list[str] = Field(default_factory=list)
    strategy: MergeStrategy = MergeStrategy.PRIORITY

    @field_validator("commands", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        return _torch().as_tensor(v)

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["commands"] = self.commands.tolist()
        d["source_map"] = {
            k: [v.start, v.stop, v.step] for k, v in self.source_map.items()
        }
        return d


class FSMStateSnapshot(BaseModel):
    """Serializable snapshot of the FSM executor at a point in time."""

    current_state: str
    previous_state: str | None = None
    tick_count: int = 0
    event: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# v0.1 Legacy Models (deprecated, kept for backward compatibility)
# ---------------------------------------------------------------------------
        
class JointReading(BaseModel):
    name: str
    position: float = 0.0
    velocity: float = 0.0
    effort: float = 0.0
    
    
class ContactReading(BaseModel):
    link_name: str
    force: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    
    
class IMUReading(BaseModel):
    linear_acceleration: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    
    
class SensorState(BaseModel):
    """Deprecated v0.1 sensor state. Use RawSensorState."""
    
    timestamp: float = Field(default_factory=time.time)
    joints: list[JointReading] = Field(default_factory=list)
    contacts: list[ContactReading] = Field(default_factory=list)
    imu: IMUReading = Field(default_factory=IMUReading)
    camera: dict[str, Any] = Field(default_factory=dict)
    extras: dict[str, Any] = Field(default_factory=dict)
    
    def __init__(self, **data: Any):
        warnings.warn(
            "SensorState is deprecated in v0.2. Use RawSensorState.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(**data)
        
        
class Adjustment(BaseModel):
    """Deprecated v0.1 JEPA modulation."""
    
    position_deltas: dict[str, float] = Field(default_factory=dict)
    velocity_deltas: dict[str, float] = Field(default_factory=dict)
    effort_deltas: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    
class PredictedState(BaseModel):
    timestamp: float = 0.0
    joint_positions: dict[str, float] = Field(default_factory=dict)
    joint_velocities: dict[str, float] = Field(default_factory=dict)
    contacts: list[ContactReading] = Field(default_factory=list)
    
    
class WorldModel(BaseModel):
    """Deprecated v0.1 JEPA world model."""
    
    current_state: PredictedState = Field(default_factory=PredictedState)
    predicted_states: list[PredictedState] = Field(default_factory=list)
    confidence: float = 1.0
    anomaly_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    
class PatchType(str, Enum):
    HYPERPARAMETER = "hyperparameter"
    CODE = "code"
    BEHAVIOR_TREE = "behavior_tree"
    CONFIG = "config"
    
    
class Patch(BaseModel):
    """Deprecated v0.1 patch."""
    
    patch_id: str = ""
    patch_type: PatchType = PatchType.HYPERPARAMETER
    target_layer: str = ""
    description: str = ""
    changes: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    proposer: str = ""
    
    
class ErrorEvent(BaseModel):
    timestamp: float = Field(default_factory=time.time)
    error_class: str = ""
    message: str = ""
    layer: str = ""
    severity: str = "warning"
    context: dict[str, Any] = Field(default_factory=dict)


class TopologyVectorState(BaseModel):
    """Serializable topology vector state for inter-layer communication.

    Wraps the 32-D topology features and SHA-256 topology hash produced by
    ``MorphologyAnalyzer`` so they can flow through the agent's state
    pipeline and be persisted/serialized via Pydantic.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    features: TensorLike  # shape: [32]
    topology_hash: str = ""

    @field_validator("features", mode="before")
    @classmethod
    def _validate_tensor(cls, v: Any) -> torch.Tensor:
        t = _torch().as_tensor(v)
        if t.shape != (32,):
            raise ValueError(f"TopologyVectorState.features must have shape (32,), got {t.shape}")
        return t

    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        d["features"] = self.features.tolist()
        return d

    @classmethod
    def from_topology_vector(cls, tv: "TopologyVector") -> "TopologyVectorState":
        """Create from a ``isonome.utils.morphology.TopologyVector``."""
        # Late import to avoid circular dependency
        return cls(features=tv.features.clone(), topology_hash=tv.topology_hash)
    