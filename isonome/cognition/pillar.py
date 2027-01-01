"""CognitionPillar — BasePillar wrapper for the Cognition systems.

Integrates the Recursive Reasoning Engine and the Attention Equilibrium
System into the agent lifecycle:
    - initialize: Creates both Reasoning and Attention systems
    - tick: Applies recency decay, runs GC, handles signals, emits feedback
    - signals: Handles 'reason', 'add_context', 'collect_garbage',
               'set_priority', 'import_from_praxis_execution'
    - shutdown: Serializes attention state and exports pruned content to Mneme

Cross-pillar pipelines:
    - νοῦς → πρᾶξις: reason() produces plans that Praxis imports via Signal
    - πρᾶξις → νοῦς: execution results flow back as context/priorities
    - νοῦς → μνήμη: pruned attention chunks can be stored as episodic memories

Design: The pillar is self-contained — it owns both systems and manages
their lifecycle. The agent loop calls process_queued() which drains and
handles incoming signals, then drains feedback for the equilibrium engine.
"""

from __future__ import annotations

import logging
from typing import Any

from isonome.base import BasePillar
from isonome.cognition.attention import AttentionEquilibriumSystem
from isonome.cognition.metacognition import MetacognitiveProbe
from isonome.cognition.reasoning import ConfidenceCalibrator, RecursiveReasoningEngine
from isonome.equilibrium import EquilibriumEngine
from isonome.types import (
    AgentState,
    Feedback,
    Pillar,
    Signal,
    TensionID,
)

logger = logging.getLogger(__name__)


class CognitionPillar(BasePillar):
    """The Cognition pillar — wraps Reasoning + Attention for agent integration.

    On each tick (via process_queued → _on_signal), the pillar:
    1. Updates the tension profile from the agent's equilibrium engine
    2. Applies recency decay to attention chunks
    3. Processes incoming signals (reason, add_context, etc.)
    4. Optionally runs a lightweight GC if budget utilization is high
    5. Emits Feedback to the equilibrium engine about context pressure
       and plan confidence

    This is the direct counterpart to MnemePillar and PraxisPillar,
    completing the three-pillar architecture.

    Usage:
        cognition = CognitionPillar(
            name="thinker",
            engine=agent.engine,  # Shared equilibrium engine
            token_capacity=128_000,
        )
        # Set tension profile each tick:
        cognition.update_tension_profile(agent.get_tension_profile())
        # Reason about a task:
        cognition.reason("analyze database and produce report")
        # Output plan is available via:
        plan = cognition.latest_plan
        # Or sent as a Signal to Praxis automatically
    """

    def __init__(
        self,
        name: str | None = None,
        *,
        engine: EquilibriumEngine | None = None,
        token_capacity: int = 128_000,
        compress_ratio: float = 0.20,
        decomposer_fn: Any = None,
        evidence_fn: Any = None,
        auto_gc: bool = True,
        gc_utilization_threshold: float = 0.80,
        mneme_pillar: Any | None = None,
        momentum_drifting_multiplier: float = 1.5,
        momentum_approaching_multiplier: float = 0.5,
        momentum_stress_modulation_enabled: bool = True,
    ):
        """Initialize the Cognition pillar.

        Args:
            name: Pillar display name.
            engine: Shared EquilibriumEngine for tension-driven modulation.
            token_capacity: Max tokens for the attention budget.
            compress_ratio: Target compression ratio for compressed chunks.
            decomposer_fn: Optional custom hypothesis decomposer.
            evidence_fn: Optional custom evidence gatherer.
            auto_gc: Whether to auto-run GC on high utilization.
            gc_utilization_threshold: Auto-GC trigger threshold [0, 1].
            mneme_pillar: Optional MnemePillar reference for pushing
                calibration state on each tick.
            momentum_drifting_multiplier: Multiplier for stress feedback
                when axis is drifting away (default 1.5, >1.0 = stronger pull).
            momentum_approaching_multiplier: Multiplier for stress feedback
                when axis is approaching default (default 0.5, <1.0 = weaker pull).
            momentum_stress_modulation_enabled: Whether momentum modulation
                of stress feedback is active (default True).
        """
        super().__init__(
            name=name,
            momentum_drifting_multiplier=momentum_drifting_multiplier,
            momentum_approaching_multiplier=momentum_approaching_multiplier,
            momentum_stress_modulation_enabled=momentum_stress_modulation_enabled,
        )
        self._engine = engine
        self._token_capacity = token_capacity
        self._compress_ratio = compress_ratio
        self._decomposer_fn = decomposer_fn
        self._evidence_fn = evidence_fn
        self._auto_gc = auto_gc
        self._gc_util_threshold = gc_utilization_threshold
        self._mneme_pillar = mneme_pillar

        # Systems — created during _on_initialize
        self.attention: AttentionEquilibriumSystem | None = None
        self.reasoning: RecursiveReasoningEngine | None = None

        # Five-dimensional metacognitive probe. Exists from construction so a
        # pillar can be profiled even before it has reasoned about anything
        # (the profile simply reports no measured dimensions).
        self.metacognition = MetacognitiveProbe()

        # State
        self._last_plan: Any = None # ReasoningPlan | None
        self._last_gc_report: Any = None # GarbageCollectionReport | None
        self._context_added: int = 0
        self._tasks_reasoned: int = 0
        self._ticks_without_gc: int = 0
        self._momentum_modulations: int = 0

    # ── Abstract interface ──────────────────────────────────────

    @property
    def pillar(self) -> Pillar:
        return Pillar.COGNITION

    def _on_initialize(self, state: AgentState) -> None:
        """Create the Attention and Reasoning systems."""
        # Use the shared engine if provided, otherwise standalone
        attn_engine = self._engine
        if attn_engine is None:
            # Create a minimal engine for standalone attention
            from isonome.equilibrium import EquilibriumEngine
            attn_engine = EquilibriumEngine()

        self.attention = AttentionEquilibriumSystem(
            engine=attn_engine,
            token_capacity=self._token_capacity,
            compress_ratio=self._compress_ratio,
        )

        self.reasoning = RecursiveReasoningEngine(
            attention_system=self.attention,
            decomposer_fn=self._decomposer_fn,
            evidence_fn=self._evidence_fn,
        )

        # Set initial tension profile from agent state
        if state.tensions is not None:
            profile = {}
            for axis in state.tensions.axes:
                profile[axis.id] = axis.position
            self.reasoning.set_tension_profile(profile)

        logger.info(
            f"{self.name}: CognitionPillar initialized — "
            f"attention capacity={self._token_capacity:,} tokens"
        )

    def _on_signal(self, signal: Signal) -> None:
        """Handle incoming signals from other pillars.

        Supported signal kinds:
            - 'reason': Decompose a task into an action plan.
              payload: {task: str, context?: [str]}
              Automatically fires a 'plan_ready' Signal back to Praxis.
            - 'add_context': Add content to the attention system.
              payload: {content: str, mutual_info?: float, task_relevance?: float,
                        importance_tags?: [str]}
            - 'collect_garbage': Force a GC cycle.
              payload: {} (no extra data needed)
            - 'set_priority': Mark specific chunks as important.
              payload: {chunk_ids?: [str], content_filter?: str}
            - 'evaluate_result': Feed execution result back to adjust reasoning priors.
              payload: {success: bool, description: str, confidence?: float}
        """
        if self.reasoning is None or self.attention is None:
            logger.warning(f"{self.name}: not initialized, ignoring signal")
            return

        kind = signal.kind
        payload = signal.payload

        try:
            if kind == "reason":
                task = payload.get("task", "")
                context = payload.get("context", None)
                if task:
                    plan = self.reasoning.reason(task, initial_context=context)
                    self._last_plan = plan
                    self._tasks_reasoned += 1
                    logger.info(
                        f"{self.name}: reasoned about task — "
                        f"{plan.summary()}"
                    )
                    # Automatically emit plan_ready signal to Praxis
                    self._emit_plan_ready(plan)

            elif kind == "add_context":
                content = payload.get("content", "")
                if content:
                    chunk = self.attention.add_chunk(
                        content,
                        mutual_info=float(payload.get("mutual_info", 0.0)),
                        task_relevance=float(payload.get("task_relevance", 0.5)),
                        importance_tags=tuple(payload.get("importance_tags", ())),
                    )
                    self._context_added += 1
                    logger.debug(
                        f"{self.name}: added context chunk (id={chunk.id}, "
                        f"tokens={chunk.token_count})"
                    )

            elif kind == "collect_garbage":
                self._last_gc_report = self.attention.collect_garbage()
                self._emit_gc_feedback(self._last_gc_report)
                self._ticks_without_gc = 0
                logger.info(f"{self.name}: GC — {self._last_gc_report.summary()}")

            elif kind == "set_priority":
                # Boost specific chunks or content patterns
                # This adjusts importance tags on matching chunks
                chunk_ids = payload.get("chunk_ids", [])
                content_filter = payload.get("content_filter", "")
                boosted = 0
                for chunk in self.attention.equilibrium_chunks:
                    matches = False
                    if chunk_ids and str(chunk.id) in chunk_ids:
                        matches = True
                    elif content_filter and content_filter.lower() in chunk.content.lower():
                        matches = True
                    if matches:
                        # Re-create with boosted importance
                        from isonome.cognition.attention import AttentionChunk
                        boosted_chunk = AttentionChunk(
                            id=chunk.id,
                            content=chunk.content,
                            token_count=chunk.token_count,
                            surprisal=chunk.surprisal,
                            mutual_info=chunk.mutual_info,
                            recency=chunk.recency,
                            task_relevance=chunk.task_relevance,
                            importance_tags=chunk.importance_tags + ("priority",),
                        )
                        self.attention._chunks[chunk.id] = boosted_chunk
                        boosted += 1
                if boosted:
                    logger.info(f"{self.name}: boosted priority of {boosted} chunks")

            elif kind == "evaluate_result":
                success = payload.get("success", False)
                description = payload.get("description", "")
                confidence = float(payload.get("confidence", 0.5))
                # Feed execution outcome back as context
                outcome = (
                    f"Execution result: {'SUCCESS' if success else 'FAILURE'} — "
                    f"{description} (confidence: {confidence:.2f})"
                )
                self.attention.add_chunk(
                    outcome,
                    mutual_info=0.3 if success else 0.7,
                    task_relevance=0.8,
                    importance_tags=("execution_result",),
                )

                # ── METACOGNITIVE CALIBRATION ──
                # Record the predicted confidence vs actual outcome to
                # calibrate the reasoning engine's confidence estimates.
                # This is the learning step — the calibrator adjusts
                # evidence/child weights based on observed accuracy.
                if self.reasoning is not None:
                    try:
                        cal_result = self.reasoning.calibrate(
                            predicted_confidence=confidence,
                            actual_success=success,
                        )
                        logger.debug(
                            f"{self.name}: calibration — ECE={cal_result['ece']:.4f}, "
                            f"w_ev={cal_result['evidence_weight']:.2f}, "
                            f"w_ch={cal_result['child_weight']:.2f}, "
                            f"adjusted={cal_result['adjusted']}"
                        )
                    except Exception:
                        logger.exception(f"{self.name}: calibration error")

                # Mirror the same outcome into the five-dimensional probe so
                # metacognitive vigilance, boundary and range can be reported
                # alongside calibration. Optional payload fields refine it.
                self.metacognition.record_trial(
                    confidence=confidence,
                    correct=bool(success),
                    task_type=payload.get("task_type"),
                    chain_flag=payload.get("chain_flag"),
                )

                # Emit feedback about plan quality
                signal_val = 0.08 if success else -0.12
                # Modulate signal strength by calibration quality
                if self.reasoning is not None and self.reasoning.calibrator.is_overconfident:
                    signal_val *= 1.3  # Stronger push toward explore when overconfident
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="explore_exploit",
                        signal=max(-1.0, min(1.0, signal_val)),
                        confidence=0.65,
                        reason=f"execution outcome: {'success' if success else 'failure'}",
                    )
                )

            else:
                logger.debug(f"{self.name}: unknown signal kind '{kind}'")

        except Exception:
            logger.exception(f"{self.name}: error handling signal {kind}")

    def _on_shutdown(self) -> None:
        """Export pruned chunks to Mneme and serialize state."""
        if self.attention is not None:
            try:
                # Final GC to clean up
                self._last_gc_report = self.attention.collect_garbage()
                stats = self.attention.stats
                logger.info(
                    f"{self.name}: shutting down — "
                    f"{stats['chunks_active']} active chunks, "
                    f"{stats['gc_cycles']} GC cycles, "
                    f"{stats['total_pruned']} pruned over lifetime"
                )
            except Exception:
                logger.exception(f"{self.name}: error during final GC")

        if self.reasoning is not None:
            try:
                rstats = self.reasoning.stats
                logger.info(
                    f"{self.name}: reasoning summary — "
                    f"{rstats['sessions']} sessions, "
                    f"{rstats['total_nodes']} nodes, "
                    f"{rstats['total_actions']} actions produced, "
                    f"avg confidence={rstats['avg_confidence']:.3f}"
                )
            except Exception:
                logger.exception(f"{self.name}: error reading reasoning stats")

    # ── Equilibrium pull integration ──────────────────────────────

    def _on_equilibrium_sync(self, view) -> None:
        """Auto-sync tension state from the equilibrium view.

        When bound to an engine, this is called automatically at the
        start of each process_queued() tick. It replaces the need
        for external update_tension_profile() calls.

        Applies the view's own_axes positions to the reasoning engine
        and pushes calibration state to the attention system — the
        same logic as update_tension_profile() but driven by pull
        instead of push.
        """
        if self.reasoning is not None:
            self.reasoning.set_tension_profile(view.all_positions)

        if self.attention is not None:
            # Push calibration state to attention system
            if self.reasoning is not None:
                cal = self.reasoning.calibrator
                if cal.total_predictions >= 10:
                    self.attention.set_calibration_state(
                        ece=cal.compute_ece(),
                        bias=cal.compute_bias(),
                        is_overconfident=cal.is_overconfident,
                        is_underconfident=cal.is_underconfident,
                        total_predictions=cal.total_predictions,
                    )

            # Calibration-sensitive auto-GC threshold
            effective_gc_threshold = self._gc_util_threshold
            if self.reasoning is not None and self.reasoning.calibrator.total_predictions >= 10:
                ece = self.reasoning.calibrator.compute_ece()
                bias = abs(self.reasoning.calibrator.compute_bias())
                cal_gc_boost = min(0.12, 0.4 * ece * (1.0 + bias))
                effective_gc_threshold = min(0.92, self._gc_util_threshold + cal_gc_boost)

            self.attention.apply_recency_decay(decay_rate=0.03)
            self._ticks_without_gc += 1

            # Push calibration state to Mneme pillar
            if self._mneme_pillar is not None and self.reasoning is not None:
                cal = self.reasoning.calibrator
                if cal.total_predictions >= 10:
                    self._mneme_pillar.update_calibration(
                        ece=cal.compute_ece(),
                        bias=cal.compute_bias(),
                        is_overconfident=cal.is_overconfident,
                        is_underconfident=cal.is_underconfident,
                        total_predictions=cal.total_predictions,
                    )

            # Auto-GC: run if budget utilization exceeds threshold
            if self._auto_gc:
                util = self.attention.budget.utilization
                if util >= effective_gc_threshold:
                    self._last_gc_report = self.attention.collect_garbage()
                    self._emit_gc_feedback(self._last_gc_report)
                    self._ticks_without_gc = 0
                    logger.debug(
                        f"{self.name}: auto-GC triggered — "
                        f"utilization={util:.1%} (threshold={effective_gc_threshold:.2f})"
                    )

        # Cross-pillar modulation: if Praxis is in safe mode,
        # reduce reasoning depth to match
        if view.is_axis_oscillating("explore_exploit"):
            logger.debug(
                f"{self.name}: explore_exploit oscillating — "
                f"exercising caution in plan confidence"
            )

        # ── Momentum-aware behavior modulation (iter-024) ──
        # When velocity tracking is enabled, read momentum data to
        # modulate pillar behavior based on tension direction.
        if view.momentum_scores:
            # Cognition owns explore_exploit, shallow_deep, divergent_convergent

            # When explore_exploit is drifting away from default
            # (momentum < 0), boost reasoning depth to compensate —
            # the agent needs to explore more when its explore/exploit
            # balance is heading in the wrong direction.
            explore_momentum = view.get_momentum_score("explore_exploit")
            if explore_momentum < 0 and self.reasoning is not None:
                # Apply a momentum depth boost: the more negative
                # the momentum, the stronger the depth compensation.
                # This works by temporarily increasing the calibration
                # amplifier via the reasoning engine's profile.
                boost = min(0.4, abs(explore_momentum) * 0.3)
                if self.reasoning._current_profile.get("shallow_deep", 0) < 1.0:
                    self.reasoning._current_profile["shallow_deep"] = min(
                        1.0,
                        self.reasoning._current_profile.get("shallow_deep", 0) + boost,
                    )
                self._momentum_modulations += 1
                logger.debug(
                    f"{self.name}: momentum depth boost +{boost:.3f} "
                    f"on explore_exploit (momentum={explore_momentum:.3f})"
                )

            # When shallow_deep is oscillation-imminent, cap reasoning
            # depth to avoid compounding instability with deep plans.
            if "shallow_deep" in view.oscillation_imminent and self.reasoning is not None:
                # Force shallow mode to prevent runaway depth during instability
                self.reasoning._current_profile["shallow_deep"] = min(
                    -0.5, self.reasoning._current_profile.get("shallow_deep", 0)
                )
                self._momentum_modulations += 1
                logger.debug(
                    f"{self.name}: shallow_deep oscillation-imminent — "
                    f"capping reasoning depth"
                )

    # ── Pillar tick operations ──────────────────────────────────

    def update_tension_profile(self, profile: dict[TensionID, float]) -> None:
        """Update tension profiles on both systems (call each tick).

        This is the key metacognitive integration point: calibration metrics
        from the reasoning engine are pushed to the attention system so that
        poor calibration triggers wider retention, slower decay, and higher
        GC thresholds — closing the attention/calibration feedback loop.
        """
        if self.reasoning is not None:
            self.reasoning.set_tension_profile(profile)

        if self.attention is not None:
            # ── Push calibration state to attention system ──
            # When the reasoning engine is poorly calibrated, the attention
            # system should retain MORE context (wider window, slower decay).
            if self.reasoning is not None:
                cal = self.reasoning.calibrator
                if cal.total_predictions >= 10:
                    self.attention.set_calibration_state(
                        ece=cal.compute_ece(),
                        bias=cal.compute_bias(),
                        is_overconfident=cal.is_overconfident,
                        is_underconfident=cal.is_underconfident,
                        total_predictions=cal.total_predictions,
                    )

            # ── Calibration-sensitive auto-GC threshold ──
            # When poorly calibrated, raise the GC trigger threshold so we
            # don't garbage collect until the budget is genuinely bursting.
            # Nominal: 0.80, miscalibrated: up to 0.92
            effective_gc_threshold = self._gc_util_threshold
            if self.reasoning is not None and self.reasoning.calibrator.total_predictions >= 10:
                ece = self.reasoning.calibrator.compute_ece()
                bias = abs(self.reasoning.calibrator.compute_bias())
                cal_gc_boost = min(0.12, 0.4 * ece * (1.0 + bias))
                effective_gc_threshold = min(0.92, self._gc_util_threshold + cal_gc_boost)

            self.attention.apply_recency_decay(decay_rate=0.03)
            self._ticks_without_gc += 1

            # ── Push calibration state to Mneme pillar ──
            # When the reasoning engine is poorly calibrated, the memory
            # system should consolidate more cautiously and prune less
            # aggressively — the agent's relevance judgments are suspect.
            if self._mneme_pillar is not None and self.reasoning is not None:
                cal = self.reasoning.calibrator
                if cal.total_predictions >= 10:
                    self._mneme_pillar.update_calibration(
                        ece=cal.compute_ece(),
                        bias=cal.compute_bias(),
                        is_overconfident=cal.is_overconfident,
                        is_underconfident=cal.is_underconfident,
                        total_predictions=cal.total_predictions,
                    )

            # Auto-GC: run if budget utilization exceeds threshold
            if self._auto_gc:
                util = self.attention.budget.utilization
                if util >= effective_gc_threshold:
                    self._last_gc_report = self.attention.collect_garbage()
                    self._emit_gc_feedback(self._last_gc_report)
                    self._ticks_without_gc = 0
                    logger.debug(
                        f"{self.name}: auto-GC triggered — "
                        f"utilization={util:.1%} (threshold={effective_gc_threshold:.2f})"
                    )

    # ── Convenience methods ────────────────────────────────────────

    def reason(self, task: str, *, context: list[str] | None = None) -> Any:
        """Reason about a task and return a ReasoningPlan.

        This is the primary public method — it produces action plans
        that can be forwarded to Praxis for execution.
        """
        if self.reasoning is None:
            return None
        plan = self.reasoning.reason(task, initial_context=context)
        self._last_plan = plan
        self._tasks_reasoned += 1
        # Emit plan_ready signal
        self._emit_plan_ready(plan)
        return plan

    def add_context(
        self,
        content: str,
        *,
        mutual_info: float = 0.0,
        task_relevance: float = 0.5,
        importance_tags: tuple[str, ...] = (),
    ) -> Any:
        """Add content to the attention system."""
        if self.attention is None:
            return None
        chunk = self.attention.add_chunk(
            content,
            mutual_info=mutual_info,
            task_relevance=task_relevance,
            importance_tags=importance_tags,
        )
        self._context_added += 1
        return chunk

    def collect_garbage(self) -> Any:
        """Force a garbage collection cycle on the attention system."""
        if self.attention is None:
            return None
        report = self.attention.collect_garbage()
        self._last_gc_report = report
        self._emit_gc_feedback(report)
        self._ticks_without_gc = 0
        return report

    def serialize(self) -> dict | None:
        """Get the full serializable cognition state.

        Includes all data needed for a faithful round-trip restore().
        The calibrator is serialized both at top-level (for
        IsonomeAgent.to_dict compatibility) and nested under reasoning.
        Pillar config (name, decomposer/evidence fn presence) is
        included for schema v1+ so restore() can reconstruct faithfully.
        """
        from isonome import SERIALIZATION_SCHEMA_VERSION

        result: dict[str, Any] = {
            "context_added": self._context_added,
            "tasks_reasoned": self._tasks_reasoned,
            # Drives auto-GC scheduling; reported by stats() but was never
            # written, so it reset to 0 on resume.
            "ticks_without_gc": self._ticks_without_gc,
            "token_capacity": self._token_capacity,
            "compress_ratio": self._compress_ratio,
            "auto_gc": self._auto_gc,
            "gc_utilization_threshold": self._gc_util_threshold,
            "momentum_modulations": self._momentum_modulations,
            "_pillar_config": {
                "name": self.name,
                "has_decomposer_fn": self._decomposer_fn is not None,
                "has_evidence_fn": self._evidence_fn is not None,
            },
            "_schema_version": SERIALIZATION_SCHEMA_VERSION,
        }
        if self.attention is not None:
            result["attention"] = {
                "token_capacity": self.attention.budget.token_capacity,
                "compress_ratio": self._compress_ratio,
                "chunks_active": self.attention.chunk_count,
                "gc_cycles": self.attention._gc_cycles,
                "total_pruned": self.attention._total_pruned,
                "total_compressed": self.attention._total_compressed,
                "total_kept": self.attention._total_kept,
                "calibration": {
                    "ece": self.attention._calibration_ece,
                    "bias": self.attention._calibration_bias,
                    "overconfident": self.attention._calibration_overconfident,
                    "underconfident": self.attention._calibration_underconfident,
                    "predictions": self.attention._calibration_predictions,
                    "active": self.attention._calibration_active,
                },
            }
        if self.reasoning is not None:
            result["reasoning"] = {
                "tension_profile": dict(self.reasoning._current_profile),
            }
            # Include calibrator state
            result["calibrator"] = self.reasoning.calibrator.to_dict()
        # Metacognitive probe window (iter-037, DEP-010). The probe's derived
        # profile is meaningless without the trials behind it: a restored
        # pillar with an empty window reports ``None`` for every dimension
        # until MIN_SAMPLES new outcomes arrive, so the delegation gate that
        # consumes it is structurally blind after a restart. The probe's
        # to_dict() carries the trial/boundary windows plus the embedded
        # calibrator; restore() rebuilds the probe from it. Older payloads
        # without this key restore to an empty probe, as before.
        result["metacognition"] = self.metacognition.to_dict()
        return result

    def restore(self, data: dict) -> None:
        """Restore cognition state from serialized data.

        Reconstructs both the Attention and Reasoning subsystems from
        the data produced by serialize(), including calibrator state,
        tension profiles, and attention statistics.

        Schema version validation: if the saved data has a newer
        schema version, a warning is logged. Older schemas are
        accepted silently — missing fields fall back to defaults.

        Args:
            data: A dict produced by serialize().
        """
        from isonome import SERIALIZATION_SCHEMA_VERSION

        # Validate schema version for forward-compat detection
        saved_version = data.get("_schema_version", 0)
        if saved_version > SERIALIZATION_SCHEMA_VERSION:
            logger.warning(
                f"{self.name}: serialized with schema v{saved_version}, "
                f"current is v{SERIALIZATION_SCHEMA_VERSION} — "
                f"some fields may be ignored"
            )

        # Restore pillar config if present (schema v1+)
        config = data.get("_pillar_config", {})
        if config:
            self.name = config.get("name", self.name)

        # Restore scalar state
        self._context_added = int(data.get("context_added", 0))
        self._tasks_reasoned = int(data.get("tasks_reasoned", 0))
        self._ticks_without_gc = int(data.get("ticks_without_gc", 0))
        self._token_capacity = int(data.get("token_capacity", 128_000))
        self._compress_ratio = float(data.get("compress_ratio", 0.20))
        self._auto_gc = bool(data.get("auto_gc", True))
        self._gc_util_threshold = float(data.get("gc_utilization_threshold", 0.80))
        self._momentum_modulations = int(data.get("momentum_modulations", 0))

        # Restore calibrator first — it's needed by both subsystems
        calibrator = None
        cal_data = data.get("calibrator")
        if cal_data is not None:
            calibrator = ConfidenceCalibrator.from_dict(cal_data)

        # Reconstruct attention system
        attn_data = data.get("attention")
        if attn_data is not None:
            engine = self._engine
            if engine is None:
                from isonome.equilibrium import EquilibriumEngine
                engine = EquilibriumEngine()

            self.attention = AttentionEquilibriumSystem(
                engine=engine,
                token_capacity=int(attn_data.get("token_capacity", self._token_capacity)),
                compress_ratio=float(attn_data.get("compress_ratio", self._compress_ratio)),
            )
            # Restore attention counters
            self.attention._gc_cycles = int(attn_data.get("gc_cycles", 0))
            self.attention._total_pruned = int(attn_data.get("total_pruned", 0))
            self.attention._total_compressed = int(attn_data.get("total_compressed", 0))
            self.attention._total_kept = int(attn_data.get("total_kept", 0))

            # Restore calibration state
            cal_state = attn_data.get("calibration")
            if cal_state is not None:
                self.attention._calibration_ece = float(cal_state.get("ece", 0.0))
                self.attention._calibration_bias = float(cal_state.get("bias", 0.0))
                self.attention._calibration_overconfident = bool(cal_state.get("overconfident", False))
                self.attention._calibration_underconfident = bool(cal_state.get("underconfident", False))
                self.attention._calibration_predictions = int(cal_state.get("predictions", 0))
                self.attention._calibration_active = bool(cal_state.get("active", False))

        # Reconstruct reasoning system
        reas_data = data.get("reasoning")
        if reas_data is not None:
            self.reasoning = RecursiveReasoningEngine(
                attention_system=self.attention,
                decomposer_fn=self._decomposer_fn,
                evidence_fn=self._evidence_fn,
                calibrator=calibrator,
            )
            # Restore tension profile
            profile = reas_data.get("tension_profile")
            if profile is not None:
                self.reasoning._current_profile = dict(profile)
        elif calibrator is not None:
            # No reasoning data but have calibrator — rebuild reasoning
            # and attach the restored calibrator
            self.reasoning = RecursiveReasoningEngine(
                attention_system=self.attention,
                decomposer_fn=self._decomposer_fn,
                evidence_fn=self._evidence_fn,
                calibrator=calibrator,
            )

        # Restore metacognitive probe window (iter-037, DEP-010). Only a
        # window-shaped payload is accepted: a bare profile dict (``dimensions``
        # keys, e.g. a summary() written by a caller) would rebuild an empty
        # probe and silently discard live trials, so it is rejected instead.
        meta_data = data.get("metacognition")
        if (
            isinstance(meta_data, dict)
            and meta_data
            and "dimensions" not in meta_data
            and any(k in meta_data for k in ("trials", "boundary", "window_size", "min_samples"))
        ):
            try:
                self.metacognition = MetacognitiveProbe.from_dict(meta_data)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    f"{self.name}: could not restore metacognitive probe ({exc}); "
                    f"keeping an empty probe"
                )

        logger.info(
            f"{self.name}: restored cognition — "
            f"context_added={self._context_added}, "
            f"tasks_reasoned={self._tasks_reasoned}, "
            f"attention={'yes' if self.attention else 'no'}, "
            f"reasoning={'yes' if self.reasoning else 'no'}, "
            f"metacognition_trials={self.metacognition.trials}"
        )
        # DEP-035: the subsystems above were rebuilt from the payload, so a
        # later initialize() must not re-run _on_initialize and discard them.
        self.mark_restored()

    # ── Properties ──────────────────────────────────────────────────

    @property
    def latest_plan(self) -> Any:
        """Most recent reasoning plan, or None."""
        return self._last_plan

    @property
    def latest_gc_report(self) -> Any:
        """Most recent GC report, or None."""
        return self._last_gc_report

    def metacognitive_profile(self) -> dict[str, Any]:
        """Five-dimensional metacognitive profile as a plain dict.

        Advisory: weak dimensions (``below_threshold``) signal that the
        pillar should deliberate further or delegate rather than act on
        its own confidence. Gating stays an explicit caller decision.
        """
        return self.metacognition.summary()

    @property
    def stats(self) -> dict[str, Any]:
        """Aggregate pillar statistics."""
        base = {
            "context_added": self._context_added,
            "tasks_reasoned": self._tasks_reasoned,
            "ticks_without_gc": self._ticks_without_gc,
            "metacognition": self.metacognition.summary(),
        }
        if self.attention is not None:
            base["attention"] = self.attention.stats
        if self.reasoning is not None:
            base["reasoning"] = self.reasoning.stats
        return base

    # ── Internal ────────────────────────────────────────────────────

    def _emit_plan_ready(self, plan: Any) -> None:
        """Emit plan signal to Praxis and feedback about plan quality.

        Two outputs:
        1. Signal to Praxis with the plan's action items (νοῦς → πρᾶξις)
        2. Feedback to equilibrium engine about plan quality

        High-confidence plans → push toward exploit (commit)
        Low-confidence plans → push toward explore (reconsider)
        Deep plans → reinforce deep; shallow plans → reinforce shallow
        """
        if plan is None:
            return

        # ── Signal to Praxis: send plan items for execution ──
        try:
            if plan.plans and plan.plans[0]:
                plan_signal = Signal(
                    source=Pillar.COGNITION,
                    target=Pillar.PRAXIS,
                    kind="import_plan",
                    payload={"tasks": plan.plans[0]},
                )
                self._signal_queue.append(plan_signal)
                logger.info(
                    f"{self.name}: emitted plan_ready signal to Praxis "
                    f"({len(plan.plans[0])} actions)"
                )
        except Exception:
            logger.debug(f"{self.name}: could not emit plan signal to Praxis")

        # ── Feedback to equilibrium: plan quality modulation ──
        try:
            best_conf = plan.best_confidence
            # High confidence: exploit more, converge
            if best_conf > 0.8:
                # Don't push exploit signal here — let Praxis feedback drive it
                pass
            elif best_conf < 0.4:
                # Low confidence: push toward explore (reconsider approach)
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="explore_exploit",
                        signal=-0.15,
                        confidence=min(0.7, 1.0 - best_conf),
                        reason=f"low plan confidence ({best_conf:.2f})",
                    )
                )

            # Depth feedback: deep plans → push toward deep
            if plan.max_depth_reached >= 5:
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="shallow_deep",
                        signal=0.10,
                        confidence=0.5,
                        reason=f"deep reasoning beneficial (depth={plan.max_depth_reached})",
                    )
                )

            # Divergence feedback: many branches → push convergent
            if plan.branches_explored > 5:
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="divergent_convergent",
                        signal=0.08,
                        confidence=0.5,
                        reason=f"many branches explored ({plan.branches_explored})",
                    )
                )
        except Exception:
            pass

    def _emit_gc_feedback(self, report: Any) -> None:
        """Emit feedback about attention system pressure.

        High utilization → push toward shallow (faster processing)
        Many pruned → push toward consolidate (save to Mneme)
        """
        if report is None:
            return

        try:
            # Budget pressure → shallow/deep
            util = report.budget_utilization_after
            if util > 0.85:
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="shallow_deep",
                        signal=-0.12,  # Push toward shallow
                        confidence=0.6,
                        reason=f"high budget utilization ({util:.1%})",
                    )
                )

            # Pruned chunks → consolidate_prune (save to Mneme)
            if report.pruned_count > 0:
                self.emit_feedback(
                    Feedback(
                        source=self.pillar,
                        tension_axis_id="consolidate_prune",
                        signal=-0.08,  # Push toward consolidate
                        confidence=0.5,
                        reason=f"pruned {report.pruned_count} chunks — consider saving to Mneme",
                    )
                )
        except Exception:
            pass
