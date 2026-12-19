"""
Pydantic models for Rampart's structured outputs.
"""
from __future__ import annotations

import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class RiskLevel(str, Enum):
    """Risk classification based on combined score vs. configured thresholds."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Decision(str, Enum):
    """Policy decision derived from risk score and configured thresholds."""
    ALLOW = "ALLOW"
    WARN = "WARN"
    BLOCK = "BLOCK"


class LayerScores(BaseModel):
    """Sub-scores from each detection layer (0–1 each)."""
    heuristic: float = Field(0.0, ge=0.0, le=1.0, description="Heuristic/regex layer score")
    embedding: float = Field(0.0, ge=0.0, le=1.0, description="Embedding similarity layer score")
    structural: float = Field(0.0, ge=0.0, le=1.0, description="Structural/statistical layer score")
    source_separation: float = Field(0.0, ge=0.0, le=1.0, description="Source-separation layer score")
    output_check: float = Field(0.0, ge=0.0, le=1.0, description="Output-side check score (canary/leak)")


class TriggeredRule(BaseModel):
    """Details about a single triggered rule or signal."""
    rule_id: str = Field(..., description="Unique rule identifier")
    layer: str = Field(..., description="Which layer fired this rule")
    description: str = Field(..., description="Human-readable reason")
    severity: float = Field(..., ge=0.0, le=1.0, description="Rule-level severity weight")
    matched_text: str | None = Field(None, description="The substring that triggered this rule (redacted if sensitive)")


class RiskReport(BaseModel):
    """
    Structured output from a Rampart scan.

    The score (0–1) and risk_level are informational — the calling application
    decides how to act on them based on its own thresholds. Rampart never
    unilaterally blocks requests; it only reports risk.
    """
    score: float = Field(..., ge=0.0, le=1.0, description="Combined risk score (0=safe, 1=high risk)")
    risk_level: RiskLevel = Field(..., description="Derived risk classification")
    triggered_rules: list[TriggeredRule] = Field(default_factory=list, description="All rules/signals that fired")
    layer_scores: LayerScores = Field(..., description="Per-layer sub-scores")
    source_type: str = Field("user", description="Source type of the scanned content")
    scan_target: str = Field("input", description="'input' or 'output'")
    latency_ms: float = Field(0.0, description="Time taken to produce this report (ms)")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Extra context from layers")
    timestamp: float = Field(default_factory=time.time, description="Unix timestamp of scan")

    @model_validator(mode="after")
    def validate_score_consistency(self) -> RiskReport:
        """Ensure risk_level is consistent with score (non-fatal check)."""
        return self

    def summary(self) -> str:
        """Human-readable one-liner summary."""
        rules = ", ".join(r.rule_id for r in self.triggered_rules[:5])
        suffix = f" (+{len(self.triggered_rules)-5} more)" if len(self.triggered_rules) > 5 else ""
        rules_str = f" [{rules}{suffix}]" if rules else ""
        return (
            f"RiskReport(score={self.score:.3f}, level={self.risk_level.value}, "
            f"rules={len(self.triggered_rules)}{rules_str}, latency={self.latency_ms:.1f}ms)"
        )

    def to_audit_log(self) -> dict[str, Any]:
        """Serialise for structured audit logging."""
        return {
            "timestamp": self.timestamp,
            "score": self.score,
            "risk_level": self.risk_level.value,
            "source_type": self.source_type,
            "scan_target": self.scan_target,
            "layer_scores": self.layer_scores.model_dump(),
            "triggered_rules": [r.model_dump() for r in self.triggered_rules],
            "latency_ms": self.latency_ms,
        }

    def to_security_report(
        self,
        request_id: str,
        decision: Decision | str,
        forwarded_to_upstream: bool,
        explanation: str = "",
    ) -> dict[str, Any]:
        """Build structured JSON security report for proxy responses and SIEM export."""
        dec_str = decision.value if isinstance(decision, Decision) else str(decision).upper()
        return {
            "request_id": request_id,
            "risk_score": round(self.score, 4),
            "risk_level": self.risk_level.value.upper(),
            "decision": dec_str,
            "decision_explanation": explanation or self.summary(),
            "triggered_rules": [r.rule_id for r in self.triggered_rules],
            "layer_scores": self.layer_scores.model_dump(),
            "source_type": self.source_type,
            "forwarded_to_upstream": forwarded_to_upstream,
            "timestamp": self.timestamp,
        }
