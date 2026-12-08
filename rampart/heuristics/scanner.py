"""
HeuristicScanner — pattern-matching detection layer.

Scans text against all configured regex/keyword rules and returns a
normalized sub-score plus the list of triggered rules.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from rampart.heuristics.rules import ALL_RULES, HeuristicRule
from rampart.models import TriggeredRule

logger = logging.getLogger("rampart.heuristics")


@dataclass
class HeuristicResult:
    """Raw output from the heuristic layer."""
    score: float                          # Normalized 0–1
    triggered: list[TriggeredRule] = field(default_factory=list)
    raw_weight_sum: float = 0.0           # Sum of weights before normalization


class HeuristicScanner:
    """
    Fast, stateless regex scanner.

    The score is calculated as:
        raw = sum of weights of all triggered rules (capped at 1.0)
        score = tanh(raw * scaling_factor)   — smooth sigmoid-like curve

    This ensures:
    - A single low-weight rule gives a small score (not a false alarm)
    - Multiple co-firing rules compound correctly
    - Score never exceeds 1.0
    """

    # Scale factor for tanh normalization. Tune to adjust sensitivity.
    # At scale=1.5: a single rule with weight=0.8 gives score≈0.74
    #               two rules with weight=0.5 each gives score≈0.76
    SCALE_FACTOR = 1.5

    def __init__(
        self,
        extra_rules: list[dict] | None = None,
        log_matched_text: bool = True,
    ) -> None:
        """
        Args:
            extra_rules: Additional rules from config (list of dicts with keys:
                         id, pattern, weight, description, category).
            log_matched_text: If False, matched snippets are redacted from output.
        """
        self.rules: list[HeuristicRule] = list(ALL_RULES)
        self.log_matched_text = log_matched_text

        if extra_rules:
            for rule_dict in extra_rules:
                try:
                    rule = HeuristicRule(
                        id=rule_dict["id"],
                        pattern=rule_dict["pattern"],
                        weight=float(rule_dict.get("weight", 0.5)),
                        description=rule_dict.get("description", "Custom rule"),
                        category=rule_dict.get("category", "custom"),
                    )
                    self.rules.append(rule)
                    logger.debug("Loaded custom rule %s", rule.id)
                except (KeyError, TypeError) as exc:
                    logger.warning("Skipping malformed extra rule: %s — %s", rule_dict, exc)

    def scan(self, text: str) -> HeuristicResult:
        """
        Scan text against all rules.

        Args:
            text: The text to scan. Should be the raw user/tool content.

        Returns:
            HeuristicResult with score (0–1) and list of TriggeredRule objects.
        """
        if not text or not text.strip():
            return HeuristicResult(score=0.0)

        triggered: list[TriggeredRule] = []
        raw_weight_sum = 0.0
        fired_ids: set[str] = set()  # Deduplicate — same rule can't fire twice

        for rule in self.rules:
            matches = rule.matches(text)
            if not matches:
                continue
            if rule.id in fired_ids:
                continue
            fired_ids.add(rule.id)

            raw_weight_sum += rule.weight

            # Truncate match for audit log (avoid storing huge payloads)
            sample = matches[0][:120] if matches else None
            if not self.log_matched_text:
                sample = "[redacted]"

            triggered.append(
                TriggeredRule(
                    rule_id=rule.id,
                    layer="heuristic",
                    description=f"[{rule.category}] {rule.description}",
                    severity=rule.weight,
                    matched_text=sample,
                )
            )
            logger.debug("Rule %s fired (weight=%.2f): %s", rule.id, rule.weight, sample)

        # Smooth normalization via tanh — compresses to (0, 1) range
        import math
        score = math.tanh(raw_weight_sum * self.SCALE_FACTOR) if raw_weight_sum > 0 else 0.0
        score = round(min(max(score, 0.0), 1.0), 6)

        return HeuristicResult(
            score=score,
            triggered=triggered,
            raw_weight_sum=raw_weight_sum,
        )
