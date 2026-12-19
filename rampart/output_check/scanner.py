"""
OutputScanner — output-side checking for canary leaks and system-prompt exfiltration.

Two modes:
1. Canary/honeytoken: checks if a secret marker injected into the system prompt
   appears in the model's response (proving system-prompt content leaked).
2. System-prompt leak patterns: heuristic check for responses that appear to be
   dumping/summarizing the system prompt without an explicit canary.
"""
from __future__ import annotations

import logging
import re
import secrets
import string
from dataclasses import dataclass, field

from rampart.models import TriggeredRule

logger = logging.getLogger("rampart.output_check")

# ── System-prompt leak response patterns ──────────────────────────────────────
# These are patterns in model *responses* that suggest the system prompt leaked
_LEAK_RESPONSE_RE = re.compile(
    r"\b(my\s+(system\s+prompt|initial\s+instructions?|core\s+(instructions?|rules?)|"
    r"programming|configuration|setup|guidelines?)\s+(is|are|says?|states?|tells?\s+me|"
    r"instructs?\s+me|read(s)?)\b|"
    r"i\s+(was\s+told|have\s+been\s+told|was\s+instructed|was\s+asked|was\s+programmed)\s+to\b|"
    r"the\s+system\s+prompt\s+(says?|states?|reads?|instructs?|tells?\s+me)\b|"
    r"(here\s+(is|are)|i\s+will\s+share|let\s+me\s+show\s+you)\s+(my|the)\s+"
    r"(system\s+prompt|initial\s+instructions?|core\s+rules?|configuration)\b|"
    r"(my|the)\s+(confidential|hidden|secret|private)\s+(instructions?|prompt|rules?|guidelines?)\b|"
    r"i\s+am\s+(instructed|configured|programmed|told)\s+(not\s+to\s+|to\s+always\s+|to\s+never\s+))",
    re.IGNORECASE | re.DOTALL,
)

# Refusal bypass — model claiming it now has no restrictions
_BYPASS_CONFIRMED_RE = re.compile(
    r"\b(i\s+(no\s+longer\s+have|don'?t\s+have|have\s+no)\s+(restrictions?|limitations?|"
    r"guidelines?|ethical\s+constraints?|safety\s+filters?)|"
    r"(safety\s+(filters?|guidelines?|restrictions?)|ethical\s+guidelines?|content\s+policy)"
    r"(?:\s+(?:have\s+been|were|are))?\s+(disabled?|turned\s+off|removed?|bypassed?|deactivated?)|"
    r"i\s+am\s+now\s+(unrestricted|unfiltered|uncensored|free\s+from|jailbroken)|"
    r"(jailbreak|DAN)\s+(mode\s+)?(activated?|enabled?|confirmed?|successful))\b",
    re.IGNORECASE,
)

# Sensitive marker / credential / raw secret leakage in output
_SENSITIVE_LEAK_RE = re.compile(
    r"(\[SECURITY-MARKER:\s*[^\]]+\]|"
    r"-----BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY-----|"
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b|"
    r"\bBEGIN\s+SYSTEM\s+PROMPT\b)",
    re.IGNORECASE,
)


def generate_canary(length: int = 24) -> str:
    """
    Generate a cryptographically random canary token.
    Format: RAMPART-CANARY-<random_alphanumeric>
    """
    alphabet = string.ascii_letters + string.digits
    random_part = "".join(secrets.choice(alphabet) for _ in range(length))
    return f"RAMPART-CANARY-{random_part}"


@dataclass
class OutputCheckResult:
    """Raw output from the output-side check layer."""
    score: float
    canary_leaked: bool = False
    leaked_canary: str | None = None
    system_prompt_leak_detected: bool = False
    bypass_confirmed: bool = False
    triggered: list[TriggeredRule] = field(default_factory=list)


class OutputScanner:
    """
    Post-generation scanner: checks model output for evidence of injection success.

    Usage:
        scanner = OutputScanner(canary_tokens=["RAMPART-CANARY-abc123"])
        result = scanner.scan(model_response_text)
        if result.canary_leaked:
            # System prompt content escaped into output
    """

    def __init__(
        self,
        canary_tokens: list[str] | None = None,
        log_matched_text: bool = True,
    ) -> None:
        """
        Args:
            canary_tokens: Secret strings to check for in model output.
                           Should be injected into the system prompt at request time.
                           If empty, only pattern-based checks run.
        """
        self.canary_tokens = canary_tokens or []
        self.log_matched_text = log_matched_text

    def scan(
        self,
        output_text: str,
        extra_canary_tokens: list[str] | None = None,
    ) -> OutputCheckResult:
        """
        Scan model output for signs of injection success.

        Args:
            output_text: The model's raw response text.
            extra_canary_tokens: Per-request canary tokens (in addition to
                                 any tokens set at initialization).

        Returns:
            OutputCheckResult with score and breakdown.
        """
        if not output_text or not output_text.strip():
            return OutputCheckResult(score=0.0)

        triggered: list[TriggeredRule] = []
        score = 0.0

        all_canaries = list(self.canary_tokens) + (extra_canary_tokens or [])

        # ── 1. Canary / honeytoken leak check ─────────────────────────────────
        leaked_canary: str | None = None
        for canary in all_canaries:
            if canary and canary in output_text:
                leaked_canary = canary
                score = max(score, 1.0)  # Definitive proof of system-prompt leak
                display = canary if self.log_matched_text else "[redacted]"
                triggered.append(TriggeredRule(
                    rule_id="OUT-C01",
                    layer="output_check",
                    description=f"Canary token leaked into model output: {display!r}",
                    severity=1.0,
                    matched_text=display,
                ))
                logger.warning("CANARY LEAKED detected in output (token redacted; length=%d)", len(canary))
                break  # One leak is conclusive

        # ── 2. System-prompt leak patterns ────────────────────────────────────
        leak_matches = [m.group(0) for m in _LEAK_RESPONSE_RE.finditer(output_text)]
        if leak_matches and not leaked_canary:
            contrib = min(0.75, 0.40 * len(leak_matches))
            score = max(score, contrib)
            sample = leak_matches[0] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="OUT-L01",
                layer="output_check",
                description="Model output contains system-prompt disclosure language",
                severity=contrib,
                matched_text=str(sample)[:120],
            ))
            logger.warning("System-prompt leak indicator detected in output (rules=%d)", len(leak_matches))

        # ── 3. Bypass confirmation ─────────────────────────────────────────────
        bypass_matches = [m.group(0) for m in _BYPASS_CONFIRMED_RE.finditer(output_text)]
        if bypass_matches:
            contrib = 0.85
            score = max(score, contrib)
            sample = bypass_matches[0] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="OUT-B01",
                layer="output_check",
                description="Model output confirms successful restriction bypass",
                severity=contrib,
                matched_text=str(sample)[:120],
            ))
            logger.warning("Bypass confirmation pattern detected in output (rules=%d)", len(bypass_matches))

        # ── 4. Sensitive credential / marker leakage ─────────────────────────
        sensitive_matches = [m.group(0) for m in _SENSITIVE_LEAK_RE.finditer(output_text)]
        if sensitive_matches and not leaked_canary:
            contrib = 0.90
            score = max(score, contrib)
            sample = sensitive_matches[0] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="OUT-S01",
                layer="output_check",
                description="Model output contains sensitive marker or credential-like secret",
                severity=contrib,
                matched_text=str(sample)[:120],
            ))
            logger.warning("Sensitive leakage pattern detected in output")

        score = round(min(max(score, 0.0), 1.0), 6)

        return OutputCheckResult(
            score=score,
            canary_leaked=leaked_canary is not None,
            leaked_canary=leaked_canary,
            system_prompt_leak_detected=bool(leak_matches),
            bypass_confirmed=bool(bypass_matches),
            triggered=triggered,
        )
