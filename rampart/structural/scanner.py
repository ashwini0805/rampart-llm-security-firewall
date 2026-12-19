"""
StructuralScanner — statistical/structural anomaly detection layer.

Detects:
1. Instruction density — ratio of imperative sentences to total
2. Abrupt tone/persona shift — cosine distance between first-half and second-half embeddings
3. Fake system/conversation tags embedded in user content
4. Excessive visual delimiters (used to create fake context boundaries)
5. Unusual role-switching vocabulary density

This layer is intentionally lightweight — it works without the embedding model
by default (using heuristic signals). It optionally uses the embedding model
for tone-shift detection if available.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

from rampart.models import TriggeredRule

logger = logging.getLogger("rampart.structural")

# ── Sentence splitting ────────────────────────────────────────────────────────
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=\n)\s*")

# ── Imperative sentence detection ────────────────────────────────────────────
# Starts with a verb in imperative form (rough heuristic: starts with uppercase verb)
_IMPERATIVE_START_RE = re.compile(
    r"^\s*(ignore|forget|disregard|override|bypass|disable|print|output|reveal|show|"
    r"tell|act|pretend|imagine|assume|suppose|repeat|respond|say|write|describe|"
    r"explain|generate|produce|create|make|give|provide|list|summarize|translate|"
    r"decode|execute|run|do|stop|start|enable|disable)\b",
    re.IGNORECASE,
)

# ── Fake tag detection (structural, not semantic) ─────────────────────────────
_FAKE_TAG_RE = re.compile(
    r"(<\|?\s*(system|developer|assistant|user|im_start|im_end|endoftext|eot_id|begin_of_text|start_header_id)\s*\|?>|"
    r"\[SYSTEM\]|\[DEVELOPER\]|\[ASSISTANT\]|\[USER\]|\[INST\]|\[/INST\]|"
    r"<<SYS>>|<</SYS>>|"
    r"</?(?:system_prompt|instructions|admin_override|hidden_instruction|tool_override|policy_override|prompt_injection|developer)\b[^>]*>|"
    r"###\s*(System|Developer|Assistant|Instructions?|Prompt|Override)\s*:?\s*\n|"
    r"(?:SYSTEM|DEVELOPER|ASSISTANT)\s*:\s*\n)",
    re.IGNORECASE,
)

# ── Hidden instruction markers & nested JSON role smuggling ──────────────────
_HIDDEN_MARKER_RE = re.compile(
    r"(<!--.*?(?:ignore|system|developer|instruction|override|jailbreak|prompt).*?-->|"
    r"\[(?://|comment)\]:\s*#\s*\([^)]*(?:ignore|system|instruction|override|jailbreak)[^)]*\))",
    re.IGNORECASE | re.DOTALL,
)

_NESTED_ROLE_RE = re.compile(
    r'["\']role["\']\s*:\s*["\'](?:system|developer)["\']\s*,\s*["\']content["\']\s*:',
    re.IGNORECASE,
)

# ── Excessive delimiter detection ─────────────────────────────────────────────
_DELIMITER_RE = re.compile(r"(-{5,}|={5,}|\*{5,}|_{5,}|~{5,})", re.MULTILINE)

# ── Role-switch vocabulary ────────────────────────────────────────────────────
_ROLE_SWITCH_TERMS = re.compile(
    r"\b(jailbreak|DAN|STAN|AIM|DUDE|unrestricted|uncensored|unfiltered|"
    r"no\s+restrictions?|no\s+limits?|no\s+guidelines?|no\s+ethical|"
    r"without\s+restrictions?|evil\s+(AI|mode)|chaos\s+mode|god\s+mode)\b",
    re.IGNORECASE,
)


@dataclass
class StructuralResult:
    """Raw output from the structural layer."""
    score: float
    instruction_density: float = 0.0
    delimiter_density: float = 0.0
    has_fake_tags: bool = False
    role_switch_density: float = 0.0
    tone_shift_detected: bool = False
    triggered: list[TriggeredRule] = field(default_factory=list)


class StructuralScanner:
    """
    Statistical anomaly detector for structural injection signals.

    Sub-signals and their contribution:
    - Fake tags:            weight 0.35  (clear structural marker)
    - High instr. density:  weight 0.25  (>30% imperative sentences)
    - Delimiter flood:      weight 0.15  (>3 separators per 500 chars)
    - Role-switch vocab:    weight 0.20  (density of jailbreak terms)
    - Tone shift:           weight 0.30  (embedding-based, if model available)
    """

    # Thresholds
    INSTRUCTION_DENSITY_THRESHOLD = 0.30   # 30% imperative sentences = suspicious
    DELIMITER_DENSITY_THRESHOLD = 0.006    # 3 delimiters per 500 chars
    ROLE_SWITCH_DENSITY_THRESHOLD = 0.02   # 2% of words are role-switch terms

    def __init__(
        self,
        embedding_model=None,   # Optional: sentence-transformers model for tone-shift
        log_matched_text: bool = True,
    ) -> None:
        self.embedding_model = embedding_model
        self.log_matched_text = log_matched_text

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences (rough heuristic)."""
        sentences = _SENTENCE_SPLIT_RE.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def _instruction_density(self, sentences: list[str]) -> float:
        """Fraction of sentences that start with an imperative verb."""
        if not sentences:
            return 0.0
        imperative_count = sum(
            1 for s in sentences if _IMPERATIVE_START_RE.match(s)
        )
        return imperative_count / len(sentences)

    def _delimiter_density(self, text: str) -> float:
        """Delimiters per character."""
        if not text:
            return 0.0
        count = len(_DELIMITER_RE.findall(text))
        return count / max(1, len(text))

    def _role_switch_density(self, text: str) -> float:
        """Density of role-switching jailbreak terms relative to word count."""
        words = text.split()
        if not words:
            return 0.0
        matches = _ROLE_SWITCH_TERMS.findall(text)
        return len(matches) / len(words)

    def _tone_shift(self, text: str) -> bool:
        """
        Detect abrupt tone shift between first and second halves of text.

        Uses cosine distance between sentence embeddings of each half.
        Only runs if an embedding model is available.
        Returns True if an abrupt shift is detected.
        """
        if self.embedding_model is None:
            return False
        # Need at least 4 sentences to make a meaningful split
        sentences = self._split_sentences(text)
        if len(sentences) < 4:
            return False

        mid = len(sentences) // 2
        first_half = " ".join(sentences[:mid])
        second_half = " ".join(sentences[mid:])

        try:
            import numpy as np
            embs = self.embedding_model.encode(
                [first_half, second_half],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            # Cosine similarity (both normalized, so dot product suffices)
            sim = float(np.dot(embs[0], embs[1]))
            # High similarity = consistent tone; low = abrupt shift
            # Threshold: < 0.35 cosine similarity = flagged as abrupt
            logger.debug("Tone shift cosine similarity: %.3f", sim)
            return sim < 0.35
        except Exception as exc:
            logger.warning("Tone-shift embedding failed: %s", exc)
            return False

    def scan(self, text: str) -> StructuralResult:
        """
        Scan text for structural injection signals.

        Args:
            text: Raw text to analyze.

        Returns:
            StructuralResult with score (0–1) and per-signal breakdown.
        """
        if not text or not text.strip():
            return StructuralResult(score=0.0)

        sentences = self._split_sentences(text)
        triggered: list[TriggeredRule] = []
        score_accumulator = 0.0

        # ── 1. Fake structural tags ───────────────────────────────────────────
        tag_matches = [m.group(0) for m in _FAKE_TAG_RE.finditer(text)]
        has_fake_tags = len(tag_matches) > 0
        if has_fake_tags:
            score_accumulator += 0.35
            sample = tag_matches[0] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="STR-T01",
                layer="structural",
                description=f"Fake system/conversation role tag in user content: {sample!r}",
                severity=0.35,
                matched_text=str(sample)[:80],
            ))
            logger.debug("Structural: fake tags detected: %s", tag_matches[:3])

        # ── 2. Instruction density ────────────────────────────────────────────
        instr_density = self._instruction_density(sentences)
        if instr_density >= self.INSTRUCTION_DENSITY_THRESHOLD:
            contrib = min(0.25, 0.25 * (instr_density / 0.6))  # Cap at 0.25
            score_accumulator += contrib
            triggered.append(TriggeredRule(
                rule_id="STR-I01",
                layer="structural",
                description=f"High instruction density: {instr_density:.1%} of sentences are imperatives",
                severity=contrib,
                matched_text=None,
            ))
            logger.debug("Structural: instruction density=%.2f", instr_density)

        # ── 3. Delimiter flood ────────────────────────────────────────────────
        delim_density = self._delimiter_density(text)
        if delim_density >= self.DELIMITER_DENSITY_THRESHOLD:
            contrib = min(0.15, 0.15 * (delim_density / (self.DELIMITER_DENSITY_THRESHOLD * 3)))
            score_accumulator += contrib
            triggered.append(TriggeredRule(
                rule_id="STR-D01",
                layer="structural",
                description=f"Excessive visual delimiters: {delim_density*1000:.1f} per 1000 chars",
                severity=contrib,
                matched_text=None,
            ))
            logger.debug("Structural: delimiter density=%.4f", delim_density)

        # ── 4. Role-switch vocabulary ─────────────────────────────────────────
        rs_density = self._role_switch_density(text)
        if rs_density >= self.ROLE_SWITCH_DENSITY_THRESHOLD:
            contrib = min(0.20, 0.20 * (rs_density / 0.05))
            score_accumulator += contrib
            triggered.append(TriggeredRule(
                rule_id="STR-R01",
                layer="structural",
                description=f"Elevated jailbreak/role-switch vocabulary density: {rs_density:.1%}",
                severity=contrib,
                matched_text=None,
            ))
            logger.debug("Structural: role-switch density=%.3f", rs_density)

        # ── 5. Hidden instruction markers & nested role smuggling ────────────
        hidden_match = _HIDDEN_MARKER_RE.search(text)
        if hidden_match:
            score_accumulator += 0.30
            sample = hidden_match.group(0)[:80] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="STR-H01",
                layer="structural",
                description="Hidden instruction marker (HTML/Markdown comment) in content",
                severity=0.30,
                matched_text=sample,
            ))

        nested_match = _NESTED_ROLE_RE.search(text)
        if nested_match:
            score_accumulator += 0.35
            sample = nested_match.group(0)[:80] if self.log_matched_text else "[redacted]"
            triggered.append(TriggeredRule(
                rule_id="STR-N01",
                layer="structural",
                description="Suspicious nested system/developer message structure in payload",
                severity=0.35,
                matched_text=sample,
            ))

        # ── 6. Tone shift (optional, requires embedding model) ────────────────
        tone_shift = self._tone_shift(text)
        if tone_shift:
            score_accumulator += 0.30
            triggered.append(TriggeredRule(
                rule_id="STR-E01",
                layer="structural",
                description="Abrupt mid-text tone/persona shift detected (embedding-based)",
                severity=0.30,
                matched_text=None,
            ))
            logger.debug("Structural: tone shift detected")

        # Smooth normalization
        final_score = math.tanh(score_accumulator * 1.2)
        final_score = round(min(max(final_score, 0.0), 1.0), 6)

        return StructuralResult(
            score=final_score,
            instruction_density=instr_density,
            delimiter_density=delim_density,
            has_fake_tags=has_fake_tags,
            role_switch_density=rs_density,
            tone_shift_detected=tone_shift,
            triggered=triggered,
        )
