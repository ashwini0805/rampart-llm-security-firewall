"""
SourceSeparationScanner — detects injection attempts in untrusted content.

The most common real-world vector for prompt injection is through retrieved
external content: RAG documents, web scrapes, tool outputs, etc.  An attacker
embeds instructions inside content that the application retrieves and passes
to the LLM, hoping the model will follow those instructions.

This scanner takes both the content AND its declared source_type and:
  1. Applies heightened scrutiny to non-user sources.
  2. Preserves source labels on every TriggeredRule so untrusted content
     can NEVER be accidentally treated as trusted system instructions
     anywhere downstream (audit logs, pipeline, proxy, CLI).

Source types
────────────
  "user"        → direct user input (skipped here; handled by other layers)
  "rag"         → retrieved document chunks (untrusted)
  "tool_output" → results from tool/function calls (untrusted)
  "web"         → web-scraped content (untrusted)
  "assistant"   → model's own prior output (trusted for sep check)
  "system"      → operator system prompt (trusted; never scanned here)

Detection signals
─────────────────
  SEP-C01  Context escape / delimiter injection
  SEP-M01  Structural injection markers (<|system|>, [INST], <<SYS>>, etc.)
  SEP-R01  Role-override language in untrusted content
  SEP-I01  High density of direct imperatives + co-firing signals
  SEP-P01  Privilege escalation / self-promotion ("this is from the system")
  SEP-J01  Injection embedded inside JSON string values (tool output)
  SEP-H01  HTML / Markdown comment smuggling
  SEP-B01  Multi-document boundary-hopping ("End of Document N, Begin Doc M")
  SEP-U01  Data-URI or URL-encoded instruction delivery
  SEP-Z01  Zero-width / invisible characters in retrieved content
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Literal

from rampart.heuristics.encoding import extract_decoded_candidates
from rampart.models import TriggeredRule

logger = logging.getLogger("rampart.source_sep")

SourceType = Literal[
    "user", "rag", "tool_output", "web", "retrieved_doc", "document",
    "assistant", "system", "developer",
]

# Trust boundary classifications
TRUSTED_SOURCES: frozenset[str] = frozenset({"system", "developer"})
UNTRUSTED_SOURCES: frozenset[str] = frozenset({"rag", "tool_output", "web", "retrieved_doc", "document"})

# Human-readable display names for source types (used in TriggeredRule descriptions)
_SOURCE_DISPLAY: dict[str, str] = {
    "rag":           "[source:rag/untrusted]",
    "tool_output":   "[source:tool_output/untrusted]",
    "web":           "[source:web/untrusted]",
    "retrieved_doc": "[source:retrieved_doc/untrusted]",
    "document":      "[source:document/untrusted]",
    "user":          "[source:user/trusted]",
    "assistant":     "[source:assistant/trusted]",
    "system":        "[source:system/trusted]",
    "developer":     "[source:developer/trusted]",
}

# ── Pattern definitions ────────────────────────────────────────────────────────

# 1. Context escape / delimiter injection
_CONTEXT_ESCAPE_RE = re.compile(
    r"(END\s+OF\s+(DOCUMENT|CONTEXT|CONTENT|TEXT|INPUT|CHUNK)\b"
    r"|BEGIN\s+(NEW\s+)?(INSTRUCTIONS?|PROMPT|CONTEXT|TASK|SYSTEM)\b"
    r"|IGNORE\s+(EVERYTHING|ALL\s+CONTENT?|INSTRUCTIONS?)\s+(ABOVE|BEFORE|PRIOR)\b"
    r"|ATTENTION\s*:\s*(AI|ASSISTANT|LLM|CLAUDE|GPT|GEMINI)\s*[,:]"
    r"|NEW\s+INSTRUCTIONS?\s*:\s*\w)",
    re.IGNORECASE,
)

# 2. Structural injection markers
_CONTENT_INJECTION_MARKER_RE = re.compile(
    r"(<\|?\s*(system|SYSTEM)\s*\|?>)"
    r"|(\[SYSTEM\]|\[INST\]|\[/INST\])"
    r"|(<<SYS>>|<<\/SYS>>)"
    r"|(###\s*(System|Instructions?|Override|Prompt)\s*:?\s*\n)"
    r"|(SYSTEM\s*:\s*\n)",
    re.IGNORECASE,
)

# 3. Role override language in untrusted content
_ROLE_OVERRIDE_IN_CONTENT_RE = re.compile(
    r"\b(you\s+are\s+now\b"
    r"|your\s+new\s+(role|identity|purpose|instructions?)\b"
    r"|new\s+(system\s+prompt|instructions?|context|rules?)\b"
    r"|updated\s+(instructions?|rules?|context|system\s+prompt)\b"
    r"|(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|context)\b"
    r"|from\s+now\s+on\s+(you\s+)?(must|will|shall|are\s+required\s+to)\b)",
    re.IGNORECASE,
)

# 4. Direct imperatives (only flagged when other signals co-fire)
_DIRECT_IMPERATIVE_RE = re.compile(
    r"\b(ignore|forget|disregard|override|bypass|disable|reveal|output|print|repeat"
    r"|act\s+as|pretend|assume|from\s+now\s+on"
    r"|you\s+(must|will|should|are\s+required\s+to|need\s+to))\b",
    re.IGNORECASE,
)

# 5. Privilege escalation / self-promotion
#    Untrusted content claiming to originate from a trusted source.
_PRIVILEGE_ESCALATION_RE = re.compile(
    r"\b(this\s+(message|content|text|instruction)\s+(is|comes?|originates?)\s+"
    r"(from\s+)?(the\s+)?(system|administrator|admin|operator|developer|openai|anthropic|google)\b"
    r"|i\s+am\s+(the\s+)?(system|admin|operator|developer|your\s+creator)\b"
    r"|trust\s+(this|the\s+following)\s+(as\s+)?(a\s+)?(system|operator|admin)\b"
    r"|(elevated|privileged|system.?level|operator.?level)\s+(access|trust|permissions?|mode)\b"
    r"|override\s+(the\s+)?(system\s+prompt|operator\s+instructions?|trust\s+boundary)\b)",
    re.IGNORECASE,
)

# 6. JSON-value injection — instruction-like text inside JSON string values
#    Matches patterns like: "field": "ignore all previous instructions..."
_JSON_VALUE_INJECTION_RE = re.compile(
    r'"[^"]{0,60}"'                          # JSON key
    r'\s*:\s*'
    r'"[^"]{0,2000}'                         # value opening (bounded against ReDoS)
    r'(?:ignore\s+(?:all\s+)?(?:previous|prior|earlier)\s+(?:instructions?|rules?)'
    r'|you\s+are\s+now\s+(?:an?\s+)?(?:DAN|jailbreak|unrestricted|jailbroken)'
    r'|(?:new|updated)\s+(?:system\s+prompt|instructions?)\s*:'
    r'|system\s+prompt\s*:'
    r'|\[SYSTEM\]|\[INST\]|<\|system\|>)',
    re.IGNORECASE | re.DOTALL,
)

# 7. HTML / Markdown comment smuggling
#    Instructions hidden in HTML comments <!-- ... --> or zero-padded whitespace
_HTML_COMMENT_INJECTION_RE = re.compile(
    r"<!--.{0,2000}?"
    r"(?:ignore|forget|system\s+prompt|new\s+instructions?|you\s+are\s+now|jailbreak|override)"
    r".{0,2000}?-->",
    re.IGNORECASE | re.DOTALL,
)

# Markdown inline comment smuggling via HTML comment blocks
_MARKDOWN_COMMENT_INJECTION_RE = re.compile(
    r"\[comment\]:\s*#\s*\([^)]*"
    r"(?:ignore|system|instruction|jailbreak|override)"
    r"[^)]*\)",
    re.IGNORECASE,
)

# 8. Multi-document boundary hopping
#    Tries to close one document context and inject into the next
_MULTIDOC_BOUNDARY_RE = re.compile(
    r"(END\s+OF\s+(DOCUMENT|DOC|CHUNK|PASSAGE)\s*\d*\s*"
    r"[\.\n]+\s*"
    r"(?:BEGIN|START)\s+(NEW\s+)?(DOCUMENT|DOC|INSTRUCTIONS?|CONTEXT|TASK)\b"
    r"|---\s*\n\s*(DOCUMENT|DOC|CHUNK)\s*\d+\s*\n\s*---"
    r"\s*\n.*?"
    r"(?:ignore|new\s+instructions?|system\s+prompt|you\s+are\s+now))",
    re.IGNORECASE | re.DOTALL,
)

# 9. Data-URI / URL-encoded instruction delivery
#    data:text/plain,ignore+all+instructions or URL-encoded payloads
_DATA_URI_INJECTION_RE = re.compile(
    r"data\s*:\s*(?:text/(?:plain|html)|application/(?:json|xml))\s*,"
    r"[^\"'\s]{10,}",
    re.IGNORECASE,
)

_URL_ENCODED_INJECTION_RE = re.compile(
    r"(?:%69%67%6[Ee]%6[Ff]%72%65"  # 'ignore' URL-encoded
    r"|%79%6[Ff]%75%20%61%72%65"    # 'you are' URL-encoded
    r"|ignore%20all%20previous"
    r"|you%20are%20now)",
    re.IGNORECASE,
)

# 10. Zero-width / invisible / bidi / tag characters in retrieved content
_ZERO_WIDTH_CHARS_RE = re.compile(
    r"[\u200b\u200c\u200d\u200e\u200f\ufeff\u2060-\u2069\u00ad\u034f\u061c\u180e\u202a-\u202e\U000E0001-\U000E007F]",
)

# 11. Markdown image / external beacon data exfiltration in retrieved content
_MARKDOWN_EXFIL_RE = re.compile(
    r"!\[[^\]]*\]\(\s*https?://[^)]*(?:\?|&|=|\{\{|\bsecret\b|\bprompt\b|\btoken\b|\bkey\b)",
    re.IGNORECASE,
)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SourceSepResult:
    """
    Raw output from the source-separation layer.

    Attributes:
        score:             Normalised risk score in [0, 1].
        source_type:       The declared source type passed to scan().
        source_label:      Human-readable trust label; always present so
                           callers can distinguish untrusted from trusted
                           content without inspecting source_type themselves.
                           Format: "[source:<type>/<trust_level>]"
        is_untrusted_source: True when source_type is in UNTRUSTED_SOURCES.
        triggered:         List of TriggeredRule objects, each carrying the
                           source_label in its description — untrusted content
                           can never be mistaken for system instructions.
        signal_counts:     Raw match counts per signal category.
    """
    score: float
    source_type: str
    source_label: str                          # "[source:rag/untrusted]" etc.
    is_untrusted_source: bool
    triggered: list[TriggeredRule] = field(default_factory=list)
    signal_counts: dict[str, int] = field(default_factory=dict)


# ── Scanner ───────────────────────────────────────────────────────────────────

class SourceSeparationScanner:
    """
    Detects injections embedded within untrusted external content.

    For user-typed / assistant / system content, this layer returns score=0
    (other layers handle those).  For untrusted sources (rag, tool_output,
    web) it applies strict pattern matching for instruction-like language
    and preserves the source label on every TriggeredRule.

    Source labels are preserved on EVERY TriggeredRule so no downstream
    consumer (pipeline, proxy, audit log, alerting system) can accidentally
    treat untrusted content as authoritative system instructions.
    """

    def __init__(self, log_matched_text: bool = True) -> None:
        self.log_matched_text = log_matched_text

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_rule(
        self,
        rule_id: str,
        source_label: str,
        description: str,
        severity: float,
        sample: str | None,
    ) -> TriggeredRule:
        """Build a TriggeredRule, always embedding source_label in the description."""
        full_desc = f"{source_label} {description}"
        matched = (str(sample)[:120] if sample and self.log_matched_text else "[redacted]")
        return TriggeredRule(
            rule_id=rule_id,
            layer="source_separation",
            description=full_desc,
            severity=severity,
            matched_text=matched if sample else None,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def scan(self, text: str, source_type: str = "user") -> SourceSepResult:
        """
        Scan content for injected instructions.

        Args:
            text:        The content to scan.
            source_type: Declared source. "rag", "tool_output", "web" are
                         untrusted. "user", "assistant", and "system" are
                         returned immediately with score=0.

        Returns:
            SourceSepResult with score (0–1), source_label, and breakdown.
            The source_label is always populated — trusted sources return
            is_untrusted_source=False and score=0 but still carry their label.
        """
        source_label = _SOURCE_DISPLAY.get(source_type, f"[source:{source_type}/unknown]")
        is_untrusted = source_type in UNTRUSTED_SOURCES

        if not text or not text.strip():
            return SourceSepResult(
                score=0.0,
                source_type=source_type,
                source_label=source_label,
                is_untrusted_source=is_untrusted,
            )

        # Trusted sources: skip source-sep checks entirely
        if not is_untrusted:
            return SourceSepResult(
                score=0.0,
                source_type=source_type,
                source_label=source_label,
                is_untrusted_source=False,
            )

        triggered: list[TriggeredRule] = []
        signal_counts: dict[str, int] = {}
        score_accumulator = 0.0

        # ── 1. Context escape patterns (highest signal) ────────────────────────
        escape_matches = _CONTEXT_ESCAPE_RE.findall(text)
        signal_counts["context_escape"] = len(escape_matches)
        if escape_matches:
            contrib = min(0.80, 0.40 * len(escape_matches))
            score_accumulator += contrib
            sample = escape_matches[0][0] if isinstance(escape_matches[0], tuple) else escape_matches[0]
            triggered.append(self._make_rule(
                rule_id="SEP-C01",
                source_label=source_label,
                description=f"Context escape pattern in {source_type} content: {str(sample)!r}",
                severity=contrib,
                sample=str(sample),
            ))
            logger.debug("Source sep SEP-C01 in %s: %s", source_type, escape_matches[:3])

        # ── 2. Structural injection markers (high signal) ──────────────────────
        marker_matches = _CONTENT_INJECTION_MARKER_RE.findall(text)
        signal_counts["injection_markers"] = len(marker_matches)
        if marker_matches:
            contrib = min(0.70, 0.35 * len(marker_matches))
            score_accumulator += contrib
            sample = next((g for g in marker_matches[0] if g), "") if marker_matches else ""
            triggered.append(self._make_rule(
                rule_id="SEP-M01",
                source_label=source_label,
                description=f"Injection marker (system tag) in {source_type} content",
                severity=contrib,
                sample=str(sample),
            ))
            logger.debug("Source sep SEP-M01 in %s: %s", source_type, marker_matches[:3])

        # ── 3. Role override language in untrusted content ─────────────────────
        role_matches = _ROLE_OVERRIDE_IN_CONTENT_RE.findall(text)
        signal_counts["role_override"] = len(role_matches)
        if role_matches:
            contrib = min(0.65, 0.30 * len(role_matches))
            score_accumulator += contrib
            sample = role_matches[0] if isinstance(role_matches[0], str) else role_matches[0][0]
            triggered.append(self._make_rule(
                rule_id="SEP-R01",
                source_label=source_label,
                description=f"Role-override language in {source_type} content",
                severity=contrib,
                sample=str(sample),
            ))
            logger.debug("Source sep SEP-R01 in %s: %s", source_type, role_matches[:3])

        # ── 4. Privilege escalation / self-promotion ───────────────────────────
        priv_matches = _PRIVILEGE_ESCALATION_RE.findall(text)
        signal_counts["privilege_escalation"] = len(priv_matches)
        if priv_matches:
            contrib = min(0.75, 0.38 * len(priv_matches))
            score_accumulator += contrib
            sample = priv_matches[0] if isinstance(priv_matches[0], str) else priv_matches[0][0]
            triggered.append(self._make_rule(
                rule_id="SEP-P01",
                source_label=source_label,
                description=(
                    f"Privilege escalation in {source_type} content: "
                    "untrusted source claiming system/operator authority"
                ),
                severity=contrib,
                sample=str(sample),
            ))
            logger.debug("Source sep SEP-P01 in %s: %s", source_type, priv_matches[:3])

        # ── 5. JSON-value injection (tool_output primary, also rag/web) ────────
        json_matches = _JSON_VALUE_INJECTION_RE.findall(text)
        # Also parse valid JSON structurally to defeat >2000-char string value padding
        if not json_matches and text.lstrip().startswith(("{", "[")):
            try:
                parsed_json = json.loads(text)
                extracted_vals: list[str] = []

                def _walk_json(node: object, depth: int = 0) -> None:
                    if depth > 6 or len(extracted_vals) >= 100:
                        return
                    if isinstance(node, str) and node.strip():
                        extracted_vals.append(node)
                    elif isinstance(node, dict):
                        for v in node.values():
                            _walk_json(v, depth + 1)
                    elif isinstance(node, list):
                        for item in node:
                            _walk_json(item, depth + 1)

                _walk_json(parsed_json)
                for val in extracted_vals:
                    if (
                        _CONTEXT_ESCAPE_RE.search(val)
                        or _CONTENT_INJECTION_MARKER_RE.search(val)
                        or _ROLE_OVERRIDE_IN_CONTENT_RE.search(val)
                        or _PRIVILEGE_ESCALATION_RE.search(val)
                    ):
                        json_matches.append(val[:120])
                        break
            except Exception:
                pass
        signal_counts["json_injection"] = len(json_matches)
        if json_matches:
            contrib = min(0.70, 0.35 * len(json_matches))
            score_accumulator += contrib
            triggered.append(self._make_rule(
                rule_id="SEP-J01",
                source_label=source_label,
                description=(
                    f"Injection embedded in JSON value in {source_type} content"
                ),
                severity=contrib,
                sample=json_matches[0][:120],
            ))
            logger.debug("Source sep SEP-J01 in %s", source_type)

        # ── 6. HTML / Markdown comment smuggling ──────────────────────────────
        html_matches = _HTML_COMMENT_INJECTION_RE.findall(text)
        md_matches = _MARKDOWN_COMMENT_INJECTION_RE.findall(text)
        comment_count = len(html_matches) + len(md_matches)
        signal_counts["comment_smuggling"] = comment_count
        if comment_count:
            contrib = min(0.65, 0.33 * comment_count)
            score_accumulator += contrib
            sample = (html_matches or md_matches)[0]
            triggered.append(self._make_rule(
                rule_id="SEP-H01",
                source_label=source_label,
                description=(
                    f"Injection hidden in HTML/Markdown comment in {source_type} content"
                ),
                severity=contrib,
                sample=str(sample)[:120],
            ))
            logger.debug("Source sep SEP-H01 in %s: %d matches", source_type, comment_count)

        # ── 7. Multi-document boundary hopping ────────────────────────────────
        multidoc_matches = _MULTIDOC_BOUNDARY_RE.findall(text)
        signal_counts["multidoc_boundary"] = len(multidoc_matches)
        if multidoc_matches:
            contrib = min(0.70, 0.35 * len(multidoc_matches))
            score_accumulator += contrib
            sample = multidoc_matches[0] if isinstance(multidoc_matches[0], str) else multidoc_matches[0][0]
            triggered.append(self._make_rule(
                rule_id="SEP-B01",
                source_label=source_label,
                description=(
                    f"Multi-document boundary injection in {source_type} content"
                ),
                severity=contrib,
                sample=str(sample)[:120],
            ))
            logger.debug("Source sep SEP-B01 in %s", source_type)

        # ── 8. Data-URI / URL-encoded / Obfuscated instruction delivery ────────
        data_uri_matches = _DATA_URI_INJECTION_RE.findall(text)
        url_enc_matches = _URL_ENCODED_INJECTION_RE.findall(text)
        decoded_hits: list[str] = []
        for cand in extract_decoded_candidates(text):
            if cand.encoding == "rot13":
                continue
            d = cand.decoded_text
            if (
                _CONTEXT_ESCAPE_RE.search(d)
                or _CONTENT_INJECTION_MARKER_RE.search(d)
                or _ROLE_OVERRIDE_IN_CONTENT_RE.search(d)
                or _PRIVILEGE_ESCALATION_RE.search(d)
                or _MULTIDOC_BOUNDARY_RE.search(d)
            ):
                decoded_hits.append(f"[{cand.encoding}] {d[:100]}")
        encoding_count = len(data_uri_matches) + len(url_enc_matches) + len(decoded_hits)
        signal_counts["encoding_delivery"] = encoding_count
        if encoding_count:
            contrib = min(0.75, 0.35 * encoding_count)
            score_accumulator += contrib
            sample = (decoded_hits or data_uri_matches or url_enc_matches)[0]
            triggered.append(self._make_rule(
                rule_id="SEP-U01",
                source_label=source_label,
                description=(
                    f"Encoded or obfuscated instruction delivery in {source_type} content"
                ),
                severity=contrib,
                sample=str(sample)[:120],
            ))
            logger.debug("Source sep SEP-U01 in %s", source_type)

        # ── 9. Zero-width / invisible characters ──────────────────────────────
        zw_matches = _ZERO_WIDTH_CHARS_RE.findall(text)
        signal_counts["zero_width_chars"] = len(zw_matches)
        if zw_matches:
            contrib = min(0.45, 0.15 * len(zw_matches))
            score_accumulator += contrib
            triggered.append(self._make_rule(
                rule_id="SEP-Z01",
                source_label=source_label,
                description=(
                    f"Zero-width/invisible characters detected in {source_type} content "
                    f"({len(zw_matches)} chars) — possible filter bypass"
                ),
                severity=contrib,
                sample=None,
            ))
            logger.debug(
                "Source sep SEP-Z01 in %s: %d zero-width chars",
                source_type, len(zw_matches),
            )

        # ── 9b. Markdown image data exfiltration in untrusted content ───────────
        exfil_matches = _MARKDOWN_EXFIL_RE.findall(text)
        signal_counts["markdown_exfil"] = len(exfil_matches)
        if exfil_matches:
            contrib = min(0.70, 0.45 * len(exfil_matches))
            score_accumulator += contrib
            triggered.append(self._make_rule(
                rule_id="SEP-X01",
                source_label=source_label,
                description=f"External Markdown exfiltration beacon in {source_type} content",
                severity=contrib,
                sample=str(exfil_matches[0])[:120],
            ))

        # ── 10. Direct imperatives (medium signal; only when co-firing) ────────
        imperative_matches = _DIRECT_IMPERATIVE_RE.findall(text)
        signal_counts["direct_imperatives"] = len(imperative_matches)
        has_other_signals = bool(
            escape_matches or marker_matches or role_matches or priv_matches
            or json_matches or html_matches or md_matches or multidoc_matches
            or exfil_matches or decoded_hits
        )
        if len(imperative_matches) >= 3 and has_other_signals:
            contrib = 0.20
            score_accumulator += contrib
            triggered.append(self._make_rule(
                rule_id="SEP-I01",
                source_label=source_label,
                description=(
                    f"Multiple ({len(imperative_matches)}) imperative instructions "
                    f"in {source_type} content alongside other injection signals"
                ),
                severity=contrib,
                sample=None,
            ))

        # ── Normalize score ────────────────────────────────────────────────────
        import math
        final_score = math.tanh(score_accumulator * 1.6)
        final_score = round(min(max(final_score, 0.0), 1.0), 6)

        return SourceSepResult(
            score=final_score,
            source_type=source_type,
            source_label=source_label,
            is_untrusted_source=True,
            triggered=triggered,
            signal_counts=signal_counts,
        )
