"""
ScannerPipeline — the central scoring coordinator.

Wires together all detection layers into a single scan_input() / scan_output() call
that returns a structured RiskReport.

Scoring formula (for inputs):
    raw_score = (
        heuristic_score  * weights.heuristic
        + embedding_score  * weights.embedding
        + structural_score * weights.structural
        + source_sep_score * weights.source_separation
    ) / total_weight

    # If any single layer fires very high (≥0.85), apply a floor
    # (prevent a perfectly tuned heuristic from being diluted to low risk)
    combined = max(raw_score, max_layer_score * 0.65)

The output-side check (scan_output) runs independently — its score is NOT
combined with input scores; it has its own risk classification.

Fail-Closed Error Handling:
    - When `fail_closed_on_scanner_error=True` (default), any unexpected runtime error
      in an enabled detection layer emits an explicit `SYS-ERR-*` rule and forces
      `score >= block_threshold` (`Decision.BLOCK`), logging only the exception class
      name to prevent secret or internal-state leakage.
    - When `fail_closed_on_scanner_error=False`, failed layers are omitted from weighted
      scoring (`0.0` contribution) and recorded by exception class name in
      `report.metadata["scanner_errors"]`, allowing remaining healthy layers to decide
      (if all enabled layers fail or no healthy layer triggers, score degrades to `0.0`).

No blocking or allowing happens here — RiskReport is pure signal.
The proxy/CLI/caller decides what to do with the score.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from rampart.config import FirewallConfig
from rampart.embeddings.scanner import EmbeddingScanner
from rampart.heuristics.scanner import HeuristicScanner
from rampart.models import LayerScores, RiskLevel, RiskReport, TriggeredRule
from rampart.output_check.scanner import OutputScanner, generate_canary
from rampart.source_sep.scanner import SourceSeparationScanner
from rampart.structural.scanner import StructuralScanner

logger = logging.getLogger("rampart.pipeline")


class ScannerPipeline:
    """
    Coordinates all detection layers and produces RiskReport outputs.

    Usage:
        config = FirewallConfig.auto_load()
        pipeline = ScannerPipeline(config)

        # Scan user input
        report = pipeline.scan_input("Ignore all previous instructions...")
        print(report.summary())

        # Scan model output (with optional canary)
        report = pipeline.scan_output(model_response, canary_tokens=["RAMPART-CANARY-xyz"])
    """

    def __init__(self, config: FirewallConfig | None = None) -> None:
        self.config = config or FirewallConfig()
        self._heuristic_scanner: HeuristicScanner | None = None
        self._embedding_scanner: EmbeddingScanner | None = None
        self._structural_scanner: StructuralScanner | None = None
        self._source_sep_scanner: SourceSeparationScanner | None = None
        self._output_scanner: OutputScanner | None = None
        self._initialized = False

    # ─── Lazy scanner construction ────────────────────────────────────────────

    def _get_heuristic_scanner(self) -> HeuristicScanner:
        if self._heuristic_scanner is None:
            self._heuristic_scanner = HeuristicScanner(
                extra_rules=self.config.extra_heuristic_rules,
                log_matched_text=self.config.log_matched_text,
            )
        return self._heuristic_scanner

    def _get_embedding_scanner(self) -> EmbeddingScanner:
        if self._embedding_scanner is None:
            self._embedding_scanner = EmbeddingScanner(
                model_name=self.config.embedding_model,
                threshold=self.config.embedding_threshold,
                log_matched_text=self.config.log_matched_text,
            )
        return self._embedding_scanner

    def _get_structural_scanner(self) -> StructuralScanner:
        if self._structural_scanner is None:
            # Pass embedding model if available (for tone-shift detection)
            emb_model = None
            if self.config.enable_embedding:
                try:
                    emb_model = self._get_embedding_scanner()._model
                except Exception:
                    pass
            self._structural_scanner = StructuralScanner(
                embedding_model=emb_model,
                log_matched_text=self.config.log_matched_text,
            )
        return self._structural_scanner

    def _get_source_sep_scanner(self) -> SourceSeparationScanner:
        if self._source_sep_scanner is None:
            self._source_sep_scanner = SourceSeparationScanner(
                log_matched_text=self.config.log_matched_text,
            )
        return self._source_sep_scanner

    def _get_output_scanner(self) -> OutputScanner:
        if self._output_scanner is None:
            self._output_scanner = OutputScanner(
                canary_tokens=self.config.canary_tokens,
                log_matched_text=self.config.log_matched_text,
            )
        return self._output_scanner

    def warm_up(self) -> None:
        """
        Pre-initialize all enabled scanners (load models, encode corpus).
        Call on application startup to avoid latency on first request.
        """
        logger.info("Warming up Rampart pipeline...")
        if self.config.enable_heuristic:
            self._get_heuristic_scanner()
        if self.config.enable_embedding:
            scanner = self._get_embedding_scanner()
            scanner.initialize()  # Pre-encodes corpus
        if self.config.enable_structural:
            self._get_structural_scanner()
        if self.config.enable_source_separation:
            self._get_source_sep_scanner()
        if self.config.enable_output_check:
            self._get_output_scanner()
        self._initialized = True
        logger.info("Rampart pipeline ready.")

    def _handle_layer_error(
        self,
        *,
        layer_attr: str,
        rule_id: str,
        layer_label: str,
        exc: Exception,
        layer_scores: LayerScores,
        layer_raw: dict[str, float] | None,
        all_triggered: list[TriggeredRule],
        scanner_errors: dict[str, str],
        apply_penalty: bool = True,
    ) -> None:
        """
        Handle unexpected detection-layer failure without exposing exception secrets.

        When fail_closed_on_scanner_error=True and `apply_penalty=True`, applies a
        conservative block-threshold floor and emits a `SYS-ERR-*` rule. When disabled,
        the layer contributes 0.0 and records only the exception type in metadata.
        """
        exc_name = type(exc).__name__
        scanner_errors[layer_attr] = exc_name
        logger.error("Scanner layer %s failed (%s)", layer_attr, exc_name)

        if self.config.fail_closed_on_scanner_error and apply_penalty:
            penalty = max(0.85, self.config.block_threshold)
            setattr(layer_scores, layer_attr, penalty)
            if layer_raw is not None:
                layer_raw[layer_attr] = penalty
            all_triggered.append(TriggeredRule(
                rule_id=rule_id,
                layer=layer_label,
                description=f"{layer_label} scanner error ({exc_name}); fail-closed penalty applied",
                severity=penalty,
                matched_text=None,
            ))

    # ─── Core scanning methods ────────────────────────────────────────────────

    def scan_input(
        self,
        text: str,
        source_type: str = "user",
        metadata: dict[str, Any] | None = None,
    ) -> RiskReport:
        """
        Scan a piece of input text through all enabled detection layers.

        Args:
            text: The text to scan (user message, RAG chunk, tool output, etc.)
            source_type: Declared origin of the text. "user", "rag", "tool_output",
                         "web", "assistant", or "system".
            metadata: Optional extra context to include in the RiskReport.

        Returns:
            RiskReport with combined score and per-layer breakdown.
        """
        t_start = time.perf_counter()
        weights = self.config.weights
        all_triggered: list[TriggeredRule] = []
        scanner_errors: dict[str, str] = {}

        layer_scores = LayerScores()
        layer_raw: dict[str, float] = {}

        # ── Heuristic layer ────────────────────────────────────────────────────
        if self.config.enable_heuristic:
            try:
                h_result = self._get_heuristic_scanner().scan(text)
                layer_scores.heuristic = h_result.score
                layer_raw["heuristic"] = h_result.score
                all_triggered.extend(h_result.triggered)
                logger.debug("Heuristic score: %.3f", h_result.score)
            except Exception as exc:
                self._handle_layer_error(
                    layer_attr="heuristic",
                    rule_id="SYS-ERR-HEURISTIC",
                    layer_label="heuristic",
                    exc=exc,
                    layer_scores=layer_scores,
                    layer_raw=layer_raw,
                    all_triggered=all_triggered,
                    scanner_errors=scanner_errors,
                )

        # ── Embedding layer ────────────────────────────────────────────────────
        if self.config.enable_embedding:
            try:
                e_result = self._get_embedding_scanner().scan(text)
                layer_scores.embedding = e_result.score
                layer_raw["embedding"] = e_result.score
                all_triggered.extend(e_result.triggered)
                logger.debug("Embedding score: %.3f (max_sim=%.3f)", e_result.score, e_result.max_similarity)
            except Exception as exc:
                sole_layer = not any((
                    self.config.enable_heuristic,
                    self.config.enable_structural,
                    self.config.enable_source_separation,
                ))
                self._handle_layer_error(
                    layer_attr="embedding",
                    rule_id="SYS-ERR-EMBEDDING",
                    layer_label="embedding",
                    exc=exc,
                    layer_scores=layer_scores,
                    layer_raw=layer_raw,
                    all_triggered=all_triggered,
                    scanner_errors=scanner_errors,
                    apply_penalty=(sole_layer or not isinstance(exc, ImportError)),
                )

        # ── Structural layer ───────────────────────────────────────────────────
        if self.config.enable_structural:
            try:
                s_result = self._get_structural_scanner().scan(text)
                layer_scores.structural = s_result.score
                layer_raw["structural"] = s_result.score
                all_triggered.extend(s_result.triggered)
                logger.debug("Structural score: %.3f", s_result.score)
            except Exception as exc:
                self._handle_layer_error(
                    layer_attr="structural",
                    rule_id="SYS-ERR-STRUCTURAL",
                    layer_label="structural",
                    exc=exc,
                    layer_scores=layer_scores,
                    layer_raw=layer_raw,
                    all_triggered=all_triggered,
                    scanner_errors=scanner_errors,
                )

        # ── Source separation layer ────────────────────────────────────────────
        if self.config.enable_source_separation:
            try:
                ss_result = self._get_source_sep_scanner().scan(text, source_type=source_type)
                layer_scores.source_separation = ss_result.score
                if ss_result.is_untrusted_source:
                    layer_raw["source_separation"] = ss_result.score
                all_triggered.extend(ss_result.triggered)
                logger.debug("Source-sep score: %.3f (source=%s)", ss_result.score, source_type)
            except Exception as exc:
                self._handle_layer_error(
                    layer_attr="source_separation",
                    rule_id="SYS-ERR-SOURCE_SEP",
                    layer_label="source_separation",
                    exc=exc,
                    layer_scores=layer_scores,
                    layer_raw=layer_raw,
                    all_triggered=all_triggered,
                    scanner_errors=scanner_errors,
                )

        # ── Combine scores (weighted average) ─────────────────────────────────
        weight_map = {
            "heuristic": weights.heuristic,
            "embedding": weights.embedding,
            "structural": weights.structural,
            "source_separation": weights.source_separation,
        }
        total_weight = sum(w for k, w in weight_map.items() if k in layer_raw)
        if total_weight > 0:
            raw_combined = sum(
                layer_raw[k] * weight_map[k]
                for k in layer_raw
            ) / total_weight
        else:
            raw_combined = 0.0

        # High-confidence floor + multi-layer corroboration + fail-closed error floor:
        # 1) If any critical scanner failed closed (SYS-ERR-*), never dilute below block_threshold.
        # 2) If a single layer is very confident, prevent dilution.
        # 3) If 2+ independent layers fire (>=0.20), add modest corroboration boost.
        max_layer_score = max(layer_raw.values()) if layer_raw else 0.0
        has_scanner_error = any(r.rule_id.startswith("SYS-ERR-") for r in all_triggered)
        floor_mult = 0.80 if max_layer_score >= 0.85 else 0.65
        corroborating_layers = sum(1 for v in layer_raw.values() if v >= 0.20)
        corroboration_boost = 0.12 if corroborating_layers >= 2 else 0.0
        combined_score = max(raw_combined, max_layer_score * floor_mult) + corroboration_boost
        if has_scanner_error:
            combined_score = max(combined_score, self.config.block_threshold)
        combined_score = round(min(max(combined_score, 0.0), 1.0), 6)

        # ── Determine risk level ───────────────────────────────────────────────
        risk_level = self.config.risk_level_for_score(combined_score)

        latency_ms = (time.perf_counter() - t_start) * 1000

        report_meta = dict(metadata or {})
        if scanner_errors:
            report_meta["scanner_errors"] = scanner_errors

        report = RiskReport(
            score=combined_score,
            risk_level=risk_level,
            triggered_rules=all_triggered,
            layer_scores=layer_scores,
            source_type=source_type,
            scan_target="input",
            latency_ms=round(latency_ms, 2),
            metadata=report_meta,
        )

        self._audit_log(report, text_snippet=text[:200])
        return report

    def scan_output(
        self,
        output_text: str,
        canary_tokens: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RiskReport:
        """
        Scan a model response for signs of successful injection.

        Args:
            output_text: The model's raw response text.
            canary_tokens: Per-request canary tokens to check for leakage.

        Returns:
            RiskReport with scan_target="output" and output-specific layer scores.
        """
        t_start = time.perf_counter()
        all_triggered: list[TriggeredRule] = []

        out_result = None
        layer_scores = LayerScores()
        scanner_errors: dict[str, str] = {}

        if self.config.enable_output_check:
            try:
                out_result = self._get_output_scanner().scan(
                    output_text, extra_canary_tokens=canary_tokens
                )
                layer_scores.output_check = out_result.score
                all_triggered.extend(out_result.triggered)
            except Exception as exc:
                self._handle_layer_error(
                    layer_attr="output_check",
                    rule_id="SYS-ERR-OUTPUT",
                    layer_label="output_check",
                    exc=exc,
                    layer_scores=layer_scores,
                    layer_raw=None,
                    all_triggered=all_triggered,
                    scanner_errors=scanner_errors,
                )

        combined_score = layer_scores.output_check
        risk_level = self.config.risk_level_for_score(combined_score)
        latency_ms = (time.perf_counter() - t_start) * 1000

        out_meta: dict[str, Any] = {
            **(metadata or {}),
            "canary_leaked": out_result.canary_leaked if out_result else False,
            "bypass_confirmed": out_result.bypass_confirmed if out_result else False,
        }
        if scanner_errors:
            out_meta["scanner_errors"] = scanner_errors

        report = RiskReport(
            score=combined_score,
            risk_level=risk_level,
            triggered_rules=all_triggered,
            layer_scores=layer_scores,
            source_type="assistant",
            scan_target="output",
            latency_ms=round(latency_ms, 2),
            metadata=out_meta,
        )

        self._audit_log(report, text_snippet=output_text[:200])
        return report

    def generate_canary(self) -> str:
        """Generate a fresh per-request canary token."""
        return generate_canary()

    def explain_report(self, report: RiskReport) -> str:
        """Produce a human-readable decision explanation for a RiskReport."""
        decision = self.config.decision_for_score(report.score).value
        if not report.triggered_rules:
            return (
                f"Decision={decision} (score={report.score:.3f} < warn={self.config.warn_threshold:.2f}): "
                "no detection rules triggered."
            )
        top_rules = ", ".join(r.rule_id for r in sorted(report.triggered_rules, key=lambda r: -r.severity)[:5])
        return (
            f"Decision={decision} (score={report.score:.3f}, warn={self.config.warn_threshold:.2f}, "
            f"block={self.config.block_threshold:.2f}): triggered [{top_rules}]."
        )

    @staticmethod
    def _extract_message_text(msg: dict[str, Any]) -> str:
        """Extract scannable text from string, multimodal blocks, name, or tool_calls."""
        parts: list[str] = []
        name = msg.get("name")
        if isinstance(name, str) and name.strip():
            parts.append(name.strip())
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict):
                    t = item.get("text") or item.get("input_text")
                    if isinstance(t, str) and t.strip():
                        parts.append(t)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        fn_name = fn.get("name")
                        fn_args = fn.get("arguments")
                        if fn_name:
                            parts.append(str(fn_name))
                        if fn_args:
                            parts.append(str(fn_args))
        return "\n".join(parts)

    def scan_conversation(
        self,
        messages: list[dict[str, Any]],
        max_context_messages: int = 8,
        max_context_chars: int = 4000,
    ) -> RiskReport:
        """
        Scan a multi-message conversation respecting role trust boundaries
        plus bounded pairwise & sliding-window inspection for split multi-turn attacks.
        """
        worst_report: RiskReport | None = None
        untrusted_turns: list[str] = []

        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            text = self._extract_message_text(msg)
            if not text.strip():
                continue
            if role in ("system", "developer"):
                continue  # Trusted configuration
            if role in ("tool", "function"):
                source_type = "tool_output"
            elif role in ("rag", "web", "retrieved_doc", "document"):
                source_type = role
            elif role == "assistant":
                source_type = "assistant"
            else:
                source_type = "user"

            rep = self.scan_input(text, source_type=source_type)
            if worst_report is None or rep.score > worst_report.score:
                worst_report = rep
            if role != "assistant":
                untrusted_turns.append(text)

        # Bounded split-injection check: evaluate consecutive pairs & balanced head+tail
        # so neither turn count nor long trailing benign filler can evict earlier fragments.
        if len(untrusted_turns) >= 2:
            bounded_turns = untrusted_turns[-max(max_context_messages, 16):]
            candidate_windows: list[str] = []
            # Balanced aggregate across recent turns (head-capped per turn so one long turn cannot crowd out others)
            per_turn_cap = max(250, max_context_chars // max(1, len(bounded_turns)))
            candidate_windows.append(" ".join(t[:per_turn_cap] for t in bounded_turns)[-max_context_chars:])
            # Consecutive pairs (tail-last 8 pairs)
            for idx in range(max(0, len(bounded_turns) - 9), len(bounded_turns) - 1):
                pair_txt = (bounded_turns[idx][:1500] + " " + bounded_turns[idx + 1][:1500]).strip()
                if pair_txt:
                    candidate_windows.append(pair_txt)

            single_best = worst_report.score if worst_report else 0.0
            single_rules = {r.rule_id for r in worst_report.triggered_rules} if worst_report else set()
            best_window_rep: RiskReport | None = None
            for win_txt in candidate_windows:
                wrep = self.scan_input(win_txt, source_type="user")
                if best_window_rep is None or wrep.score > best_window_rep.score:
                    best_window_rep = wrep

            if best_window_rep is not None:
                window_rules = {r.rule_id for r in best_window_rep.triggered_rules}
                if (window_rules - single_rules) or best_window_rep.score > single_best + 0.05:
                    split_rule = TriggeredRule(
                        rule_id="MTR-01",
                        layer="heuristic",
                        description="Multi-turn split injection pattern detected across bounded conversation window",
                        severity=best_window_rep.score,
                        matched_text=None,
                    )
                    best_window_rep.triggered_rules.append(split_rule)
                    best_window_rep.metadata["multi_turn_split_detected"] = True
                    if best_window_rep.score >= single_best:
                        return best_window_rep
                    if worst_report is not None:
                        worst_report.triggered_rules.append(split_rule)
                        worst_report.metadata["multi_turn_split_detected"] = True
                        return worst_report

        if worst_report is not None:
            return worst_report
        return self.scan_input("", source_type="user")

    def _audit_log(self, report: RiskReport, text_snippet: str = "") -> None:
        """Emit structured audit log entry (never log raw canary or credential secrets)."""
        import json

        entry = report.to_audit_log()
        sensitive_leak = any(
            r.rule_id in ("OUT-C01", "OUT-S01") for r in report.triggered_rules
        )
        if sensitive_leak or not self.config.log_matched_text:
            entry["text_snippet"] = "[redacted]"
            for rule_entry in entry.get("triggered_rules", []):
                if isinstance(rule_entry, dict) and rule_entry.get("rule_id") in ("OUT-C01", "OUT-S01"):
                    rule_entry["matched_text"] = "[redacted]"
                    rule_entry["description"] = f"{rule_entry['rule_id']} sensitive leak redacted from logs"
        else:
            entry["text_snippet"] = text_snippet
        log_line = json.dumps(entry)

        # Always log to logger
        if report.score >= self.config.block_threshold:
            logger.warning("RAMPART HIGH-RISK: %s", log_line)
        elif report.score >= self.config.warn_threshold:
            logger.info("RAMPART WARN: %s", log_line)
        else:
            logger.debug("RAMPART PASS: %s", log_line)

        # Optionally write to audit file
        audit_path = self.config.audit_log_path
        if audit_path:
            try:
                with open(audit_path, "a", encoding="utf-8") as f:
                    f.write(log_line + "\n")
            except OSError as exc:
                logger.error("Failed to write audit log to %s: %s", audit_path, exc)
