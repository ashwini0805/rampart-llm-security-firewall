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
                logger.error("Heuristic layer error: %s", exc)

        # ── Embedding layer ────────────────────────────────────────────────────
        if self.config.enable_embedding:
            try:
                e_result = self._get_embedding_scanner().scan(text)
                layer_scores.embedding = e_result.score
                layer_raw["embedding"] = e_result.score
                all_triggered.extend(e_result.triggered)
                logger.debug("Embedding score: %.3f (max_sim=%.3f)", e_result.score, e_result.max_similarity)
            except Exception as exc:
                logger.warning("Embedding layer error (skipping): %s", exc)

        # ── Structural layer ───────────────────────────────────────────────────
        if self.config.enable_structural:
            try:
                s_result = self._get_structural_scanner().scan(text)
                layer_scores.structural = s_result.score
                layer_raw["structural"] = s_result.score
                all_triggered.extend(s_result.triggered)
                logger.debug("Structural score: %.3f", s_result.score)
            except Exception as exc:
                logger.error("Structural layer error: %s", exc)

        # ── Source separation layer ────────────────────────────────────────────
        if self.config.enable_source_separation:
            try:
                ss_result = self._get_source_sep_scanner().scan(text, source_type=source_type)
                layer_scores.source_separation = ss_result.score
                layer_raw["source_separation"] = ss_result.score
                all_triggered.extend(ss_result.triggered)
                logger.debug("Source-sep score: %.3f (source=%s)", ss_result.score, source_type)
            except Exception as exc:
                logger.error("Source-separation layer error: %s", exc)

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

        # High-confidence floor: if any single layer is very confident, don't
        # let weighting dilute it below a meaningful threshold
        max_layer_score = max(layer_raw.values()) if layer_raw else 0.0
        combined_score = max(raw_combined, max_layer_score * 0.65)
        combined_score = round(min(max(combined_score, 0.0), 1.0), 6)

        # ── Determine risk level ───────────────────────────────────────────────
        risk_level = self.config.risk_level_for_score(combined_score)

        latency_ms = (time.perf_counter() - t_start) * 1000

        report = RiskReport(
            score=combined_score,
            risk_level=risk_level,
            triggered_rules=all_triggered,
            layer_scores=layer_scores,
            source_type=source_type,
            scan_target="input",
            latency_ms=round(latency_ms, 2),
            metadata=metadata or {},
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

        if self.config.enable_output_check:
            try:
                out_result = self._get_output_scanner().scan(
                    output_text, extra_canary_tokens=canary_tokens
                )
                layer_scores.output_check = out_result.score
                all_triggered.extend(out_result.triggered)
            except Exception as exc:
                logger.error("Output check error: %s", exc)

        combined_score = layer_scores.output_check
        risk_level = self.config.risk_level_for_score(combined_score)
        latency_ms = (time.perf_counter() - t_start) * 1000

        report = RiskReport(
            score=combined_score,
            risk_level=risk_level,
            triggered_rules=all_triggered,
            layer_scores=layer_scores,
            source_type="assistant",
            scan_target="output",
            latency_ms=round(latency_ms, 2),
            metadata={
                **(metadata or {}),
                "canary_leaked": out_result.canary_leaked if out_result else False,
                "bypass_confirmed": out_result.bypass_confirmed if out_result else False,
            },
        )

        self._audit_log(report, text_snippet=output_text[:200])
        return report

    def generate_canary(self) -> str:
        """Generate a fresh per-request canary token."""
        return generate_canary()

    def _audit_log(self, report: RiskReport, text_snippet: str = "") -> None:
        """Emit structured audit log entry."""
        import json

        entry = report.to_audit_log()
        entry["text_snippet"] = text_snippet if self.config.log_matched_text else "[redacted]"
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
