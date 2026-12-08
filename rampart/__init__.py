"""
Rampart — LLM Prompt Injection Firewall
A self-hostable middleware for detecting and scoring prompt injection attempts.
"""
from __future__ import annotations

__version__ = "0.1.0"


def scan(
    text: str,
    source_type: str = "user",
    config=None,
):
    """
    Convenience function: scan a single string and return a RiskReport.

    Args:
        text: The text to scan.
        source_type: One of "user", "rag", "tool_output", "web". Non-user sources
                     are treated as potentially untrusted for source-separation checks.
        config: Optional FirewallConfig. If None, loads from config.yaml or defaults.

    Returns:
        RiskReport with score, risk_level, triggered_rules, and layer_scores.
    """
    # Lazy import to avoid requiring numpy/torch at module import time
    from rampart.config import FirewallConfig
    from rampart.scoring.pipeline import ScannerPipeline

    if config is None:
        config = FirewallConfig()
    pipeline = ScannerPipeline(config=config)
    return pipeline.scan_input(text, source_type=source_type)

