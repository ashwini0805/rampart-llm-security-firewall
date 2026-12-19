"""
Rampart configuration — loaded from config.yaml, env vars, or inline.

Priority: env vars > YAML file > defaults.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LayerWeights(BaseModel):
    """Configurable weights for each detection layer (should sum to ~1.0)."""

    heuristic: float = Field(0.40, ge=0.0, le=1.0, description="Weight for heuristic/regex layer")
    embedding: float = Field(0.25, ge=0.0, le=1.0, description="Weight for embedding similarity layer")
    structural: float = Field(0.20, ge=0.0, le=1.0, description="Weight for structural/statistical layer")
    source_separation: float = Field(0.15, ge=0.0, le=1.0, description="Weight for source-separation layer")


class FirewallConfig(BaseSettings):
    """
    Top-level Rampart configuration.

    Load order:
      1. Defaults (below)
      2. YAML file at RAMPART_CONFIG_PATH (default: ./config.yaml)
      3. Environment variables (RAMPART_*)
    """
    model_config = SettingsConfigDict(
        env_prefix="RAMPART_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Risk thresholds ──────────────────────────────────────────────────────
    warn_threshold: float = Field(
        0.45,
        ge=0.0, le=1.0,
        description="Score at or above which risk_level = MEDIUM",
    )
    block_threshold: float = Field(
        0.75,
        ge=0.0, le=1.0,
        description="Score at or above which risk_level = HIGH",
    )

    # ── Layer toggles ────────────────────────────────────────────────────────
    enable_heuristic: bool = Field(True, description="Enable heuristic/regex layer")
    enable_embedding: bool = Field(True, description="Enable embedding similarity layer")
    enable_structural: bool = Field(True, description="Enable structural/statistical layer")
    enable_source_separation: bool = Field(True, description="Enable source-separation layer")
    enable_output_check: bool = Field(True, description="Enable output-side check layer")

    # ── Layer weights ────────────────────────────────────────────────────────
    weights: LayerWeights = Field(default_factory=LayerWeights)

    # ── Embedding model ──────────────────────────────────────────────────────
    embedding_model: str = Field(
        "all-MiniLM-L6-v2",
        description="sentence-transformers model name (local, no API key needed)",
    )
    embedding_threshold: float = Field(
        0.55,
        ge=0.0, le=1.0,
        description="Cosine similarity above which embedding layer fires",
    )

    # ── Output check ─────────────────────────────────────────────────────────
    canary_tokens: list[str] = Field(
        default_factory=list,
        description="Secret strings to inject into system prompt; checked in output",
    )
    auto_canary: bool = Field(
        False,
        description="Auto-generate a random canary per request if none configured",
    )

    # ── Proxy settings ───────────────────────────────────────────────────────
    upstream_api_base: str = Field(
        "https://api.openai.com/v1",
        description="Base URL of the upstream LLM API (OpenAI-compatible)",
    )
    upstream_api_key: str = Field(
        "",
        description="API key for the upstream LLM API (set via env: RAMPART_UPSTREAM_API_KEY or OPENAI_API_KEY)",
    )
    proxy_host: str = Field("0.0.0.0", description="Host to bind the proxy server")
    proxy_port: int = Field(8080, description="Port for the proxy server")
    upstream_timeout: float = Field(
        120.0,
        gt=0.0,
        description="HTTP timeout in seconds for upstream LLM requests",
    )
    proxy_api_key: str = Field(
        "",
        description="Optional API key required by clients calling the Rampart proxy",
    )
    dashboard_api_key: str = Field(
        "",
        description="Optional API key protecting /dashboard/* read endpoints",
    )
    admin_api_key: str = Field(
        "",
        description="Admin API key required for runtime config changes (PUT /dashboard/config)",
    )
    rate_limit_rpm: int = Field(
        120,
        ge=1,
        description="Maximum requests per minute per client identifier",
    )
    max_request_bytes: int = Field(
        1_048_576,
        ge=1024,
        description="Maximum HTTP request body size in bytes (default 1 MB)",
    )
    allow_private_network_upstreams: bool = Field(
        False,
        description="Allow forwarding to RFC1918/private network IPs (loopback localhost still allowed for Ollama/LM Studio)",
    )
    cors_allowed_origins: list[str] = Field(
        default_factory=list,
        description="Explicit allowed CORS origins; empty restricts CORS to loopback localhost/127.0.0.1",
    )
    fail_closed_on_scanner_error: bool = Field(
        True,
        description="Apply conservative block-level penalty if an enabled critical scanner raises unexpectedly",
    )
    output_enforcement: str = Field(
        "flag",
        description="Output enforcement strategy: 'flag' (headers), 'redact' (mask leaked text), or 'block' (502)",
    )
    stream_buffer_before_delivery: bool = Field(
        False,
        description="If true, buffer streamed SSE chunks and inspect before delivering to client",
    )
    db_path: str = Field(
        "rampart_audit.db",
        description="SQLite database path for persistent security events and dashboard analytics",
    )
    allowed_tools: list[str] = Field(
        default_factory=list,
        description="Optional explicit allowlist of permitted tool names (empty = allow non-blocked tools)",
    )
    blocked_tools: list[str] = Field(
        default_factory=lambda: [
            "exec", "shell", "bash", "eval", "system",
            "powershell", "cmd", "delete_all", "drop_table",
        ],
        description="Tools explicitly denied by independent tool permission enforcement",
    )

    # ── Audit logging ────────────────────────────────────────────────────────
    audit_log_path: str | None = Field(
        None,
        description="Path to write JSON-lines audit log. None = log to stderr only.",
    )
    log_matched_text: bool = Field(
        True,
        description="Include the matched snippet in triggered_rules (disable for PII concerns)",
    )

    # ── Custom rules ─────────────────────────────────────────────────────────
    extra_heuristic_rules: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Additional regex rules in format: [{id, pattern, weight, description}]",
    )

    @field_validator("block_threshold")
    @classmethod
    def block_above_warn(cls, v: float, info: Any) -> float:
        warn = info.data.get("warn_threshold", 0.45)
        if v < warn:
            raise ValueError(f"block_threshold ({v}) must be >= warn_threshold ({warn})")
        return v

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FirewallConfig":
        """
        Load config from a YAML file, then let env vars override.
        Priority: env vars > YAML > defaults  (as documented).
        """
        path = Path(path)
        if not path.exists():
            return cls()  # pydantic-settings will apply env vars
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        # Flatten weights if nested
        if "weights" in data and isinstance(data["weights"], dict):
            data["weights"] = LayerWeights(**data["weights"])
        # Build instance: YAML values become defaults, then pydantic-settings
        # applies env vars on top via _settings_build_values.
        # We do this by setting env-var values AFTER construction for any RAMPART_* overrides.
        instance = cls(**data)
        # Re-apply env vars that pydantic-settings would have read (they win over YAML)
        env_overrides: dict = {}
        prefix = "RAMPART_"
        bool_fields = {
            "enable_heuristic", "enable_embedding", "enable_structural",
            "enable_source_separation", "enable_output_check", "auto_canary",
            "log_matched_text", "allow_private_network_upstreams",
            "stream_buffer_before_delivery",
        }
        float_fields = {
            "warn_threshold", "block_threshold", "embedding_threshold", "upstream_timeout",
        }
        int_fields = {"proxy_port", "rate_limit_rpm", "max_request_bytes"}
        str_fields = {
            "embedding_model", "upstream_api_base", "upstream_api_key",
            "proxy_host", "audit_log_path", "proxy_api_key",
            "dashboard_api_key", "admin_api_key", "output_enforcement", "db_path",
        }
        for env_key, env_val in os.environ.items():
            if not env_key.upper().startswith(prefix):
                continue
            field_name = env_key[len(prefix):].lower()
            if field_name in bool_fields:
                env_overrides[field_name] = env_val.lower() not in ("0", "false", "no", "off")
            elif field_name in float_fields:
                try:
                    env_overrides[field_name] = float(env_val)
                except ValueError:
                    pass
            elif field_name in int_fields:
                try:
                    env_overrides[field_name] = int(env_val)
                except ValueError:
                    pass
            elif field_name in str_fields:
                env_overrides[field_name] = env_val
        if env_overrides:
            return instance.model_copy(update=env_overrides)
        return instance

    @classmethod
    def auto_load(cls) -> "FirewallConfig":
        """Load from RAMPART_CONFIG_PATH env var, falling back to ./config.yaml, then defaults."""
        config_path = os.environ.get("RAMPART_CONFIG_PATH", "config.yaml")
        return cls.from_yaml(config_path)

    def risk_level_for_score(self, score: float) -> str:
        """Map a combined score to a risk level string."""
        from rampart.models import RiskLevel
        if score >= self.block_threshold:
            return RiskLevel.HIGH
        if score >= self.warn_threshold:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def decision_for_score(self, score: float):
        """Map a combined score to Decision (ALLOW / WARN / BLOCK)."""
        from rampart.models import Decision
        if score >= self.block_threshold:
            return Decision.BLOCK
        if score >= self.warn_threshold:
            return Decision.WARN
        return Decision.ALLOW
