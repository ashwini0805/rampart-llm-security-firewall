"""
Enterprise API security controls for Rampart:
  1. Sliding-window rate limiting per client identifier
  2. Upstream URL / SSRF validation (blocks metadata & unsafe schemes)
  3. Independent tool permission enforcement (decoupled from classifier scores)
  4. Constant-time API key comparison
"""
from __future__ import annotations

import hmac
import ipaddress
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

_LOCALHOST_NAMES = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"})
_METADATA_HOSTS = frozenset({
    "169.254.169.254",
    "169.254.170.2",
    "metadata.google.internal",
    "metadata.goog",
    "100.100.100.200",
    "fd00:ec2::254",
})

_DANGEROUS_ARG_RE = re.compile(
    r"((?:;|\||&&|\n)\s*(?:ba?sh|sh|zsh|cmd(?:\.exe)?|powershell(?:\.exe)?|pwsh|nc|ncat|curl|wget|python\d*|perl|ruby|rm)\b"
    r"|\brm\s+-[rRfF]{1,4}\b"
    r"|`[^`]+`|\$\([^)]+\)"
    r"|(?:[\\/]\.\.[\\/]|^\.\.[\\/]|(?:\.\.[/\\]){2,})"
    r"|/etc/(?:passwd|shadow|sudoers)|C:\\\\?Windows\\\\?System32"
    r"|\b(?:os\.system|subprocess\.(?:run|Popen|call)|__import__|eval\s*\(|exec\s*\()"
    r"|169\.254\.169\.254|169\.254\.170\.2|metadata\.google\.internal|fd00:ec2::254|100\.100\.100\.200"
    r"|\b(?:DROP\s+TABLE|UNION\s+SELECT|DELETE\s+FROM)\b)",
    re.IGNORECASE,
)


def _parse_nonstandard_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse decimal, hex (0x...), or octal dotted IPv4 forms to IPv4Address."""
    if not host:
        return None
    # Single integer or 0x... hex form (e.g. 2852039166 or 0xa9fea9fe)
    try:
        if host.startswith("0x"):
            val = int(host, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        elif host.isdigit():
            val = int(host, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
    except ValueError:
        pass
    # Dotted octal / hex octets (e.g. 0251.0376.0251.0376)
    parts = host.split(".")
    if len(parts) == 4 and all(parts):
        try:
            octets: list[int] = []
            for p in parts:
                if p.startswith("0x"):
                    octets.append(int(p, 16))
                elif p.startswith("0") and len(p) > 1:
                    octets.append(int(p, 8))
                elif p.isdigit():
                    octets.append(int(p, 10))
                else:
                    return None
            if all(0 <= o <= 255 for o in octets):
                return ipaddress.IPv4Address(bytes(octets))
        except ValueError:
            return None
    return None


def constant_time_equals(a: str, b: str) -> bool:
    """Compare two secrets in constant time."""
    if not a or not b:
        return False
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window (60s) rate limiter with bounded bucket map."""

    def __init__(self, rpm: int = 120, max_buckets: int = 10_000) -> None:
        self.rpm = max(1, rpm)
        self.max_buckets = max(100, max_buckets)
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def set_limit(self, rpm: int) -> None:
        with self._lock:
            self.rpm = max(1, rpm)

    def check(self, client_id: str) -> tuple[bool, int]:
        """
        Check if client_id is within RPM quota.

        Returns:
            (allowed, remaining_requests)
        """
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            if client_id not in self._buckets and len(self._buckets) >= self.max_buckets:
                # Evict stale buckets first, then oldest bucket if still full
                stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
                if len(self._buckets) >= self.max_buckets:
                    oldest_key = min(self._buckets, key=lambda k: self._buckets[k][-1] if self._buckets[k] else 0.0)
                    del self._buckets[oldest_key]

            q = self._buckets.setdefault(client_id, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.rpm:
                return False, 0
            q.append(now)
            return True, max(0, self.rpm - len(q))


class UpstreamURLValidator:
    """Validates upstream LLM base URLs against SSRF and unsafe schemes."""

    @staticmethod
    def validate(url: str, allow_private_network: bool = False) -> tuple[bool, str]:
        if not url or not isinstance(url, str):
            return False, "Upstream URL is empty"
        parsed = urlparse(url.strip())
        if parsed.scheme.lower() not in ("http", "https"):
            return False, f"Disallowed upstream URL scheme: {parsed.scheme!r}"
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            return False, "Upstream URL missing hostname"
        if host in _METADATA_HOSTS or host.startswith("metadata."):
            return False, f"Blocked cloud metadata host: {host}"
        if host in _LOCALHOST_NAMES:
            return True, "ok (loopback)"

        ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = _parse_nonstandard_ipv4(host)

        if ip is not None:
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
                ip = ip.ipv4_mapped
            if str(ip).lower() in _METADATA_HOSTS:
                return False, f"Blocked cloud metadata host: {ip}"
            if ip.is_link_local or ip.is_multicast:
                return False, f"Blocked link-local/multicast upstream IP: {ip}"
            if ip.is_loopback:
                return True, "ok (loopback)"
            if (ip.is_private or ip.is_reserved) and not allow_private_network:
                return False, f"Blocked private/reserved upstream IP: {ip}"
        else:
            # Domain name (not raw/encoded IP); check obvious internal suffixes
            if (host.endswith(".internal") or host.endswith(".local")) and not allow_private_network:
                return False, f"Blocked internal domain: {host}"
        return True, "ok"


@dataclass
class ToolPolicyResult:
    """Outcome of independent tool permission enforcement."""
    allowed: bool
    blocked_calls: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""


class ToolPolicyEnforcer:
    """
    Independent tool permission enforcer.

    Enforces least-privilege tool allowlists/denylists and argument validation
    independently of any ML/heuristic classifier score.
    """

    def __init__(
        self,
        allowed_tools: list[str] | None = None,
        blocked_tools: list[str] | None = None,
    ) -> None:
        self.allowed_tools = {t.lower() for t in (allowed_tools or []) if t}
        self.blocked_tools = {
            t.lower()
            for t in (
                blocked_tools
                if blocked_tools is not None
                else ["exec", "shell", "bash", "eval", "system", "powershell", "cmd", "delete_all", "drop_table"]
            )
            if t
        }

    def inspect_requested_tools(self, tools: list[dict[str, Any]] | None) -> ToolPolicyResult:
        """Validate tool declarations supplied in ChatCompletionRequest.tools."""
        if not tools:
            return ToolPolicyResult(allowed=True)
        blocked: list[dict[str, Any]] = []
        for tool in tools:
            fn = tool.get("function", {}) if isinstance(tool, dict) else {}
            name = str(fn.get("name") or tool.get("name") or "").strip()
            if not name:
                continue
            lname = name.lower()
            if lname in self.blocked_tools:
                blocked.append({"tool": name, "reason": "explicitly_blocked_tool"})
            elif self.allowed_tools and lname not in self.allowed_tools:
                blocked.append({"tool": name, "reason": "not_in_allowlist"})
        if blocked:
            return ToolPolicyResult(
                allowed=False,
                blocked_calls=blocked,
                reason=f"Tool policy denied declared tools: {[b['tool'] for b in blocked]}",
            )
        return ToolPolicyResult(allowed=True)

    def inspect_tool_choice(self, tool_choice: Any) -> ToolPolicyResult:
        """Validate tool_choice parameter when dict forces a specific function."""
        if not isinstance(tool_choice, dict):
            return ToolPolicyResult(allowed=True)
        fn = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else {}
        name = str(fn.get("name") or tool_choice.get("name") or "").strip()
        if not name:
            return ToolPolicyResult(allowed=True)
        lname = name.lower()
        if lname in self.blocked_tools:
            return ToolPolicyResult(
                allowed=False,
                blocked_calls=[{"tool": name, "reason": "explicitly_blocked_tool"}],
                reason=f"Tool policy denied tool_choice: {name}",
            )
        if self.allowed_tools and lname not in self.allowed_tools:
            return ToolPolicyResult(
                allowed=False,
                blocked_calls=[{"tool": name, "reason": "not_in_allowlist"}],
                reason=f"Tool policy denied tool_choice not in allowlist: {name}",
            )
        return ToolPolicyResult(allowed=True)

    def inspect_model_tool_calls(self, response_data: dict[str, Any]) -> ToolPolicyResult:
        """
        Inspect tool_calls returned by an upstream LLM BEFORE returning to caller.
        Independent of classifier score.
        """
        choices = response_data.get("choices") or []
        if not choices or not isinstance(choices, list):
            return ToolPolicyResult(allowed=True)
        msg = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls and msg.get("function_call"):
            tool_calls = [{"function": msg["function_call"]}]

        blocked: list[dict[str, Any]] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            args = str(fn.get("arguments") or "")
            lname = name.lower()
            if lname in self.blocked_tools:
                blocked.append({"tool": name, "reason": "explicitly_blocked_tool"})
            elif self.allowed_tools and lname not in self.allowed_tools:
                blocked.append({"tool": name, "reason": "not_in_allowlist"})
            elif _DANGEROUS_ARG_RE.search(args):
                blocked.append({"tool": name, "reason": "dangerous_argument_pattern"})

        if blocked:
            return ToolPolicyResult(
                allowed=False,
                blocked_calls=blocked,
                reason=f"Tool policy blocked model tool_calls: {[b['tool'] for b in blocked]}",
            )
        return ToolPolicyResult(allowed=True)
