"""Explicit tool permission policy supporting narrowing and call-budget enforcement."""

from collections.abc import Sequence
from dataclasses import dataclass

from app.services.llm_client import ToolDefinition


class ToolPermissionError(Exception):
    """Raised when a tool call is denied by permission policy or exceeds the run call budget."""


@dataclass(frozen=True)
class ToolPermissionPolicy:
    """Least-privilege permission boundary for InvestigationAgent tool execution."""

    allowed_tools: frozenset[str] | None = None
    max_tool_calls_per_run: int = 12

    def narrow(self, requested_allowed_tools: Sequence[str] | None) -> "ToolPermissionPolicy":
        """Intersect server policy with a caller subset (can only narrow, never widen)."""
        if requested_allowed_tools is None:
            return self

        requested = frozenset(
            name.strip() for name in requested_allowed_tools if isinstance(name, str) and name.strip()
        )
        if self.allowed_tools is None:
            effective = requested
        else:
            effective = self.allowed_tools.intersection(requested)

        return ToolPermissionPolicy(
            allowed_tools=effective,
            max_tool_calls_per_run=self.max_tool_calls_per_run,
        )

    def check_tool_allowed(self, tool_name: str, *, calls_so_far: int = 0) -> None:
        """Validate tool allowlist membership and run-level call budget."""
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            raise ToolPermissionError(
                f"Tool '{tool_name}' is not permitted by the active tool permission policy."
            )
        if calls_so_far >= self.max_tool_calls_per_run:
            raise ToolPermissionError(
                f"Tool call budget exceeded (max_tool_calls_per_run={self.max_tool_calls_per_run})."
            )

    def filter_definitions(self, definitions: Sequence[ToolDefinition]) -> list[ToolDefinition]:
        """Expose only tools permitted by this policy."""
        if self.allowed_tools is None:
            return list(definitions)
        return [defn for defn in definitions if defn.name in self.allowed_tools]
