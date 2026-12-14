"""Controlled tool registry enforcing schema validation, allowlisting, and timeouts."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from eaap.core.security import PermissionLevel, sanitize_error
from eaap.models.requests import ToolDescriptor

ToolHandler = Callable[[Any], Any | Awaitable[Any]]


class ToolNotAllowedError(KeyError):
    """Raised when an agent attempts to invoke a tool not present in the allowlist."""


class ToolResult(BaseModel):
    """Standardized tool execution envelope returned to agents."""

    tool_name: str
    success: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float = Field(default=0.0, ge=0.0)
    permission_level: str


@dataclass(slots=True)
class ToolDefinition:
    """Typed registration record for a single controlled tool."""

    name: str
    description: str
    input_schema: type[BaseModel]
    output_schema: type[BaseModel]
    permission_level: PermissionLevel
    handler: ToolHandler
    requires_approval: bool = False
    timeout_seconds: float = 10.0

    def to_descriptor(self) -> ToolDescriptor:
        return ToolDescriptor(
            name=self.name,
            description=self.description,
            permission_level=self.permission_level.value,
            requires_approval=self.requires_approval,
            timeout_seconds=self.timeout_seconds,
            input_schema=self.input_schema.model_json_schema(),
            output_schema=self.output_schema.model_json_schema(),
        )

    def to_mcp_tool(self) -> dict[str, Any]:
        """Export tool metadata in Model Context Protocol (MCP) tool schema shape."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema.model_json_schema(),
            "annotations": {
                "readOnlyHint": self.permission_level == PermissionLevel.READ_ONLY,
                "destructiveHint": self.permission_level == PermissionLevel.WRITE_RESTRICTED,
                "requiresApproval": self.requires_approval,
            },
        }


class ToolRegistry:
    """Allowlisted tool registry implementing Layer 5 and Layer 7 execution policies."""

    def __init__(self, default_timeout_seconds: float = 10.0) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self.default_timeout_seconds = default_timeout_seconds

    def register(self, tool: ToolDefinition) -> None:
        """Register or replace an allowlisted tool definition."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition:
        """Return tool definition or raise `ToolNotAllowedError` if not allowlisted."""
        if name not in self._tools:
            raise ToolNotAllowedError(f"Tool '{name}' is not in the allowlisted registry.")
        return self._tools[name]

    def list_names(self) -> list[str]:
        """Return sorted allowlisted tool names."""
        return sorted(self._tools.keys())

    def list_descriptors(self) -> list[ToolDescriptor]:
        """Return typed descriptors for all allowlisted tools."""
        return [self._tools[name].to_descriptor() for name in self.list_names()]

    def export_mcp_tools(self) -> list[dict[str, Any]]:
        """Export registered tools as MCP tool definitions."""
        return [self._tools[name].to_mcp_tool() for name in self.list_names()]

    async def invoke(
        self,
        name: str,
        raw_args: dict[str, Any],
        *,
        approved: bool = False,
    ) -> ToolResult:
        """Validate input, enforce policy & timeout, run tool, and validate output."""
        start = time.perf_counter()
        if name not in self._tools:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' is blocked by the allowlist policy.",
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                permission_level="blocked",
            )

        tool = self._tools[name]
        if tool.requires_approval and not approved:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' requires human approval before execution.",
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                permission_level=tool.permission_level.value,
            )

        try:
            validated_input = tool.input_schema.model_validate(raw_args)
            timeout = tool.timeout_seconds or self.default_timeout_seconds

            async def _run_handler() -> Any:
                result = tool.handler(validated_input)
                if inspect.isawaitable(result):
                    return await result
                return result

            raw_output = await asyncio.wait_for(_run_handler(), timeout=timeout)
            validated_output = tool.output_schema.model_validate(raw_output)
            return ToolResult(
                tool_name=name,
                success=True,
                output=validated_output.model_dump(),
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                permission_level=tool.permission_level.value,
            )
        except TimeoutError:
            return ToolResult(
                tool_name=name,
                success=False,
                error=f"Tool '{name}' exceeded timeout ({tool.timeout_seconds}s).",
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                permission_level=tool.permission_level.value,
            )
        except Exception as exc:
            return ToolResult(
                tool_name=name,
                success=False,
                error=sanitize_error(exc),
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
                permission_level=tool.permission_level.value,
            )
