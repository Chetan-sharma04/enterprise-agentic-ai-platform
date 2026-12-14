"""Unit tests for safe tools, allowlist registry, MCP export, and path confinement."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from eaap.core.config import Settings
from eaap.core.security import PermissionLevel
from eaap.tools.calculator import CalculatorInput, safe_calculate
from eaap.tools.enterprise import build_default_tool_registry
from eaap.tools.registry import ToolDefinition, ToolRegistry


def test_calculator_safe_and_blocks_code_injection() -> None:
    out = safe_calculate(CalculatorInput(expression="(18.0 - 2.5) / 18.0 * 100"))
    assert out.result == pytest.approx(86.111111, rel=1e-4)

    for bad_expr in (
        "__import__('os').system('ls')",
        "open('/etc/passwd').read()",
        "1 / 0",
        "2 ** 999",
    ):
        with pytest.raises(ValueError):
            safe_calculate(CalculatorInput(expression=bad_expr))


@pytest.mark.anyio
async def test_registry_allowlist_approval_and_save_report(tmp_path: Path) -> None:
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "mfg.md").write_text(
        "# Manufacturing RAG\n## Advantages\nReduces SOP lookup downtime.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "outputs"
    settings = Settings(knowledge_base_dir=kb_dir, workspace_output_dir=out_dir)
    registry = build_default_tool_registry(settings)

    # Blocked unregistered tool
    blocked = await registry.invoke("shell_exec", {"cmd": "whoami"})
    assert not blocked.success
    assert "allowlist" in (blocked.error or "").lower()

    # Document search works
    doc_res = await registry.invoke(
        "document_search", {"query": "manufacturing downtime", "top_k": 2}
    )
    assert doc_res.success
    assert doc_res.output is not None and doc_res.output["total_matches"] >= 1

    # save_report blocked without approval
    denied = await registry.invoke(
        "save_report",
        {"filename": "test.md", "content": "# Valid report body text"},
        approved=False,
    )
    assert not denied.success
    assert "approval" in (denied.error or "").lower()

    # save_report blocks path traversal even when approved
    traversal = await registry.invoke(
        "save_report",
        {"filename": "../escape.md", "content": "# Malicious path attempt"},
        approved=True,
    )
    assert not traversal.success

    # save_report succeeds cleanly inside sandboxed output dir when approved
    saved = await registry.invoke(
        "save_report",
        {"filename": "mfg-rag.md", "content": "# Manufacturing RAG Report\nVerified content."},
        approved=True,
    )
    assert saved.success
    assert (out_dir / "mfg-rag.md").exists()

    # MCP descriptors are exported for all tools
    mcp_defs = registry.export_mcp_tools()
    assert len(mcp_defs) == len(registry.list_names())
    assert all("inputSchema" in d and "name" in d for d in mcp_defs)


@pytest.mark.anyio
async def test_registry_enforces_timeout() -> None:
    class EmptyModel(BaseModel):
        value: str = "ok"

    async def slow_tool(_: EmptyModel) -> EmptyModel:
        await asyncio.sleep(0.3)
        return EmptyModel()

    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="slow_op",
            description="Simulates slow call",
            input_schema=EmptyModel,
            output_schema=EmptyModel,
            permission_level=PermissionLevel.READ_ONLY,
            timeout_seconds=0.05,
            handler=slow_tool,
        )
    )
    res = await registry.invoke("slow_op", {})
    assert not res.success
    assert "timeout" in (res.error or "").lower()
