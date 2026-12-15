"""Integration tests for FastAPI gateway endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from eaap.core.config import Settings
from eaap.main import create_app


def _build_client(tmp_path: Path) -> TestClient:
    kb_dir = tmp_path / "kb"
    src_kb = Path(__file__).resolve().parents[2] / "data" / "knowledge_base"
    shutil.copytree(src_kb, kb_dir)
    settings = Settings(
        llm_provider="mock",
        database_url=f"sqlite:///{tmp_path / 'api_test.db'}",
        knowledge_base_dir=kb_dir,
        uploads_dir=tmp_path / "uploads",
        workspace_output_dir=tmp_path / "outputs",
    )
    app = create_app(settings)
    return TestClient(app)


def test_api_end_to_end_hitl_and_conversations(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        # Health check
        health = client.get("/health")
        assert health.status_code == 200
        h_body = health.json()
        assert h_body["status"] == "ok"
        assert "save_report" in h_body["tools_registered"]

        # Tools discovery
        tools_resp = client.get("/api/v1/tools")
        assert tools_resp.status_code == 200
        assert len(tools_resp.json()) >= 6

        # Run workflow with HITL gate
        run_resp = client.post(
            "/api/v1/agent/run",
            json={
                "query": (
                    "Analyze the advantages and disadvantages of implementing an enterprise "
                    "RAG system for a manufacturing company."
                ),
                "conversation_id": "conv-mfg-001",
                "provider": "mock",
                "require_approval": True,
            },
        )
        assert run_resp.status_code == 200
        run_data = run_resp.json()
        exec_id = run_data["execution_id"]
        assert run_data["status"] == "awaiting_approval"

        # Poll execution status
        status_resp = client.get(f"/api/v1/agent/{exec_id}")
        assert status_resp.status_code == 200
        assert status_resp.json()["execution_id"] == exec_id

        # Approve execution
        approve_resp = client.post(
            f"/api/v1/agent/{exec_id}/approve",
            json={"reviewer": "chetan", "reason": "Verified evidence"},
        )
        assert approve_resp.status_code == 200
        approved_data = approve_resp.json()
        assert approved_data["status"] == "completed"
        assert approved_data["execution_result"]["executed"] is True

        # Double approve should conflict (409)
        conflict_resp = client.post(f"/api/v1/agent/{exec_id}/approve")
        assert conflict_resp.status_code == 409

        # Export report as PDF and DOCX
        pdf_resp = client.get(f"/api/v1/agent/{exec_id}/export?format=pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF-")

        docx_resp = client.get(f"/api/v1/agent/{exec_id}/export?format=docx")
        assert docx_resp.status_code == 200
        assert "wordprocessingml.document" in docx_resp.headers["content-type"]
        assert docx_resp.content.startswith(b"PK")

        # Conversation history endpoint
        conv_resp = client.get("/api/v1/conversations/conv-mfg-001")
        assert conv_resp.status_code == 200
        conv_data = conv_resp.json()
        assert len(conv_data["messages"]) == 2
        assert len(conv_data["executions"]) == 1

        # Executions list endpoint
        list_resp = client.get("/api/v1/executions")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) >= 1

        # Knowledge base listing and safe upload
        kb_list = client.get("/api/v1/knowledge")
        assert kb_list.status_code == 200
        assert len(kb_list.json()) >= 3

        upload_ok = client.post(
            "/api/v1/knowledge/upload",
            files={
                "file": (
                    "plant_policy.md",
                    b"# Plant Policy\nZero downtime target.",
                    "text/markdown",
                )
            },
        )
        assert upload_ok.status_code == 200
        assert upload_ok.json()["filename"] == "plant_policy.md"
        assert (tmp_path / "uploads" / "plant_policy.md").exists()
        assert not (tmp_path / "kb" / "plant_policy.md").exists()

        from eaap.core.export import markdown_to_docx_bytes, markdown_to_pdf_bytes

        pdf_upload = client.post(
            "/api/v1/knowledge/upload",
            files={
                "file": (
                    "chetan_resume.pdf",
                    markdown_to_pdf_bytes(
                        "# Chetan Sharma\n\nBuilt FleetPulse Nexus predictive maintenance agents."
                    ),
                    "application/pdf",
                )
            },
        )
        assert pdf_upload.status_code == 200
        assert pdf_upload.json()["extension"] == ".pdf"

        docx_upload = client.post(
            "/api/v1/knowledge/upload",
            files={
                "file": (
                    "portfolio_notes.docx",
                    markdown_to_docx_bytes(
                        "# Portfolio\n\nSherlook AI 2.0 procurement intelligence."
                    ),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert docx_upload.status_code == 200
        assert docx_upload.json()["extension"] == ".docx"

        # Query uploaded PDF/DOCX via workflow
        uploaded_run = client.post(
            "/api/v1/agent/run",
            json={
                "query": (
                    "Summarize FleetPulse Nexus and Sherlook from my uploaded resume and portfolio."
                ),
                "require_approval": False,
            },
        )
        assert uploaded_run.status_code == 200
        ev_sources = [r["source"] for r in uploaded_run.json()["research_results"]]
        assert "document_search" in ev_sources

        upload_bad_ext = client.post(
            "/api/v1/knowledge/upload",
            files={"file": ("evil.sh", b"echo pwned", "text/plain")},
        )
        assert upload_bad_ext.status_code == 400


def test_api_reject_flow_and_error_codes(tmp_path: Path) -> None:
    with _build_client(tmp_path) as client:
        # Missing execution -> 404
        assert client.get("/api/v1/agent/exec-does-not-exist").status_code == 404

        # Invalid short query -> 422
        assert client.post("/api/v1/agent/run", json={"query": "hi"}).status_code == 422

        # Run without approval requirement -> completes immediately
        direct = client.post(
            "/api/v1/agent/run",
            json={
                "query": "Summarize manufacturing RAG ROI metrics.",
                "require_approval": False,
            },
        )
        assert direct.status_code == 200
        assert direct.json()["status"] == "completed"

        # Run with approval and reject
        paused = client.post(
            "/api/v1/agent/run",
            json={"query": "Evaluate manufacturing RAG security risks.", "require_approval": True},
        )
        exec_id = paused.json()["execution_id"]
        rejected = client.post(
            f"/api/v1/agent/{exec_id}/reject",
            json={"reviewer": "sec-lead", "reason": "No file output needed"},
        )
        assert rejected.status_code == 200
        assert rejected.json()["status"] == "rejected"
        assert rejected.json()["execution_result"]["executed"] is False


def test_api_sse_streaming_run_and_approve(tmp_path: Path) -> None:
    import json as json_mod

    with _build_client(tmp_path) as client:
        events: list[dict] = []
        with client.stream(
            "POST",
            "/api/v1/agent/run/stream",
            json={
                "query": "Analyze manufacturing RAG pros and cons.",
                "require_approval": True,
            },
        ) as resp:
            assert resp.status_code == 200
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    events.append(json_mod.loads(line[5:].strip()))

        assert events[0]["type"] == "stage_started"
        assert events[0]["agent"] == "planner"
        completed_agents = [e["agent"] for e in events if e["type"] == "stage_completed"]
        assert completed_agents == ["planner", "researcher", "analyst"]
        final_ev = [e for e in events if e["type"] == "complete"][0]
        exec_id = final_ev["execution"]["execution_id"]
        assert final_ev["execution"]["status"] == "awaiting_approval"

        resume_events: list[dict] = []
        with client.stream(
            "POST",
            f"/api/v1/agent/{exec_id}/approve/stream",
            json={"reviewer": "chetan", "reason": "Approved"},
        ) as resp2:
            assert resp2.status_code == 200
            for line in resp2.iter_lines():
                if line.startswith("data:"):
                    resume_events.append(json_mod.loads(line[5:].strip()))

        resume_agents = [e["agent"] for e in resume_events if e["type"] == "stage_completed"]
        assert "executor" in resume_agents
        assert "reviewer" in resume_agents
        assert "finalizer" in resume_agents
        assert resume_events[-1]["execution"]["status"] == "completed"
