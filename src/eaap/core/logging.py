"""Structured JSON logging with correlation IDs and automatic secret redaction."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from eaap.core.security import redact_sensitive_text

request_id_ctx: ContextVar[str | None] = ContextVar("eaap_request_id", default=None)
execution_id_ctx: ContextVar[str | None] = ContextVar("eaap_execution_id", default=None)


class SecretRedactingFilter(logging.Filter):
    """Ensure API keys and bearer tokens never appear in log output."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: redact_sensitive_text(str(v)) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    redact_sensitive_text(str(a)) if isinstance(a, str) else a for a in record.args
                )
        return True


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }
        req_id = getattr(record, "request_id", None) or request_id_ctx.get()
        exec_id = getattr(record, "execution_id", None) or execution_id_ctx.get()
        if req_id:
            payload["request_id"] = req_id
        if exec_id:
            payload["execution_id"] = exec_id

        for field in ("agent", "duration_ms", "event", "provider", "status"):
            val = getattr(record, field, None)
            if val is not None:
                payload[field] = val

        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root and `eaap` loggers with structured JSON formatting."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    eaap_logger = logging.getLogger("eaap")
    eaap_logger.setLevel(numeric_level)
    eaap_logger.propagate = False

    if not eaap_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        handler.addFilter(SecretRedactingFilter())
        eaap_logger.addHandler(handler)
    else:
        for existing_handler in eaap_logger.handlers:
            existing_handler.setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `eaap` hierarchy."""
    return logging.getLogger(name if name.startswith("eaap") else f"eaap.{name}")
