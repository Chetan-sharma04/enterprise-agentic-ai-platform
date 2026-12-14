"""Security guardrails: input validation, path confinement, and secret/error sanitization."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{12,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;\"']+"),
)

_ALLOWED_OUTPUT_EXTENSIONS = {".md", ".json", ".txt"}


class PermissionLevel(StrEnum):
    """Tool execution privilege tiers enforced by the security policy."""

    READ_ONLY = "read_only"
    COMPUTE = "compute"
    WRITE_RESTRICTED = "write_restricted"


class SecurityViolationError(ValueError):
    """Raised when an input, path, or tool request violates platform security policy."""


def validate_user_query(query: str) -> str:
    """Validate and normalize a user prompt before entering the agent graph."""
    cleaned = query.strip()
    if "\x00" in cleaned:
        raise SecurityViolationError("User query contains invalid null bytes.")
    if len(cleaned) < 3:
        raise SecurityViolationError("User query must be at least 3 characters long.")
    if len(cleaned) > 4000:
        raise SecurityViolationError("User query exceeds maximum allowed length (4000 chars).")
    return cleaned


def redact_sensitive_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, bearer tokens, and explicit secret strings from text."""
    sanitized = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = _SECRET_PATTERNS[0].sub("[REDACTED_KEY]", sanitized)
    sanitized = _SECRET_PATTERNS[1].sub(r"\1[REDACTED_TOKEN]", sanitized)
    sanitized = _SECRET_PATTERNS[2].sub(r"\1[REDACTED]", sanitized)
    return sanitized


def sanitize_error(exc: Exception | str, extra_secrets: Sequence[str] = ()) -> str:
    """Convert internal exceptions into concise, secret-free error messages."""
    raw = str(exc) if isinstance(exc, Exception) else exc
    redacted = redact_sensitive_text(raw, extra_secrets=extra_secrets)
    # Strip overly specific home directory prefixes if present
    redacted = re.sub(r"/(Users|home)/[^/\s]+", "/~", redacted)
    return redacted[:500]


def resolve_safe_output_path(
    base_dir: Path,
    filename: str,
    *,
    allowed_extensions: set[str] | None = None,
) -> Path:
    """Confine file writes strictly to `base_dir` with allowlisted extensions."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise SecurityViolationError(
            "Output filename must be a plain filename without path separators or traversal."
        )
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename).strip("._")
    if not safe_name:
        raise SecurityViolationError("Output filename is empty after sanitization.")

    allowed = allowed_extensions or _ALLOWED_OUTPUT_EXTENSIONS
    suffix = Path(safe_name).suffix.lower()
    if suffix not in allowed:
        raise SecurityViolationError(
            f"Unsupported output extension '{suffix}'. Allowed: {sorted(allowed)}"
        )

    base_resolved = base_dir.resolve()
    base_resolved.mkdir(parents=True, exist_ok=True)
    target = (base_resolved / safe_name).resolve()
    if target.parent != base_resolved:
        raise SecurityViolationError("Resolved output path escapes the allowed workspace.")
    return target
