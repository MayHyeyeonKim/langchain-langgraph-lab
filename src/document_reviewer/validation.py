"""Checks that model output must pass before it can be used as a review."""

import json
import re
from collections import Counter

from .schemas import AnalysisReport, ReviewResult


class OutputValidationError(ValueError):
    """A model response was malformed, truncated, or not grounded in its document."""


def contains_quote(document: str, quote: str) -> bool:
    return bool(quote.strip()) and " ".join(quote.split()) in " ".join(document.split())


def validate_evidence(result: AnalysisReport | ReviewResult, document: str) -> None:
    issues = result.issues if isinstance(result, AnalysisReport) else result.remaining_issues
    for issue in issues:
        if not contains_quote(document, issue.evidence):
            raise OutputValidationError(
                f"Evidence must quote the document being evaluated, not the reference: {issue.evidence!r}"
            )


def is_truncated(response) -> bool:
    metadata = getattr(response, "response_metadata", {}) or {}
    return metadata.get("done_reason") in {"length", "max_tokens"} or metadata.get(
        "finish_reason"
    ) in {"length", "max_tokens"}


def repeated_document(text: str) -> bool:
    """Detect repeated titles or substantial paragraphs, not short repeated list items."""
    titles = re.findall(r"^#\s+(.+)$", text, flags=re.MULTILINE)
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return len(titles) != len(set(titles)) or any(
        count > 1 and len(paragraph) >= 100 for paragraph, count in Counter(paragraphs).items()
    )


def parse_structured(schema, text):
    """Require the advertised JSON fields instead of accepting Pydantic defaults."""
    value = json.loads(text)
    keys = (
        {"summary", "issues"}
        if schema is AnalysisReport
        else {"approved", "summary", "remaining_issues"}
    )
    if not isinstance(value, dict) or set(value) != keys:
        raise OutputValidationError("Incorrect top-level JSON fields")
    field = "issues" if schema is AnalysisReport else "remaining_issues"
    if not isinstance(value[field], list):
        raise TypeError("Issues must be a list")
    for item in value[field]:
        if not isinstance(item, dict) or set(item) != {
            "title",
            "severity",
            "evidence",
            "recommendation",
        }:
            raise OutputValidationError("Incorrect issue fields")
    return schema.model_validate_json(text, strict=True)


def required_setup_commands(context: str) -> set[str]:
    """Recognize a narrow explicit install instruction; leave optional/alternate prose to the LLM."""
    commands = set()
    for line in context.splitlines():
        if re.search(r"\b(optional(?:ly)?|either|alternatively|or)\b", line, re.IGNORECASE):
            continue
        if not re.search(r"\bInstall(?: dependencies)? (?:with|using)\b", line, re.IGNORECASE):
            continue
        commands.update(
            re.findall(
                r"\b(?:pip(?:3)? install -r [\w./-]+|uv sync|npm ci|go mod download)\b", line
            )
        )
    return commands if len(commands) == 1 else set()
