"""Model-independent supervision checks and explicit, fixture-based output scoring."""

import json
from pathlib import Path

from document_reviewer.schemas import AnalysisReport, ReviewResult
from document_reviewer.validation import contains_quote, repeated_document, validate_evidence
from document_reviewer.validation import parse_structured as parse_response


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def parse_structured(task, text):
    """Score raw output strictly: fences, omitted keys and malformed issues are failures."""
    schema = AnalysisReport if task == "analyze" else ReviewResult
    return parse_response(schema, text)


def validate_splits(splits):
    """Fail before training if labels, provenance, or split boundaries are invalid."""
    seen_projects, seen_inputs, seen_ids = set(), set(), set()
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty split: {split}")
        projects = {r["project"] for r in rows}
        inputs = {r["input"] for r in rows}
        if projects & seen_projects or inputs & seen_inputs:
            raise ValueError(f"Dataset leakage in {split}")
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError("Duplicate example identifier")
            seen_ids.add(row["id"])
            if not all(
                isinstance(row[k], str) and row[k].strip()
                for k in ("instruction", "input", "output")
            ):
                raise ValueError("Empty instruction/input/output")
            if row["task"] in {"analyze", "review"}:
                parsed = parse_structured(row["task"], row["output"])
                validate_evidence(
                    parsed, row["original"] if row["task"] == "analyze" else row["revised"]
                )
                if row["task"] == "review" and parsed.approved == bool(parsed.remaining_issues):
                    raise ValueError("Approval contradicts remaining issues")
            else:
                if not all(f in row["output"] for f in row["required_facts"]):
                    raise ValueError("Gold rewrite omits required facts")
                if any(f in row["output"] for f in row["forbidden_facts"]):
                    raise ValueError("Gold rewrite includes a forbidden fact")
            if not row["synthetic"]:
                raise ValueError("This dataset must label synthetic provenance")
        seen_projects |= projects
        seen_inputs |= inputs


def score_output(row, text, *, truncated=False, error=None):
    task = row["task"]
    result = {
        "task": task,
        "truncated": truncated,
        "error": error,
        "schema_valid": None,
        "evidence_valid": None,
        "evidence_count": 0,
        "grounded_evidence_count": 0,
        "decision_correct": None,
        "false_approval": False,
        "required_total": 0,
        "required_present": 0,
        "forbidden_present": False,
        "repeated": repeated_document(text),
        "passed": False,
    }
    if task in {"analyze", "review"}:
        try:
            parsed = parse_structured(task, text)
            result["schema_valid"] = True
            issues = parsed.issues if task == "analyze" else parsed.remaining_issues
            source = row["original"] if task == "analyze" else row["revised"]
            result["evidence_count"] = len(issues)
            result["grounded_evidence_count"] = sum(
                contains_quote(source, i.evidence) for i in issues
            )
            result["evidence_valid"] = result["evidence_count"] == result["grounded_evidence_count"]
            expected = parse_structured(task, row["output"])
            result["decision_correct"] = (
                bool(parsed.issues) == bool(expected.issues)
                if task == "analyze"
                else parsed.approved == expected.approved
                and not (parsed.approved and parsed.remaining_issues)
            )
            result["false_approval"] = (
                task == "review" and not expected.approved and parsed.approved
            )
            result["passed"] = result["evidence_valid"] and result["decision_correct"]
        except (ValueError, TypeError, KeyError) as exc:
            result.update(
                schema_valid=False,
                evidence_valid=False,
                decision_correct=False,
                parse_error=str(exc),
            )
    else:
        result["required_total"] = len(row["required_facts"])
        result["required_present"] = sum(f in text for f in row["required_facts"])
        result["forbidden_present"] = any(f in text for f in row["forbidden_facts"])
        result["passed"] = (
            bool(text.strip())
            and not text.strip().startswith("```")
            and result["required_total"] == result["required_present"]
            and not result["forbidden_present"]
        )
    result["passed"] = bool(
        result["passed"] and not truncated and not error and not result["repeated"]
    )
    return result


def aggregate(rows, outputs):
    by_id = {r["id"]: r for r in rows}
    if len(outputs) != len(rows) or {o["id"] for o in outputs} != set(by_id):
        raise ValueError("Every expected example must have exactly one scored output")
    scores = [o["score"] for o in outputs]
    structured = [s for s in scores if s["task"] != "rewrite"]
    review = [s for s in scores if s["task"] == "review"]
    negative = [
        o
        for o in outputs
        if by_id[o["id"]]["task"] == "review"
        and not json.loads(by_id[o["id"]]["output"])["approved"]
    ]
    ratio = lambda numerator, denominator: numerator / denominator if denominator else None
    required = sum(s["required_total"] for s in scores)
    evidence = sum(s["evidence_count"] for s in scores)
    analysis = [s for s in scores if s["task"] == "analyze"]
    return {
        "examples": len(scores),
        "schema_valid_rate": ratio(
            sum(s["schema_valid"] is True for s in structured), len(structured)
        ),
        "grounded_structured_rate": ratio(
            sum(s["evidence_valid"] is True for s in structured), len(structured)
        ),
        "evidence_quote_precision": ratio(
            sum(s["grounded_evidence_count"] for s in scores), evidence
        ),
        "evidence_quotes": evidence,
        "analysis_gap_accuracy": ratio(
            sum(s["decision_correct"] is True for s in analysis), len(analysis)
        ),
        "review_decision_accuracy": ratio(
            sum(s["decision_correct"] is True for s in review), len(review)
        ),
        "false_approval_rate": ratio(
            sum(o["score"]["false_approval"] for o in negative), len(negative)
        ),
        "negative_review_failure_rate": ratio(
            sum(not o["score"]["passed"] for o in negative), len(negative)
        ),
        "required_fact_coverage": ratio(sum(s["required_present"] for s in scores), required),
        "repeated_outputs": sum(s["repeated"] for s in scores),
        "truncated_outputs": sum(s["truncated"] for s in scores),
        "errors": sum(bool(s["error"]) for s in scores),
        "passed_examples": sum(s["passed"] for s in scores),
        "integration_candidate": bool(structured)
        and all(s["schema_valid"] and s["evidence_valid"] and s["passed"] for s in structured),
    }
