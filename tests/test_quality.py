import importlib.util
from pathlib import Path

import pytest

from document_reviewer.schemas import AnalysisReport, Issue
from document_reviewer.validation import OutputValidationError, repeated_document, validate_evidence

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("quality", ROOT / "training/quality.py")
quality = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(quality)


def test_v2_labels_and_disjoint_splits():
    splits = {
        name: quality.read_rows(ROOT / f"training/data/v2/{name}.jsonl")
        for name in ("train", "validation", "test")
    }
    quality.validate_splits(splits)
    assert [len(rows) for rows in splits.values()] == [120, 24, 24]
    layouts = [{r["layout"] for r in rows} for rows in splits.values()]
    assert all(not (left & right) for i, left in enumerate(layouts) for right in layouts[i + 1 :])
    for rows in splits.values():
        for row in rows:
            assert quality.score_output(row, row["output"])["passed"]
        for project in {r["project"] for r in rows}:
            pair = {
                r["scenario"]: r
                for r in rows
                if r["project"] == project and "auth" in r["scenario"]
            }
            assert pair["supported_auth"]["revised"] == pair["unsupported_auth"]["revised"]
            assert pair["supported_auth"]["reference"] != pair["unsupported_auth"]["reference"]


def test_split_leakage_is_rejected():
    rows = quality.read_rows(ROOT / "training/data/v2/test.jsonl")
    with pytest.raises(ValueError, match="leakage"):
        quality.validate_splits({"train": rows, "test": rows})


def test_bad_outputs_are_counted_as_failures():
    rows = quality.read_rows(ROOT / "training/data/v2/test.jsonl")
    row = next(r for r in rows if r["scenario"] == "unsupported_auth")
    approved = '{"approved":true,"summary":"Fine","remaining_issues":[]}'
    scores = [
        ("bad", quality.score_output(row, "not JSON")),
        ("approval", quality.score_output(row, approved)),
    ]
    result = quality.aggregate([row], [{"id": row["id"], "score": scores[0][1]}])
    assert result["schema_valid_rate"] == 0
    assert result["review_decision_accuracy"] == 0
    assert result["negative_review_failure_rate"] == 1
    assert not result["integration_candidate"]
    assert scores[1][1]["false_approval"]
    assert not quality.score_output(row, row["output"], truncated=True)["passed"]
    rewrite = next(r for r in rows if r["task"] == "rewrite" and r["scenario"] == "setup")
    assert not quality.score_output(rewrite, rewrite["original"])["passed"]


def test_evidence_comes_from_original_not_reference():
    report = AnalysisReport(
        summary="Gap",
        issues=[
            Issue(title="Gap", severity="medium", evidence="Reference only", recommendation="Fix")
        ],
    )
    with pytest.raises(OutputValidationError, match="Evidence"):
        validate_evidence(report, "Actual document")
    report.issues[0].evidence = "Actual   document"
    validate_evidence(report, "Actual\ndocument")


def test_repetition_detection():
    assert repeated_document("# Demo\n\nText\n\n# Demo\n\nText")
    assert not repeated_document("# Demo\n\n## One\n\nText\n\n## Two\n\nText")


@pytest.mark.parametrize(
    "text",
    [
        '{"summary":"Fine"}',
        '{"summary":"Fine","issues":[{"title":"Gap"}]}',
        '```json\n{"summary":"Fine","issues":[]}\n```',
    ],
)
def test_strict_schema_does_not_supply_missing_fields(text):
    with pytest.raises((ValueError, TypeError)):
        quality.parse_structured("analyze", text)


def test_review_boolean_must_be_a_json_boolean():
    with pytest.raises(ValueError):
        quality.parse_structured(
            "review", '{"summary":"Fine","approved":"true","remaining_issues":[]}'
        )


def test_only_unambiguous_required_setup_is_enforced():
    from document_reviewer.validation import required_setup_commands

    assert required_setup_commands("Install dependencies with `uv sync`.") == {"uv sync"}
    assert not required_setup_commands("Optionally install dependencies with `uv sync`.")
    assert not required_setup_commands("Install with `uv sync` or `npm ci`.")
    assert not required_setup_commands("The reference discusses uv sync.")


def test_missing_generations_cannot_inflate_summary():
    row = quality.read_rows(ROOT / "training/data/v2/test.jsonl")[0]
    with pytest.raises(ValueError, match="Every expected example"):
        quality.aggregate([row], [])
