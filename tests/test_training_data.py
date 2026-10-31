"""Check synthetic supervision and split integrity before training."""

import json
from pathlib import Path

from document_reviewer.schemas import AnalysisReport, ReviewResult

DATA = Path(__file__).resolve().parents[1] / "training" / "data"


def test_mock_dataset_split_and_supervision():
    splits = {
        split: [
            json.loads(line) for line in (DATA / f"mock_{split}.jsonl").read_text().splitlines()
        ]
        for split in ("train", "eval")
    }
    assert len(splits["train"]) == 48
    assert len(splits["eval"]) == 12
    assert not ({r["project"] for r in splits["train"]} & {r["project"] for r in splits["eval"]})
    assert not ({r["input"] for r in splits["train"]} & {r["input"] for r in splits["eval"]})
    for rows in splits.values():
        for row in rows:
            assert row["synthetic"] is True
            if row["instruction"].startswith("Analyze"):
                report = AnalysisReport.model_validate_json(row["output"])
                original = row["input"].split("Reference context:")[0]
                for issue in report.issues:
                    assert issue.evidence in original
            elif row["instruction"].startswith("Review"):
                report = ReviewResult.model_validate_json(row["output"])
                revised = row["input"].split("Revised document:\n")[1]
                assert report.approved == (not report.remaining_issues)
                for issue in report.remaining_issues:
                    assert issue.evidence in revised
            else:
                assert not row["output"].startswith("```")
                if "None provided." in row["input"]:
                    assert "TODO:" in row["output"]
                    assert "pip install" not in row["output"]
