from types import SimpleNamespace

import pytest

from document_reviewer.agents import OllamaDocumentAgents
from document_reviewer.schemas import AnalysisReport, Issue, ReviewResult, Severity
from document_reviewer.validation import OutputValidationError


class RecordingModel:
    def __init__(self, content: str = "# Revised document") -> None:
        self.messages = []
        self.content = content

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content=self.content)


class RecordingStructuredModel(RecordingModel):
    def __init__(self, result: ReviewResult | None = None) -> None:
        super().__init__()
        self.result = result or ReviewResult(approved=False, summary="Unsupported claim")

    def with_structured_output(self, schema, *, method, include_raw):
        assert schema is ReviewResult
        assert method == "json_mode"
        assert include_raw is True
        return self

    def invoke(self, messages):
        self.messages = messages
        return {
            "raw": SimpleNamespace(response_metadata={}, content=self.result.model_dump_json()),
            "parsed": self.result,
            "parsing_error": None,
        }


def test_writer_prompt_prohibits_unsupported_document_details() -> None:
    model = RecordingModel()
    agents = OllamaDocumentAgents(model_factory=lambda: model)

    revised = agents.rewrite("Original", AnalysisReport(summary="Needs more detail"))

    assert revised == "# Revised document"
    system_prompt = model.messages[0].content
    assert "Do not add endpoint paths" in system_prompt
    assert "dependencies" in system_prompt
    assert "Reference context:\nNone provided." in model.messages[1].content


def test_writer_removes_an_outer_markdown_fence() -> None:
    model = RecordingModel("```markdown\n# Revised document\n\nRun `python app.py`.\n```")
    agents = OllamaDocumentAgents(model_factory=lambda: model)

    revised = agents.rewrite("Original", AnalysisReport(summary="Needs more detail"))

    assert revised == "# Revised document\n\nRun `python app.py`."


def test_reviewer_prompt_rejects_unsupported_claims() -> None:
    model = RecordingStructuredModel()
    agents = OllamaDocumentAgents(model_factory=lambda: model)

    result = agents.review("Original", "Revised")

    assert result.approved is False
    system_prompt = model.messages[0].content
    assert "Reject any endpoint path" in system_prompt
    assert "absent from both the original document and reference context" in system_prompt


def test_reviewer_rejects_new_inline_code_and_inconsistent_approval() -> None:
    model = RecordingStructuredModel(
        ReviewResult(
            approved=True,
            summary="Looks good",
            remaining_issues=[
                Issue(
                    title="Incomplete API details",
                    severity=Severity.MEDIUM,
                    evidence="Run `python app.py`.",
                    recommendation="Add endpoint details.",
                )
            ],
        )
    )
    agents = OllamaDocumentAgents(model_factory=lambda: model)

    result = agents.review(
        "Run `python app.py`.",
        "Run `python app.py`. Install with `pip install -r requirements.txt`. Call `GET /tasks`.",
    )

    assert result.approved is False
    assert "Approval changed to false" in result.summary
    assert {issue.evidence for issue in result.remaining_issues} == {
        "Run `python app.py`.",
        "`GET /tasks`",
        "`pip install -r requirements.txt`",
    }


class SequenceStructuredModel(RecordingModel):
    def __init__(self, responses):
        super().__init__()
        self.responses = iter(responses)
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return next(self.responses)


def raw_result(parsed=None, error=None, truncated=False):
    return {
        "raw": SimpleNamespace(
            response_metadata={"done_reason": "length" if truncated else "stop"},
            content=parsed.model_dump_json() if parsed is not None else "{}",
        ),
        "parsed": parsed,
        "parsing_error": error,
    }


def test_analyzer_retries_reference_evidence_once():
    bad = AnalysisReport(
        summary="Gap",
        issues=[
            Issue(title="Gap", severity="medium", evidence="Reference only", recommendation="Fix")
        ],
    )
    good = bad.model_copy(
        update={"issues": [bad.issues[0].model_copy(update={"evidence": "Original"})]}
    )
    model = SequenceStructuredModel([raw_result(bad), raw_result(good)])
    result = OllamaDocumentAgents(lambda: model).analyze("Original", "Reference only")
    assert result == good
    assert len(model.calls) == 2
    assert "failed validation" in model.calls[1][-1].content


@pytest.mark.parametrize(
    "failure",
    [
        raw_result(error=ValueError("Bad JSON")),
        raw_result(AnalysisReport(summary="Fine"), truncated=True),
    ],
)
def test_analyzer_does_not_pass_invalid_or_truncated_output(failure):
    model = SequenceStructuredModel([failure, failure])
    with pytest.raises(OutputValidationError, match="two attempts"):
        OllamaDocumentAgents(lambda: model).analyze("Original")
    assert len(model.calls) == 2


def test_writer_rejects_truncation():
    model = RecordingModel()
    model.invoke = lambda messages: SimpleNamespace(
        content="# Partial", response_metadata={"done_reason": "length"}
    )
    with pytest.raises(OutputValidationError, match="Writer"):
        OllamaDocumentAgents(lambda: model).rewrite("Original", AnalysisReport(summary="Gap"))


def test_reviewer_receives_analysis_and_rejects_repetition():
    model = RecordingStructuredModel(ReviewResult(approved=True, summary="Fine"))
    analysis = AnalysisReport(summary="Install instructions missing")
    result = OllamaDocumentAgents(lambda: model).review(
        "# Demo", "# Demo\n\n# Demo", analysis=analysis
    )
    assert not result.approved
    assert "Repeated" in result.remaining_issues[0].title
    assert "Install instructions missing" in model.messages[1].content


def test_writer_allows_reference_commands():
    model = RecordingModel("Install with `uv sync`.")
    result = OllamaDocumentAgents(lambda: model).rewrite(
        "Demo", AnalysisReport(summary="Missing setup"), context="Install with `uv sync`."
    )
    assert "uv sync" in result
    assert "unless supported by the original or reference" in model.messages[0].content


def test_reviewer_rejects_omitted_reference_setup_even_when_model_approves():
    model = RecordingStructuredModel(ReviewResult(approved=True, summary="Fine"))
    result = OllamaDocumentAgents(lambda: model).review(
        "# Demo\nRun `python app.py`.",
        "# Demo\nRun `python app.py`.",
        "Install dependencies with pip install -r requirements.txt. Start with python app.py.",
    )
    assert not result.approved
    assert result.remaining_issues[0].title == "Missing referenced installation command"
    assert "pip install -r requirements.txt" in result.remaining_issues[0].recommendation


def test_reviewer_invalid_evidence_does_not_become_an_approval():
    bad = ReviewResult(
        approved=False,
        summary="Bad",
        remaining_issues=[
            Issue(
                title="Bad",
                severity="high",
                evidence="Not in revised",
                recommendation="Fix",
            )
        ],
    )
    model = SequenceStructuredModel([raw_result(bad), raw_result(bad)])
    with pytest.raises(OutputValidationError):
        OllamaDocumentAgents(lambda: model).review("Original", "Revised")


def test_role_specific_generation_budgets():
    from document_reviewer.llm import get_chat_model
    from document_reviewer.settings import settings

    for role in ("analyze", "write", "review"):
        assert get_chat_model(role).num_predict == getattr(settings, f"{role}_max_tokens")
