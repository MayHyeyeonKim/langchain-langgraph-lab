"""Role-specific LangChain agents. Pydantic keeps their hand-offs predictable."""

import json
import re
from collections.abc import Callable
from typing import Protocol, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from .llm import get_chat_model
from .schemas import AnalysisReport, Issue, ReviewResult, Severity
from .validation import (
    OutputValidationError,
    is_truncated,
    parse_structured,
    repeated_document,
    required_setup_commands,
    validate_evidence,
)

StructuredModel = TypeVar("StructuredModel", bound=BaseModel)
INLINE_CODE_PATTERN = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
OUTER_MARKDOWN_FENCE_PATTERN = re.compile(
    r"^```(?:markdown|md)\s*\n(?P<document>.*)\n```$", re.DOTALL | re.IGNORECASE
)


class DocumentAgents(Protocol):
    def analyze(self, document: str, context: str = "") -> AnalysisReport: ...
    def rewrite(
        self,
        document: str,
        analysis: AnalysisReport,
        review: ReviewResult | None = None,
        context: str = "",
    ) -> str: ...
    def review(
        self,
        original: str,
        revised: str,
        context: str = "",
        analysis: AnalysisReport | None = None,
    ) -> ReviewResult: ...


class OllamaDocumentAgents:
    """Three roles using the same Ollama model with role-specific token budgets."""

    def __init__(self, model_factory: Callable = get_chat_model) -> None:
        self.models = {
            role: get_chat_model(role) if model_factory is get_chat_model else model_factory()
            for role in ("analyze", "write", "review")
        }

    def _structured(
        self, schema: type[StructuredModel], system: str, prompt: str, evidence_document: str
    ) -> StructuredModel:
        contracts = {
            AnalysisReport: {
                "summary": "string",
                "issues": [
                    {
                        "title": "string",
                        "severity": "low | medium | high",
                        "evidence": "string",
                        "recommendation": "string",
                    }
                ],
            },
            ReviewResult: {
                "approved": "boolean",
                "summary": "string",
                "remaining_issues": [
                    {
                        "title": "string",
                        "severity": "low | medium | high",
                        "evidence": "string",
                        "recommendation": "string",
                    }
                ],
            },
        }
        contract = json.dumps(contracts[schema])
        role = "analyze" if schema is AnalysisReport else "review"
        structured_model = self.models[role].with_structured_output(
            schema, method="json_mode", include_raw=True
        )
        messages = [
            SystemMessage(
                f"{system}\n\nReturn only one JSON object with this exact shape: {contract}"
            ),
            HumanMessage(prompt),
        ]
        for attempt in range(2):
            try:
                response = structured_model.invoke(messages)
                if is_truncated(response["raw"]):
                    raise OutputValidationError("Response hit the generation token limit")
                if response.get("parsing_error"):
                    raise OutputValidationError(str(response["parsing_error"]))
                result = parse_structured(schema, response["raw"].content)
                validate_evidence(result, evidence_document)
                return result
            except (ValueError, TypeError, KeyError) as error:
                if attempt:
                    raise OutputValidationError(
                        f"{role} output failed validation after two attempts: {error}"
                    ) from error
                messages = [
                    *messages,
                    HumanMessage(
                        f"Your output failed validation: {error}. Return a corrected, concise JSON object. "
                        "Use exact quotes from the document being evaluated, never from the reference."
                    ),
                ]
        raise AssertionError("Unreachable")

    def analyze(self, document: str, context: str = "") -> AnalysisReport:
        return self._structured(
            AnalysisReport,
            "You are a precise technical-document analyzer. Find only concrete documentation "
            "problems in clarity, completeness, accuracy, structure, and usability. Do not infer "
            "or speculate about the software itself. Every issue's evidence must be a verbatim "
            "quote from the ORIGINAL document. The reference is NOT part of the original document; "
            "never analyze or criticize the reference itself. Use reference facts only to recommend "
            "how to fill gaps in the original. For a missing detail, quote the original sentence "
            "that lacks detail, not the missing fact from the reference. "
            "Report an empty issues list if none are supported. Return at "
            "most two issues and keep every value concise. For a README, assess installation/setup "
            "instructions and API usage details when those topics are relevant.",
            f"<original_document>\n{document}\n</original_document>\n\n"
            f"<reference_context>\n{context or 'None provided.'}\n</reference_context>\n\n"
            "Analyze only original_document. The following original lines are allowed evidence; "
            "copy an applicable line exactly. Do not quote reference_context:\n"
            + json.dumps([line for line in document.splitlines() if line.strip()]),
            document,
        )

    def rewrite(
        self,
        document: str,
        analysis: AnalysisReport,
        review: ReviewResult | None = None,
        context: str = "",
    ) -> str:
        feedback = (
            review.model_dump_json() if review else "No previous review; address the analysis."
        )
        response = self.models["write"].invoke(
            [
                SystemMessage(
                    "You are a conservative technical copy editor. Return only a complete revised document "
                    "in Markdown. Preserve accurate information and include installation, startup, and API "
                    "instructions when supplied by the reference. Address every analysis issue. "
                    "Do not repeat the document or its sections. "
                    "Use only facts and inline-code snippets that occur verbatim in the original document "
                    "or labelled reference context. "
                    "Reviewer feedback identifies problems but never supplies new facts. Do not add endpoint paths, "
                    "HTTP methods, request bodies, dependencies, prerequisites, commands, or response formats "
                    "unless supported by the original or reference. "
                    "When needed details are unknown, add a plain-text TODO requesting that documentation instead."
                ),
                HumanMessage(
                    f"Original document:\n{document}\n\nAnalysis:\n{analysis.model_dump_json()}"
                    f"\n\nReviewer feedback:\n{feedback}"
                    f"\n\nReference context:\n{context or 'None provided.'}"
                ),
            ]
        )
        if is_truncated(response):
            raise OutputValidationError("Writer response hit the generation token limit")
        revised = str(response.content).strip()
        if not revised:
            raise OutputValidationError("Writer returned an empty document")
        fence_match = OUTER_MARKDOWN_FENCE_PATTERN.fullmatch(revised)
        return fence_match.group("document").strip() if fence_match else revised

    def review(
        self,
        original: str,
        revised: str,
        context: str = "",
        analysis: AnalysisReport | None = None,
    ) -> ReviewResult:
        result = self._structured(
            ReviewResult,
            "You are a strict technical-document reviewer. Approve only if the revised document "
            "is clearer, complete enough for its stated purpose, and does not add unsupported claims. "
            "Reject any endpoint path, HTTP method, request body, dependency, prerequisite, response format, "
            "or other factual detail that is absent from both the original document and reference context. "
            "Check installation instructions and all analysis recommendations. Reject missing supplied setup "
            "instructions, unresolved analysis issues, and repeated document sections. "
            "Every remaining issue must quote text from the revised document verbatim; "
            "for an omission, quote the relevant existing section.",
            f"Original:\n{original}\n\nRevised:\n{revised}\n\nReference context:\n{context or 'None provided.'}"
            f"\n\nAnalysis to resolve:\n{analysis.model_dump_json() if analysis else 'None provided.'}",
            revised,
        )
        issues = [
            *result.remaining_issues,
            *self._unsupported_code_issues(original, revised, context),
        ]
        # These explicit setup commands have unambiguous literal identities. Broader
        # semantic completeness remains the reviewer's responsibility.
        setup_commands = required_setup_commands(context)
        for command in sorted(setup_commands):
            if command not in revised:
                issues.append(
                    Issue(
                        title="Missing referenced installation command",
                        severity=Severity.MEDIUM,
                        evidence=revised.splitlines()[0] if revised.strip() else revised,
                        recommendation=f"Include the supplied installation command: {command}",
                    )
                )
        if repeated_document(revised):
            issues.append(
                Issue(
                    title="Repeated document content",
                    severity=Severity.MEDIUM,
                    evidence=revised,
                    recommendation="Return the document once without duplicate sections.",
                )
            )
        if not issues:
            return result
        summary = result.summary
        if result.approved:
            summary = f"{summary} Approval changed to false because unresolved issues remain."
        return result.model_copy(
            update={"approved": False, "summary": summary, "remaining_issues": issues}
        )

    @staticmethod
    def _unsupported_code_issues(original: str, revised: str, context: str) -> list[Issue]:
        known_text = f"{original}\n{context}"
        unsupported = {
            literal.strip()
            for literal in INLINE_CODE_PATTERN.findall(revised)
            if literal.strip() and literal.strip() not in known_text
        }
        return [
            Issue(
                title="Unsupported code detail",
                severity=Severity.HIGH,
                evidence=f"`{literal}`",
                recommendation="Remove this detail or provide it in the original document or reference context.",
            )
            for literal in sorted(unsupported)
        ]
