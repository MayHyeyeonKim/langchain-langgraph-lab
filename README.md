# AI Technical Document Reviewer

An educational project that reviews technical documents with local LLMs.

## What it does

1. Extracts text from a PDF (or accepts plain text).
2. `Analyzer` identifies actionable issues.
3. `Writer` revises the document.
4. `Reviewer` approves the revision or sends it back to the writer.
5. LangGraph limits revision attempts and preserves workflow state.

## Quick start

```bash
cp .env.example .env
uv sync --group dev
ollama serve # separate terminal, if it is not already running
ollama pull qwen3:8b
# Verify just the Analyzer before running the complete Writer/Reviewer workflow.
uv run python -m document_reviewer.cli --analyze-only examples/sample_readme.md

# Run the full workflow after the Analyzer result looks sound.
uv run python -m document_reviewer.cli examples/sample_readme.md
```

Run tests with `uv run pytest`.

## API

```bash
uv run python apps/api/manage.py runserver
curl -F "file=@examples/sample.pdf" http://127.0.0.1:8000/api/reviews/
```

`POST /api/reviews/` accepts a text-based PDF or `text` form field. The result includes the
analysis, revised document, final review, and revision count.

Optionally attach one or more `reference_files` (text-based PDFs) to enable local RAG. Install
the extra dependencies and embedding model first:

```bash
uv sync --group rag
ollama pull nomic-embed-text
```

The API creates a request-scoped local Chroma index, retrieves relevant chunks, gives them to the
Analyzer, Writer, and Reviewer, and returns the source filenames/pages used in the response.

Try the included RAG example with an incomplete document PDF and the factual reference PDF:

```bash
curl -F "file=@your-incomplete-readme.pdf" \
  -F "reference_files=@examples/tiny_tasks_api_reference.pdf" \
  http://127.0.0.1:8000/api/reviews/
```

## Learning path

Start in `src/document_reviewer/agents.py`, then follow the state through
`src/document_reviewer/graph.py`. RAG and LoRA instructions live in `docs/` and `training/`.

## Output validation and local training

The Analyzer checks that every issue quotes the original document, rather than
its references. Invalid structured output or quotations trigger one correction
attempt; a second failure is returned as an API error instead of a successful
review. Generation cutoffs are also rejected. Reviewer checks include duplicate
document content, unsupported inline code, and missing explicit setup commands
from a single unambiguous required reference instruction (`pip install -r ...`, `uv sync`, `npm ci`, `go mod download`).
These literal checks complement the LLM reviewer; they do not prove factual
correctness for arbitrary prose. Reviewer also receives the analysis to check
whether the identified gaps have been resolved.

Role-specific generation limits are configurable with `ANALYZE_MAX_TOKENS`,
`WRITE_MAX_TOKENS`, and `REVIEW_MAX_TOKENS` (defaults: 768, 1536, 768).

Synthetic LoRA training and evaluation are documented in
[training/README.md](training/README.md). They use a separate Qwen2.5 0.5B model;
the application's Ollama model is unchanged.
