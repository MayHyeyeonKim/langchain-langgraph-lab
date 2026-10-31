# LoRA learning experiment

Do not start fine-tuning until the base workflow has repeatable tests and review examples.

1. Collect small JSONL examples of `document`, `analysis`, `revision`, and `review`.
2. Split examples into train and held-out evaluation sets before training.
3. Start with a 0.5B–1.5B model on Apple Silicon/MPS; do not attempt full 8B training on 16GB RAM.
4. Train LoRA adapters, compare them with the base model on the held-out set, and only then explore a compatible Ollama export.

The optional `training` dependency group deliberately stays separate from the application runtime.

## First safe exercise

```bash
uv run python training/prepare_dataset.py training/example_dataset.jsonl
```

Every row uses three non-empty strings: `instruction`, `input`, and `output`. Build a held-out
evaluation set before training; do not train and assess the model on the same examples.

## Starter train/eval split

The small included split demonstrates the correct separation. It is for learning the format only,
not sufficient for fine-tuning a useful model.

```bash
uv run python training/prepare_dataset.py training/data/train.jsonl
uv run python training/prepare_dataset.py training/data/eval.jsonl
```

Add real, reviewed RAG runs to `train.jsonl`. Keep different documents and scenarios in
`eval.jsonl` so it remains an honest held-out evaluation set.

## Reproducible synthetic LoRA experiment

The generated mock data is separate from the original starter examples:
48 training rows from eight fictional projects and 12 evaluation rows from two
other projects. Examples cover analysis, rewriting, accepted/rejected revisions,
complete documents, and unknown details. No live model outputs are used as labels.

```bash
uv sync --group training --group dev
uv run python training/build_mock_dataset.py
uv run pytest tests/test_training_data.py
uv run python training/finetune.py
```

The default base is `Qwen/Qwen2.5-0.5B-Instruct`, not the application's Qwen3 8B.
The script uses Apple MPS when available, rank-8 LoRA on query/value projections,
one epoch, and completion-only loss (prompt tokens are masked). It rejects
oversized examples instead of silently truncating target answers. The first run
downloads the base model. Model artifacts are local and are not uploaded.

Results go to `training/runs/mock-lora/`: `adapter/` contains the trained adapter
and tokenizer, and `metrics.json` compares base versus tuned held-out token loss
and perplexity. Choose a different `--output` to repeat an experiment; existing
runs are never overwritten. The application model is not changed automatically.

These are deliberately templated synthetic examples. Held-out projects share
training templates, so lower loss is only evidence that this small experiment
learned the target format. Evaluate on varied, manually reviewed real documents
before claiming improved review quality or deploying an adapter.

Reload the saved adapter and compare deterministic base/tuned generations on three
held-out tasks (analysis, rewriting, and rejection of an invented claim):

```bash
uv run python training/evaluate_adapter.py
```

The comparison outputs are saved as `sample_comparisons.json` in the run directory.

## Use the trained adapter on a document

From the repository root, reuse the first experiment's downloaded model:

```bash
HF_HOME=/private/tmp/document-review-hf-cache uv run python training/use_adapter.py \
  examples/sample_readme.md --reference examples/tiny_tasks_api_reference.pdf
```

Replace the paths with your own short Markdown/text/PDF files. `--reference` is
optional. The default task is rewriting; `--task analyze` requests an analysis.
Generated text goes to stdout, so append `> /tmp/revised.md` to save it. Inputs
over 768 tokens are rejected because this adapter was trained on short examples.

This loads the Qwen2.5 0.5B base and its LoRA adapter together in Python. The
existing Ollama/Django API still uses Qwen3 8B. Analysis and unsupported-claim
rejection remain unreliable; inspect generated text against your sources.
