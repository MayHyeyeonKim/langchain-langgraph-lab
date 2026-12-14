# Local LoRA experiments

The application uses Ollama Qwen3 8B. Training is a separate Python workflow with
Transformers, PyTorch, and PEFT on Qwen2.5 0.5B. Adapters are not connected to the
Django API automatically. Apple MPS is preferred; CPU is the fallback.

## Setup

```bash
uv sync --group training --group dev --group rag
# Optional: reuse the download cache from the experiments on this machine.
export HF_HOME=/private/tmp/document-review-hf-cache
```

The first run downloads the base model if it is not cached. No weights or
training data are uploaded. Do not attempt full 8B training on this 16GB Mac.

## Starter data and the first experiment

`prepare_dataset.py` validates JSONL rows containing nonempty `instruction`,
`input`, and `output` strings:

```bash
uv run python training/prepare_dataset.py training/example_dataset.jsonl
```

The original generator and data remain in place: `build_mock_dataset.py`,
`data/mock_train.jsonl` (48 rows), and `data/mock_eval.jsonl` (12 rows).
The first saved adapter is in `runs/mock-lora/`; its historical results are in
[mock_experiment.md](mock_experiment.md). It is preserved as the v1 baseline.

## V2 dataset and training

```bash
uv run python training/build_v2_dataset.py
uv run --group training python training/finetune.py
```

V2 contains 120 training, 24 validation, and 24 final-test examples. Projects and
layouts are separated between splits. Examples cover missing setup, endpoint or
configuration details, complete documents, unknown details, and supported versus
unsupported authentication requirements. Labels are synthetic and deterministic;
the same candidate API-key claim has opposite review labels depending on whether
the reference supports it. The final test still shares task families and factual
patterns with training; it is not a real-world benchmark.

The trainer validates label schemas, evidence quotations, and split integrity.
It uses rank-8 LoRA on query/value projections, learning rate 0.0002, seed 42,
completion-only loss, and at most two epochs. Prompt tokens are masked. Oversized
examples fail instead of being silently truncated. The saved epoch is chosen
using **validation loss only**; the final test is not used for selection.

Default output: `training/runs/mock-lora-v2/`. Existing runs are never overwritten.
Use `--output training/runs/another-name` to run again. Override `--train`,
`--validation`, `--eval`, `--epochs`, or `--max-length` as needed; all three splits
must have the v2 metadata and disjoint projects/inputs. Metrics record model
revision, library versions, data hashes, settings, validation history, selected
epoch, and base/tuned final-test loss.

## Compare generated answers

```bash
uv run --group training python training/evaluate_adapter.py
# Resume an interrupted evaluation with identical models/data/settings:
uv run --group training python training/evaluate_adapter.py --resume
```

Every final-test example is generated with the base model, v1, and v2 using
identical prompts and greedy decoding. There are no repairs or app validation
filters in this comparison: it measures raw model behavior. Options include
`--run`, `--baseline-run`, `--dataset`, `--output`, and `--max-new-tokens`.
Both adapters must identify the same base model and revision.

The run's `evaluation/` directory contains a manifest, flushed per-generation
JSONL (raw answers, expected labels, scores), and `summary.json`. Metrics include
JSON schema compliance, quotation grounding, analysis gap detection, review decisions, false approvals,
required-fact coverage, repetitions, truncations, and failures. Invalid JSON
counts as a failure, not a skipped example. False-approval rate alone can look
low when parsing fails; always read negative-review failure rate alongside it.

Rewrite checks match explicit required/forbidden literals; analysis correctness
checks issue presence plus quotation grounding. These checks do not prove full
semantic accuracy. The integration-candidate flag requires every structured case
to pass; broader real-document evaluation is still required before deployment.

## Use an adapter on a short document

```bash
uv run --group training python training/use_adapter.py examples/sample_readme.md \
  --reference examples/tiny_tasks_api_reference.pdf \
  --run training/runs/mock-lora-v2
```

Markdown/text and text-based PDFs are supported. `--reference` is optional;
`--task analyze` requests JSON analysis rather than a rewrite. Standard output
contains the generated answer; append `> /tmp/revised.md` to save it. Inputs over
768 tokens are rejected. Omitting `--run` uses the original v1 adapter for
compatibility. Generated answers remain experimental and require inspection.

Local weights and generated run artifacts under `training/runs/` are ignored by
Git. Curated experiment reports and synthetic datasets are tracked separately.

The completed second experiment and its remaining failures are documented in
[v2_experiment.md](v2_experiment.md). Its adapter is not approved for app integration.
