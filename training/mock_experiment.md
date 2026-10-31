# First synthetic LoRA experiment

Completed locally on Apple MPS with Qwen/Qwen2.5-0.5B-Instruct
(revision `7ae557604adf67be50417f59c2c2f167def9a775`).

- Data: 48 synthetic training rows, 12 evaluation rows; projects are disjoint.
- Training: one epoch, 48 optimizer steps, learning rate 0.0002, rank 8,
  alpha 16, dropout 0.05, query/value projections; 540,672 trainable parameters.
- Prompt tokens masked; loss applies to assistant completion tokens only.
- Held-out completion loss: 1.8757 before training, 0.5177 after training.
- Held-out perplexity: 6.5256 before training, 1.6781 after training.
- Optimizer training plus final evaluation took approximately 42 seconds,
  excluding download, loading, and initial evaluation.

The saved adapter reloaded successfully. Deterministic base/adapter comparisons
were generated for three held-out tasks:

| Task | Base output | Tuned output |
| --- | --- | --- |
| Analyze incomplete README | Invented runtime errors and incorrect schema | Still incorrect schema and fabricated evidence |
| Rewrite using reference | Invented unrelated Python code and API details | Matched expected Markdown with supported installation, run command, and endpoint |
| Reject unsupported API-key requirement | Incorrect approval and malformed issue fields | Incorrect approval, with valid review schema |

Lower loss did not ensure correct analysis or rejection of unsupported claims.
The data is templated and evaluation shares its templates; these measurements
are a pipeline exercise, not evidence of general review quality. The adapter was
not connected to the application, whose Qwen3 8B configuration remains separate.

Local artifacts (ignored by Git): `training/runs/mock-lora/adapter/`,
`metrics.json`, and `sample_comparisons.json` in that run directory.
Model download cache for this run: `/private/tmp/document-review-hf-cache`.
To reuse it, prefix the training/evaluation command with
`HF_HOME=/private/tmp/document-review-hf-cache`.

Validation: 14 tests passed, including synthetic label/schema/evidence and split
integrity checks. Ruff checks and Git whitespace checks passed.

Next experiment: broaden the synthetic scenarios and negative examples, manually
check the labels, and assess schema validity, source-grounded evidence, and
unsupported-claim rejection across all held-out documents before considering
application integration. Preserve this run as the baseline.
