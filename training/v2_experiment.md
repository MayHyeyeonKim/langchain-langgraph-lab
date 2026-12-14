# V2 synthetic LoRA experiment

The second experiment completed locally on Apple MPS. It improves several
fixture-based scores over v1, but **does not meet the application integration
criteria**. The Django application continues to use Ollama Qwen3 8B.

## Data and training

- Base: `Qwen/Qwen2.5-0.5B-Instruct`, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`.
- Synthetic examples: 120 train, 24 validation, 24 final test. Projects and
  document layouts are disjoint across splits. The test shares task families
  and factual patterns with training; this is not an independent real-world benchmark.
- Source labels are generated explicitly, not copied from live model answers.
  Label checks verify JSON fields, quoted evidence, required/forbidden rewrite
  literals, and the supported/unsupported API-key contrast pairs.
- LoRA: rank 8, alpha 16, dropout 0.05, query/value projections, 540,672 trainable
  parameters; learning rate 0.0002, batch size 1, seed 42, float32.
- Two epochs, 240 optimizer steps. Prompt tokens are masked. No target truncation.
- Validation loss by epoch: **0.2366**, **0.1251**; epoch **2** selected.
- Final-test completion loss: **1.5237 → 0.1039**; perplexity **4.5892 → 1.1095**.
  Final-test results were not used to select the epoch or trigger another training run.
- v1 weights remain in `training/runs/mock-lora/`; v2 weights and metrics are in
  `training/runs/mock-lora-v2/`. Neither adapter changes the Ollama model.

## Raw generation comparison

All 24 final-test inputs were generated with all three variants (72 answers),
using identical prompts and greedy decoding with a 384-token output limit.
The saved v2 adapter was reloaded for this comparison. App retries, postprocessing,
and output guards were not applied: these scores measure raw model behavior.

| Metric | Qwen 0.5B base | v1 adapter | v2 adapter |
| --- | ---: | ---: | ---: |
| Examples passing fixture checks | 0/24 | 11/24 | **17/24** |
| Structured JSON schema compliance | 0/16 | 8/16 | **13/16** |
| Analysis gap/no-gap accuracy | 0/8 | 0/8 | **5/8** |
| Review decision accuracy | 0/8 | 5/8 | **6/8** |
| Required rewrite facts included | 4/32 | 28/32 | **30/32** |
| False approvals among four negative reviews | 0/4 | 2/4 | 0/4 |
| Negative reviews failing any required check | 4/4 | 3/4 | **2/4** |
| Repeated outputs | 0 | 0 | 0 |
| Truncated outputs | 1 | 0 | 0 |
| Generation exceptions | 0 | 0 | 0 |

Invalid JSON, fenced JSON, omitted/incorrect keys, or ungrounded evidence count
as failures. The base model's zero false approvals is not evidence of safety:
none of its structured outputs passed the required schema. Similarly, v2's zero
false approvals must be read alongside its two malformed negative-review answers.
V2 emitted five evidence quotations in schema-valid answers; all five occur in
the evaluated document. Empty issue lists do not establish successful gap detection.

The seven v2 failures were:

- Two missing-setup analyses incorrectly claimed the documents were complete.
- Two rewrites omitted the supplied port setting (four of five required facts included).
- One API-gap analysis used incorrect issue fields.
- Two invented-endpoint reviews returned malformed JSON or incorrect issue fields.

Analysis scoring checks whether a gap was detected and whether quotations are
real; it does not establish semantic correctness of every recommendation.
Rewrite scoring checks curated required/forbidden literals, not all possible
unsupported natural-language claims. Human inspection on varied real documents
remains necessary. The integration-candidate flag is **false** for all variants.

## Application verification

The existing Ollama Qwen3 8B workflow was tested separately with the sample README
and `tiny_tasks_api_reference.pdf` using a temporary API server on port 8001.

The first request correctly failed with HTTP 503 after the Analyzer twice quoted
the reference rather than the original. After clarifying the source boundaries
and listing permissible original lines in its prompt, the request returned HTTP
200, approved after one revision. Checks confirmed:

- Analyzer evidence occurs in the original README.
- Revised document includes `pip install -r requirements.txt` and reference API details.
- No repeated document content was detected.
- Sources identify `tiny_tasks_api_reference.pdf` (page is still null).

This single success is a smoke test, not a guarantee of model accuracy. The
Analyzer identified the API gap but did not separately flag the missing install
instructions; the writer nevertheless supplied them. Literal setup guards only
cover a single unambiguous required install instruction for known command forms;
optional instructions and alternatives remain the LLM reviewer's responsibility.

The temporary server was stopped after verification. Existing development
servers must be restarted to load these Python changes. No database migrations,
model backend switch, deployment, or external training service was needed.

## Artifacts and reproduction

See [README.md](README.md) for setup and commands. The local run contains:

- `adapter/` and `metrics.json`: saved weights, settings, versions, data hashes,
  validation losses, and final-test loss.
- `evaluation/manifest.json`, `generations.jsonl`, `summary.json`, and
  `scoring_metadata.json`: generation settings, raw outputs, scores, and scoring-code hashes.
- `api-review-invalid-evidence.json` and `api-review.json`: failed and successful
  API smoke-test responses.

Run artifacts are ignored by Git; this report and the synthetic data are tracked.
Validation: **36 tests passed**; changed Python files pass Ruff and the diff passes
whitespace checks. The tests include source-only evidence, bounded correction
attempts, strict schema parsing, output cutoffs, setup omissions, optional setup
instructions, repetitions, split integrity, completion-only masking, and API errors.

The next quality experiment should broaden layout/language diversity and
contrastive evidence examples, with a fresh held-out test set. Preserve these
results rather than training repeatedly against the current final-test failures.
