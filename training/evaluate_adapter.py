"""Compare raw generations from base, v1, and v2 on every held-out example."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from quality import aggregate, read_rows, score_output
from transformers import AutoModelForCausalLM, AutoTokenizer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=root / "runs/mock-lora-v2")
    p.add_argument("--baseline-run", type=Path, default=root / "runs/mock-lora")
    p.add_argument("--dataset", type=Path, default=root / "data/v2/test.jsonl")
    p.add_argument("--output", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.max_new_tokens < 1:
        p.error("--max-new-tokens must be positive")
    destination = args.output or args.run / "evaluation"
    metrics = json.loads((args.run / "metrics.json").read_text())
    old_metrics = json.loads((args.baseline_run / "metrics.json").read_text())
    if (metrics["model"], metrics["model_revision"]) != (
        old_metrics["model"],
        old_metrics["model_revision"],
    ):
        p.error("Adapters must use the same base model and revision")
    manifest = {
        "model": metrics["model"],
        "model_revision": metrics["model_revision"],
        "dataset_sha256": digest(args.dataset),
        "max_new_tokens": args.max_new_tokens,
        "adapters": {
            name: digest(path / "adapter/adapter_model.safetensors")
            for name, path in (("v1", args.baseline_run), ("v2", args.run))
        },
    }
    if destination.exists():
        if not args.resume:
            p.error("Evaluation directory exists; use --resume or a new --output")
        if json.loads((destination / "manifest.json").read_text()) != manifest:
            p.error("Cannot resume with different data, models, or settings")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    progress = destination / "generations.jsonl"
    records = read_rows(progress) if progress.exists() else []
    done = {(r["variant"], r["id"]) for r in records}
    rows = read_rows(args.dataset)
    tokenizer = AutoTokenizer.from_pretrained(args.run / "adapter")
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base = AutoModelForCausalLM.from_pretrained(
        metrics["model"], revision=metrics["model_revision"], torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, args.baseline_run / "adapter", adapter_name="v1")
    model.load_adapter(args.run / "adapter", adapter_name="v2")
    model.to(device).eval()
    print(f"Evaluating {len(rows)} examples x 3 variants on {device}", flush=True)
    with progress.open("a", encoding="utf-8") as log:
        for index, row in enumerate(rows, 1):
            prompt = tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": row["instruction"]},
                    {"role": "user", "content": row["input"]},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
            for variant in ("base", "v1", "v2"):
                if (variant, row["id"]) in done:
                    continue
                text, truncated, error = "", False, None
                started = time.monotonic()
                try:
                    with torch.no_grad():
                        if variant == "base":
                            with model.disable_adapter():
                                ids = model.generate(
                                    **batch,
                                    do_sample=False,
                                    max_new_tokens=args.max_new_tokens,
                                    pad_token_id=tokenizer.eos_token_id,
                                )
                        else:
                            model.set_adapter(variant)
                            ids = model.generate(
                                **batch,
                                do_sample=False,
                                max_new_tokens=args.max_new_tokens,
                                pad_token_id=tokenizer.eos_token_id,
                            )
                    generated = ids[0, batch["input_ids"].shape[1] :]
                    text = tokenizer.decode(generated, skip_special_tokens=True)
                    eos = model.generation_config.eos_token_id
                    eos = eos if isinstance(eos, list) else [eos]
                    truncated = (
                        len(generated) >= args.max_new_tokens and generated[-1].item() not in eos
                    )
                except (RuntimeError, ValueError) as exc:
                    error = str(exc)
                record = {
                    "id": row["id"],
                    "variant": variant,
                    "instruction": row["instruction"],
                    "input": row["input"],
                    "expected": row["output"],
                    "output": text,
                    "seconds": time.monotonic() - started,
                    "score": score_output(row, text, truncated=truncated, error=error),
                }
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                records.append(record)
                print(
                    f"{index}/{len(rows)} {variant} {row['task']} passed={record['score']['passed']}",
                    flush=True,
                )
    summary = {
        variant: aggregate(rows, [r for r in records if r["variant"] == variant])
        for variant in ("base", "v1", "v2")
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
