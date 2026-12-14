"""Completion-only LoRA training; select by validation loss, never by test outputs."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from peft.utils.save_and_load import get_peft_model_state_dict
from quality import read_rows, validate_splits
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.utils.hub import cached_file


def encode(tokenizer, row, max_length):
    messages = [
        {"role": "system", "content": row["instruction"]},
        {"role": "user", "content": row["input"]},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": row["output"]}], tokenize=False
    )
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    prefix = len(prompt_ids)
    if ids[:prefix] != prompt_ids or prefix >= len(ids):
        raise ValueError("Chat template must preserve the prompt prefix and include target tokens")
    if len(ids) > max_length:
        raise ValueError(
            f"Example has {len(ids)} tokens; limit is {max_length}. Refusing silent truncation."
        )
    return {
        "input_ids": torch.tensor([ids]),
        "labels": torch.tensor([[-100] * prefix + ids[prefix:]]),
    }


def evaluate(model, examples, device):
    model.eval()
    weighted, tokens = 0.0, 0
    with torch.no_grad():
        for example in examples:
            batch = {k: v.to(device) for k, v in example.items()}
            count = int((batch["labels"][:, 1:] != -100).sum())
            loss = model(**batch).loss.item()
            if not math.isfinite(loss) or count == 0:
                raise ValueError("Invalid evaluation loss or empty completion")
            weighted += loss * count
            tokens += count
    return weighted / tokens


def main():
    p = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parent / "data"
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--train", type=Path, default=data / "v2/train.jsonl")
    p.add_argument("--validation", type=Path, default=data / "v2/validation.jsonl")
    p.add_argument("--eval", type=Path, default=data / "v2/test.jsonl")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--output", type=Path, default=Path("training/runs/mock-lora-v2"))
    args = p.parse_args()
    if args.epochs < 1 or args.epochs > 2:
        p.error("--epochs must be 1 or 2 for this experiment")
    if args.output.exists():
        p.error("Output directory already exists; choose a new run name")
    paths = {"train": args.train, "validation": args.validation, "test": args.eval}
    splits = {key: read_rows(path) for key, path in paths.items()}
    validate_splits(splits)
    set_seed(42)
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {args.model} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    encoded = {
        key: [encode(tokenizer, row, args.max_length) for row in rows]
        for key, rows in splits.items()
    }
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    revision = Path(cached_file(args.model, "config.json")).parent.name
    config = {
        "task_type": "CAUSAL_LM",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"],
    }
    model = get_peft_model(base, LoraConfig(**config)).to(device)
    model.config.use_cache = False
    model.print_trainable_parameters()
    args.output.mkdir(parents=True, exist_ok=False)
    baseline_validation = evaluate(model, encoded["validation"], device)
    print(f"Base validation loss: {baseline_validation:.4f}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    history, validation_history = [], []
    best_loss, best_state, best_epoch = float("inf"), None, None
    started = time.monotonic()
    for epoch in range(args.epochs):
        order = list(range(len(encoded["train"])))
        random.shuffle(order)
        model.train()
        for step, index in enumerate(order, 1):
            batch = {k: v.to(device) for k, v in encoded["train"][index].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append(float(loss.detach().cpu()))
            if step % 10 == 0 or step == 1:
                print(
                    f"epoch={epoch + 1} step={step}/{len(order)} loss={history[-1]:.4f} elapsed={time.monotonic() - started:.0f}s",
                    flush=True,
                )
        val_loss = evaluate(model, encoded["validation"], device)
        validation_history.append(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch + 1
            best_state = {
                k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()
            }
        print(
            f"epoch={epoch + 1} validation_loss={val_loss:.4f} best_epoch={best_epoch}", flush=True
        )
    set_peft_model_state_dict(model, best_state)
    with model.disable_adapter():
        baseline = evaluate(model, encoded["test"], device)
    tuned = evaluate(model, encoded["test"], device)
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    metrics = {
        "model": args.model,
        "model_revision": revision,
        "device": device,
        "seed": 42,
        "epochs": args.epochs,
        "selected_epoch": best_epoch,
        "max_length": args.max_length,
        "learning_rate": 2e-4,
        "lora": config,
        "train_examples": len(splits["train"]),
        "validation_examples": len(splits["validation"]),
        "eval_examples": len(splits["test"]),
        "baseline_validation_loss": baseline_validation,
        "validation_losses": validation_history,
        "baseline_eval_loss": baseline,
        "finetuned_eval_loss": tuned,
        "baseline_perplexity": math.exp(baseline),
        "finetuned_perplexity": math.exp(tuned),
        "training_losses": history,
        "training_seconds": time.monotonic() - started,
        "data": {
            k: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for k, path in paths.items()
        },
        "versions": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft")
        },
        "limitation": "Synthetic data with held-out layouts/projects; real document quality remains unproven.",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Selected epoch {best_epoch}; held-out loss {baseline:.4f} -> {tuned:.4f}", flush=True)


if __name__ == "__main__":
    main()
