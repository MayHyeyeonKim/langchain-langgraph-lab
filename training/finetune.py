"""Small reproducible completion-only LoRA experiment on CPU or Apple MPS."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.utils.hub import cached_file


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    prefix = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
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
            weighted += loss * count
            tokens += count
    return weighted / tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--output", type=Path, default=Path("training/runs/mock-lora"))
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be at least 1")
    set_seed(42)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    data = Path(__file__).resolve().parent / "data"
    train, heldout = read_rows(data / "mock_train.jsonl"), read_rows(data / "mock_eval.jsonl")
    assert not ({r["project"] for r in train} & {r["project"] for r in heldout})
    assert not ({r["input"] for r in train} & {r["input"] for r in heldout})
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {args.model} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    revision = Path(cached_file(args.model, "config.json")).parent.name
    model = get_peft_model(
        base,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
        ),
    )
    model.to(device)
    model.config.use_cache = False
    model.print_trainable_parameters()
    training = [encode(tokenizer, r, args.max_length) for r in train]
    evaluation = [encode(tokenizer, r, args.max_length) for r in heldout]
    print("Evaluating base model on held-out projects", flush=True)
    baseline = evaluate(model, evaluation, device)
    print(f"Base held-out loss: {baseline:.4f}", flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    history = []
    started = time.monotonic()
    for epoch in range(args.epochs):
        order = list(range(len(training)))
        random.shuffle(order)
        model.train()
        for step, index in enumerate(order, 1):
            batch = {k: v.to(device) for k, v in training[index].items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append(float(loss.detach().cpu()))
            print(
                f"epoch={epoch + 1} step={step}/{len(order)} loss={history[-1]:.4f} elapsed={time.monotonic() - started:.0f}s",
                flush=True,
            )
    tuned = evaluate(model, evaluation, device)
    model.save_pretrained(args.output / "adapter")
    tokenizer.save_pretrained(args.output / "adapter")
    metrics = {
        "model": args.model,
        "model_revision": revision,
        "device": device,
        "seed": 42,
        "epochs": args.epochs,
        "train_examples": len(train),
        "eval_examples": len(heldout),
        "baseline_eval_loss": baseline,
        "finetuned_eval_loss": tuned,
        "baseline_perplexity": math.exp(baseline),
        "finetuned_perplexity": math.exp(tuned),
        "training_losses": history,
        "training_seconds": time.monotonic() - started,
        "limitation": "Templated synthetic data; held-out projects share templates. Loss improvement does not establish real-world review quality.",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
