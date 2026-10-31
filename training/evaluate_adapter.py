"""Reload the saved adapter and compare deterministic outputs on held-out examples."""

import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    root = Path(__file__).resolve().parent
    run = root / "runs" / "mock-lora"
    metrics = json.loads((run / "metrics.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(run / "adapter")
    base = AutoModelForCausalLM.from_pretrained(
        metrics["model"], revision=metrics["model_revision"], torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, run / "adapter")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()
    torch.set_num_threads(4)
    rows = [
        json.loads(line) for line in (root / "data" / "mock_eval.jsonl").read_text().splitlines()
    ]
    outputs = []
    for index in (0, 1, 3):
        row = rows[index]
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": row["instruction"]},
                {"role": "user", "content": row["input"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        batch = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        result = {
            "example_index": index,
            "instruction": row["instruction"],
            "input": row["input"],
            "expected": row["output"],
        }
        for label in ("base", "finetuned"):
            with torch.no_grad():
                if label == "base":
                    with model.disable_adapter():
                        ids = model.generate(
                            **batch,
                            do_sample=False,
                            max_new_tokens=320,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                else:
                    ids = model.generate(
                        **batch,
                        do_sample=False,
                        max_new_tokens=320,
                        pad_token_id=tokenizer.eos_token_id,
                    )
            result[label] = tokenizer.decode(
                ids[0, batch["input_ids"].shape[1] :], skip_special_tokens=True
            )
        outputs.append(result)
        print(f"Compared held-out example {index}", flush=True)
    (run / "sample_comparisons.json").write_text(json.dumps(outputs, indent=2) + "\n")


if __name__ == "__main__":
    main()
