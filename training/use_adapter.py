"""Generate a rewrite or analysis using the locally trained LoRA adapter."""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from document_reviewer.documents import read_document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--task", choices=("rewrite", "analyze"), default="rewrite")
    parser.add_argument(
        "--run", type=Path, default=Path(__file__).resolve().parent / "runs/mock-lora"
    )
    parser.add_argument("--max-new-tokens", type=int, default=320)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    document = read_document(args.document)
    if not document:
        parser.error("document must contain text")
    reference = read_document(args.reference) if args.reference else "None provided."
    instruction = (
        "Rewrite the document using only original and reference facts. "
        "Return complete Markdown without outer fences."
        if args.task == "rewrite"
        else "Analyze the document. Return JSON with summary and issues. "
        "Evidence must quote the original document, not the reference."
    )
    metrics = json.loads((args.run / "metrics.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.run / "adapter")
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": instruction},
            {
                "role": "user",
                "content": f"Original document:\n{document}\n\nReference context:\n{reference}",
            },
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    # This adapter was trained only on short examples; do not silently truncate inputs.
    if inputs["input_ids"].shape[1] > 768:
        parser.error(
            "Input exceeds 768 tokens; use a shorter document/reference for this experiment"
        )
    torch.set_num_threads(4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading fine-tuned {metrics['model']} on {device}", file=sys.stderr)
    base = AutoModelForCausalLM.from_pretrained(
        metrics["model"], revision=metrics["model_revision"], torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base, args.run / "adapter").to(device).eval()
    with torch.no_grad():
        output = model.generate(
            **inputs.to(device),
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    print(tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
    if output[0, -1].item() not in (
        model.generation_config.eos_token_id
        if isinstance(model.generation_config.eos_token_id, list)
        else [model.generation_config.eos_token_id]
    ):
        print("Output reached the token limit and may be incomplete.", file=sys.stderr)


if __name__ == "__main__":
    main()
