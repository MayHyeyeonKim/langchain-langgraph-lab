"""Verify completion-only supervision without downloading a model."""

import importlib.util
from pathlib import Path

import pytest


def load_training(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    root = Path(__file__).resolve().parents[1] / "training"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location("finetune", root / "finetune.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TinyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"{m['role']}:{m['content']}|" for m in messages)
        return text + ("assistant:" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(c) for c in text]}


def test_only_completion_tokens_are_supervised(monkeypatch):
    training = load_training(monkeypatch)
    tokenizer = TinyTokenizer()
    row = {"instruction": "Edit", "input": "Original", "output": "Revised"}
    encoded = training.encode(tokenizer, row, 1000)
    labels = encoded["labels"][0].tolist()
    start = labels.index(ord("R"))
    assert all(label == -100 for label in labels[:start])
    assert labels[start:] == [ord(c) for c in "Revised|"]
    with pytest.raises(ValueError, match="truncation"):
        training.encode(tokenizer, row, 3)
