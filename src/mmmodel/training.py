"""Reviewed-data validation and supervised LoRA fine-tuning."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_METADATA = ("reviewed", "license", "source", "category", "difficulty")


def load_reviewed_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load only explicitly reviewed records with provenance/license metadata."""
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc.msg}") from exc
            metadata = item.get("metadata", {})
            missing = [key for key in REQUIRED_METADATA if key not in metadata]
            if missing:
                raise ValueError(f"Line {line_no} missing metadata: {', '.join(missing)}")
            if metadata["reviewed"] is not True:
                raise ValueError(f"Line {line_no} has not been human-reviewed")
            if not isinstance(item.get("messages"), list) or not item["messages"]:
                raise ValueError(f"Line {line_no} must contain a non-empty messages array")
            if any(message.get("role") not in {"system", "user", "assistant"} or not isinstance(message.get("content"), str) for message in item["messages"]):
                raise ValueError(f"Line {line_no} contains an invalid message")
            if item["messages"][-1]["role"] != "assistant":
                raise ValueError(f"Line {line_no} must end with an assistant response")
            records.append(item)
    if not records:
        raise ValueError("Dataset has no usable records")
    return records


def train_sft(
    *,
    dataset_path: str | Path,
    model_name: str,
    output_dir: str | Path,
    epochs: float = 1.0,
    learning_rate: float = 2e-4,
    max_length: int = 1024,
) -> dict[str, Any]:
    """Fine-tune a base causal LM using PEFT LoRA; this does not promote a checkpoint."""
    if epochs <= 0 or learning_rate <= 0 or max_length < 64:
        raise ValueError("epochs and learning_rate must be positive; max_length must be >= 64")

    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("Install the project dependencies to run SFT training") from exc

    records = load_reviewed_jsonl(dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def render(record: dict[str, Any]) -> str:
        messages = record["messages"]
        if getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return "\n".join(f"{message['role'].upper()}: {message['content']}" for message in messages)

    dataset = Dataset.from_list([{"text": render(record)} for record in records])

    def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.use_cache = False
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    result = trainer.train()
    model.save_pretrained(output / "adapter")
    tokenizer.save_pretrained(output / "adapter")
    digest = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
    return {
        "base_model": model_name,
        "adapter_path": str(output / "adapter"),
        "dataset_records": len(records),
        "dataset_sha256": digest,
        "train_metrics": result.metrics,
        "status": "experimental_not_promoted",
        "note": "Evaluate on a separate held-out set and obtain human approval before use.",
    }
