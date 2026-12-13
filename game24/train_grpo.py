"""Дообучение общей модели методом GRPO с бинарной наградой на ID."""

import argparse
import os

from .paths import DATA, RUNS, require_base
from .verifier import is_correct


def outcome_math_reward_func(completions, target_numbers, **kwargs):
    """Единица за корректное выражение, ноль во всех остальных случаях."""
    return [
        float(is_correct(text, target))
        for text, target in zip(completions, target_numbers, strict=True)
    ]


def train():
    source = require_base()
    output_dir = RUNS / "grpo"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def format_prompt(row):
        messages = [m for m in row["messages"] if m["role"] != "assistant"]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt}

    dataset = load_dataset("json", data_files=str(DATA / "train_id.jsonl"), split="train")
    dataset = dataset.map(format_prompt, remove_columns=["messages", "cards"])
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16, low_cpu_mem_usage=False)
    args = GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=2e-6,
        num_train_epochs=3,
        logging_steps=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_generations=16,
        generation_batch_size=16,
        max_completion_length=512,
        temperature=0.9,
        top_p=0.95,
        beta=0.0,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        use_vllm=False,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[outcome_math_reward_func],
        args=args,
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(output_dir / "final")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    train()
