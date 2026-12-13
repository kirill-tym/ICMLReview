"""Общий этап SFT на двух правилах и отдельная ветка SFT на ID."""

import argparse

from .paths import DATA, QWEN, RUNS, require_base


def train(stage):
    mixed = stage == "base"
    source = QWEN if mixed else require_base()
    dataset_path = DATA / ("train_mixed_sft.jsonl" if mixed else "train_id.jsonl")
    output_dir = RUNS / stage

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(source)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    dataset = load_dataset("json", data_files=str(dataset_path), split="train")
    dataset = dataset.map(
        lambda row: {"text": tokenizer.apply_chat_template(row["messages"], tokenize=False)},
        num_proc=4,
    )

    args = SFTConfig(
        output_dir=str(output_dir),
        dataset_text_field="text",
        max_length=512,
        num_train_epochs=1 if mixed else 5,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=31,
        logging_steps=10 if mixed else 20,
        save_strategy="epoch",
        save_total_limit=None if mixed else 3,
        bf16=torch.backends.mps.is_available() or torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=True,
        dataloader_pin_memory=False,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset, args=args)
    trainer.train()
    trainer.save_model(str(output_dir / "final"))
    tokenizer.save_pretrained(output_dir / "final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["base", "sft"], help="base — общая модель, sft — ID-ветка")
    train(parser.parse_args().stage)
