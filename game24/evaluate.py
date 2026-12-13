"""Сравнение моделей на одних и тех же задачах ID и OOD."""

import argparse
import json
from itertools import islice

from .paths import DATA, QWEN, RUNS
from .verifier import extract_answer, is_correct

MODELS = {"qwen": QWEN, **{stage: RUNS / stage / "final" for stage in ("base", "sft", "grpo")}}


def load_tasks(split, limit):
    path = DATA / f"test_{split}.jsonl"
    with path.open(encoding="utf-8") as file:
        tasks = [json.loads(line) for line in islice(file, limit)]
    if not tasks:
        raise ValueError(f"Пустая выборка {path}")
    return tasks


def generate_answer(model, tokenizer, messages):
    prompt = tokenizer.apply_chat_template(
        [m for m in messages if m["role"] != "assistant"],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False,
    )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)


def evaluate(name, datasets, examples):
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = (
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )
    tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=torch.bfloat16).to(device)
    model.eval()

    scores = []
    with torch.inference_mode():
        for split, tasks in datasets.items():
            correct = 0
            for i, row in enumerate(tqdm(tasks, desc=f"{name} · {split}")):
                prediction = generate_answer(model, tokenizer, row["messages"])
                passed = is_correct(prediction, row["target_numbers"])
                correct += passed
                if i < examples:
                    reference = extract_answer(row["messages"][-1]["content"])
                    print(f"\n{row['messages'][1]['content']}\nЭталон: {reference}")
                    print(f"Ответ модели ({'верно' if passed else 'ошибка'}): {prediction.strip()}")
            scores.append(f"{100 * correct / len(tasks):.2f}% ({correct}/{len(tasks)})")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    parser.add_argument("--limit", type=int, help="Сколько первых задач взять из каждого теста")
    parser.add_argument(
        "--examples", type=int, default=0, help="Сколько ответов показать на каждом тесте"
    )
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or args.examples < 0:
        parser.error("Укажите положительный --limit и неотрицательный --examples")
    for name in args.models:
        if name != "qwen" and not MODELS[name].is_dir():
            parser.error(f"Для {name} нужен локальный чекпоинт в {MODELS[name]}")

    datasets = {"ID": load_tasks("id", args.limit), "OOD": load_tasks("ood", args.limit)}
    rows = [(name, *evaluate(name, datasets, args.examples)) for name in args.models]
    if args.limit is not None:
        print(f"Пробная оценка, до {args.limit} задач на выборку.")
    print(f"{'Модель':<10} {'ID':>20} {'OOD':>20}")
    for name, id_score, ood_score in rows:
        print(f"{name:<10} {id_score:>20} {ood_score:>20}")


if __name__ == "__main__":
    main()
