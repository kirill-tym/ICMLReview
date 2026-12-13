"""Генерация решаемых задач Game 24 и эталонных ответов."""

import argparse
import itertools
import json
import random
from fractions import Fraction
from pathlib import Path

from .paths import DATA

SYSTEM_PROMPT = """You are an expert arithmetic solver. Your task is to reach the number 24 using the exact 4 values assigned to the given cards. You can use +, -, *, /, and parentheses. Each value must be used exactly once.

Respond in the following format:
<think>
Step by step reasoning about arithmetic combinations...
</think>
<answer>
(expression that equals 24)
</answer>"""


def solve_24(numbers):
    """Ищет хотя бы одно решение для 4 чисел и возвращает кортеж (шаги, формула)."""

    def helper(state):
        if len(state) == 1:
            val, expr, steps = state[0]
            if val == 24:
                return steps, expr
            return None

        for i in range(len(state)):
            for j in range(len(state)):
                if i == j:
                    continue
                val1, expr1, steps1 = state[i]
                val2, expr2, steps2 = state[j]

                next_state_base = [state[k] for k in range(len(state)) if k != i and k != j]

                ops = [
                    ("+", val1 + val2, f"{val1} + {val2} = {val1 + val2}"),
                    ("-", val1 - val2, f"{val1} - {val2} = {val1 - val2}"),
                    ("*", val1 * val2, f"{val1} * {val2} = {val1 * val2}"),
                ]
                if val2 != 0:
                    ops.append(("/", val1 / val2, f"{val1} / {val2} = {val1 / val2}"))

                for op, new_val, step_str in ops:
                    new_expr = f"({expr1} {op} {expr2})"
                    new_state = next_state_base + [(new_val, new_expr, steps1 + steps2 + [step_str])]
                    result = helper(new_state)
                    if result:
                        return result
        return None

    initial_state = [(Fraction(n), str(n), []) for n in numbers]
    return helper(initial_state)


def make_example(cards, numbers, rules, solution):
    steps, expression = solution
    reasoning = "\n".join([*steps, "Result is 24."])
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Make 24 using these cards: {', '.join(cards)}. {rules}"},
            {
                "role": "assistant",
                "content": f"<think>\n{reasoning}\n</think>\n<answer>\n{expression}\n</answer>",
            },
        ],
        "target_numbers": numbers,
        "cards": cards,
    }


def multiply_dataset(base_data, target_count=10_000):
    """Меняет порядок карт в условии, сохраняя эталонное решение."""
    augmented = list(base_data)
    seen = {tuple(row["cards"]) for row in base_data}
    attempts = 0
    while base_data and len(augmented) < target_count and attempts < target_count * 10:
        for row in base_data:
            if len(augmented) >= target_count:
                break
            attempts += 1
            cards = row["cards"].copy()
            random.shuffle(cards)
            if tuple(cards) in seen:
                continue
            seen.add(tuple(cards))
            system, user, answer = row["messages"]
            prompt = user["content"].replace(", ".join(row["cards"]), ", ".join(cards))
            augmented.append(
                {
                    **row,
                    "messages": [system, {"role": "user", "content": prompt}, answer],
                    "cards": cards,
                }
            )
    return augmented


def generate_dataset(output_dir=DATA):
    faces = {11: "J", 12: "Q", 13: "K"}
    all_id_data, all_ood_data = [], []
    random.seed(42)

    for combo in itertools.combinations_with_replacement(range(1, 14), 4):
        values = list(combo)
        random.shuffle(values)
        cards = [faces.get(value, str(value)) for value in values]

        id_values = [min(value, 10) for value in values]
        if solution := solve_24(id_values):
            all_id_data.append(
                make_example(cards, id_values, "Rules: J = 10, Q = 10, K = 10.", solution)
            )

        if any(value in faces for value in values) and (solution := solve_24(values)):
            all_ood_data.append(make_example(cards, values, "Rules: J = 11, Q = 12, K = 13.", solution))

    # Разделяем задачи до перестановок, чтобы варианты одного условия не попали в тест.
    random.shuffle(all_id_data)
    random.shuffle(all_ood_data)

    split_id_idx = int(len(all_id_data) * 0.8)
    train_id = all_id_data[:split_id_idx]
    test_id = all_id_data[split_id_idx:]

    target_test_ood = 250
    split_ood_idx = max(0, len(all_ood_data) - target_test_ood)
    train_ood = all_ood_data[:split_ood_idx]
    test_ood = all_ood_data[split_ood_idx:]

    # Число уникальных перестановок может быть меньше заданного лимита.
    train_id_sft = multiply_dataset(train_id, target_count=10000)
    train_ood_sft = multiply_dataset(train_ood, target_count=10000)

    train_mixed_sft = train_id_sft + train_ood_sft
    random.shuffle(train_mixed_sft)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("train_id", train_id),
        ("train_id_sft", train_id_sft),
        ("train_mixed_sft", train_mixed_sft),
        ("test_id", test_id),
        ("test_ood", test_ood),
    ):
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{path.name:<23} {len(rows):>5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA, help="Каталог для пяти файлов JSONL")
    generate_dataset(parser.parse_args().output_dir)
