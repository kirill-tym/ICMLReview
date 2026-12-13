"""Проверка эталонных решений и пересечений выборок без ML-зависимостей."""

import json
from collections import Counter

from .paths import DATA
from .verifier import is_correct

RULES = {
    "ID": {"J": 10, "Q": 10, "K": 10},
    "OOD": {"J": 11, "Q": 12, "K": 13},
}
TRAIN = ("train_id", "train_id_sft", "train_mixed_sft")
TEST = ("test_id", "test_ood")


def validate(row):
    system, user, answer = row["messages"]
    if [system["role"], user["role"], answer["role"]] != ["system", "user", "assistant"]:
        raise ValueError("Неверный порядок сообщений")

    cards = row["cards"]
    target = row["target_numbers"]
    for rule, faces in RULES.items():
        rules = ", ".join(f"{face} = {number}" for face, number in faces.items())
        if user["content"] == f"Make 24 using these cards: {', '.join(cards)}. Rules: {rules}.":
            break
    else:
        raise ValueError("Условие не соответствует картам или правилам")

    values = [faces[c] if c in faces else int(c) for c in cards]
    if sorted(values) != sorted(target) or not is_correct(answer["content"], target):
        raise ValueError("Неверные значения карт или эталонный ответ")
    return rule, tuple(sorted(cards)), tuple(sorted(target))


def inspect_split(path):
    counts = Counter()
    tasks, numbers = set(), []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                rule, cards, values = validate(json.loads(line))
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path.name}:{line_number} — {error}") from error
            counts[rule] += 1
            tasks.add((rule, cards))
            numbers.append(values)
    if not counts:
        raise ValueError(f"Пустая выборка {path.name}")
    return counts, tasks, numbers


def main():
    train_tasks, train_numbers = set(), set()
    print(f"{'Выборка':<18} {'Строк':>7} {'ID':>7} {'OOD':>7} {'Задач':>7}")
    for split in TRAIN + TEST:
        counts, tasks, numbers = inspect_split(DATA / f"{split}.jsonl")
        print(f"{split:<18} {counts.total():>7} {counts['ID']:>7} {counts['OOD']:>7} {len(tasks):>7}")
        if split in TRAIN:
            train_tasks.update(tasks)
            train_numbers.update(numbers)
        else:
            if overlap := tasks & train_tasks:
                raise ValueError(
                    f"{split} совпадает с обучением по картам и правилу в {len(overlap)} задачах"
                )
            shared = sum(row in train_numbers for row in numbers)
            print(
                f"  Совпадения с обучением по картам и правилу: 0. По числам: {shared}/{len(numbers)}."
            )

    print("Все эталонные ответы верны. Порядок карт при сравнении не учитывается.")


if __name__ == "__main__":
    main()
