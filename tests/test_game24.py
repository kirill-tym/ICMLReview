"""Быстрые тесты без PyTorch и загрузки моделей."""

import unittest
from unittest.mock import MagicMock

from game24.check_data import inspect_split, validate
from game24.evaluate import generate_answer, load_tasks
from game24.generate import solve_24
from game24.paths import DATA
from game24.train_grpo import outcome_math_reward_func
from game24.verifier import is_correct


class VerifierTests(unittest.TestCase):
    def test_accepts_alternative_solutions(self):
        numbers = [2, 9, 3, 10]
        for expr in ("(2 + 9) + (3 + 10)", "(9 + 3) + (10 + 2)"):
            with self.subTest(expr=expr):
                self.assertTrue(is_correct(f"<answer>\n{expr}\n</answer>", numbers))

    def test_repeated_numbers_and_fractions(self):
        self.assertTrue(is_correct("<answer>8 / (3 - 8 / 3)</answer>", [3, 3, 8, 8]))
        self.assertFalse(is_correct("<answer>8 / (3 - 8 / 3)</answer>", [3, 8, 8, 8]))

    def test_rejects_invalid_answers(self):
        for text in (
            "2 + 9 + 3 + 10",
            "<answer>24</answer>",
            "<answer>2 * 9 + 3 + 10</answer>",
            "<answer>2 + 9 + 3 + 10 + 0</answer>",
            "<answer>sum([2, 9, 3, 10])</answer>",
            "<answer>2 + (9 + 3 + 10</answer>",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_correct(text, [2, 9, 3, 10]))

    def test_rejects_illegal_operations(self):
        for expr, numbers in [
            ("9 / (3 - 3) + 10", [9, 3, 3, 10]),
            ("2 ** 3 + 6 + 10", [2, 3, 6, 10]),
            ("9 // 2 + 10 + 10", [9, 2, 10, 10]),
        ]:
            with self.subTest(expr=expr):
                self.assertFalse(is_correct(f"<answer>{expr}</answer>", numbers))

    def test_reward_is_binary(self):
        answers = ["<answer>2+9+3+10</answer>", "<think>...</think><answer>2*9+3+10</answer>"]
        self.assertEqual(outcome_math_reward_func(answers, [[2, 9, 3, 10]] * 2), [1.0, 0.0])


class DataTests(unittest.TestCase):
    def test_solver(self):
        _, expr = solve_24([2, 9, 3, 13])
        self.assertTrue(is_correct(f"<answer>{expr}</answer>", [2, 9, 3, 13]))
        self.assertIsNone(solve_24([1, 1, 1, 1]))

    def test_readme_pair(self):
        for split, line, king in [("id", 125, 10), ("ood", 48, 13)]:
            row = load_tasks(split, line)[-1]
            self.assertEqual(row["cards"], ["2", "9", "3", "K"])
            self.assertEqual(row["target_numbers"], [2, 9, 3, king])
            self.assertEqual(validate(row)[0], split.upper())

    def test_reference_answer_is_not_part_of_the_prompt(self):
        messages = load_tasks("id", 1)[0]["messages"]
        model, tokenizer = MagicMock(), MagicMock()
        generate_answer(model, tokenizer, messages)
        tokenizer.apply_chat_template.assert_called_once_with(
            messages[:2], tokenize=False, add_generation_prompt=True
        )
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

    def test_detects_wrong_rule(self):
        row = load_tasks("id", 1)[0]
        row["messages"][1]["content"] = row["messages"][1]["content"].replace("J = 10", "J = 11")
        with self.assertRaises(ValueError):
            validate(row)

    def test_splits(self):
        counts, train, numbers = inspect_split(DATA / "train_mixed_sft.jsonl")
        self.assertEqual(counts, {"ID": 10000, "OOD": 9642})
        train_numbers = set(numbers)
        for split, size, shared in [("id", 248, 180), ("ood", 250, 0)]:
            counts, tasks, numbers = inspect_split(DATA / f"test_{split}.jsonl")
            self.assertEqual(counts, {split.upper(): size})
            self.assertTrue(train.isdisjoint(tasks))
            self.assertEqual(sum(n in train_numbers for n in numbers), shared)


if __name__ == "__main__":
    unittest.main()
