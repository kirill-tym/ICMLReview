"""Одно правило для награды GRPO, проверки данных и оценки моделей."""

import ast
import math
import operator
import re

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def extract_answer(text):
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def is_correct(text, target_numbers):
    """Проверяет четыре числа с учётом повторений и значение выражения."""
    expression = extract_answer(text)
    if not expression or not re.fullmatch(r"[0-9\s+*/()-]+", expression):
        return False

    numbers = []

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            numbers.append(node.value)
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](value(node.left), value(node.right))
        raise ValueError("Разрешены только целые числа и операции +, -, *, /")

    try:
        result = value(ast.parse(expression, mode="eval").body)
    except (ArithmeticError, RecursionError, SyntaxError, ValueError):
        return False

    return (
        len(numbers) == 4
        and sorted(numbers) == sorted(target_numbers)
        and math.isclose(result, 24.0, abs_tol=1e-5)
    )
