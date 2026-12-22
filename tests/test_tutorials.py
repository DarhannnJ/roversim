"""Уроки из docs/tutorials: каждый блок кода должен выполняться как написано.

Блоки одного урока выполняются подряд в общем пространстве имён, как в блокноте.
После них проверяется, что результат соответствует тому, чему учит урок.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"


def run_lesson(name: str) -> dict:
    text = (TUTORIALS / name).read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)
    assert blocks, f"{name}: no code blocks"
    namespace: dict = {"__name__": "lesson"}
    for index, block in enumerate(blocks, 1):
        exec(compile(block, f"{name}, block {index}", "exec"), namespace)
    return namespace


def test_drive_and_sense():
    lesson = run_lesson("01-drive-and-sense.md")
    assert 0.001 < lesson["errors"][-1] < 1.0           # одометрия дрейфует, но не разваливается
    assert lesson["contacts"] == 0 and lesson["distance"] > 5.0


def test_map_and_plan():
    lesson = run_lesson("02-map-and-plan.md")
    assert lesson["unknown"] > lesson["free"] > lesson["occupied"] > 0
    assert lesson["length"](lesson["theta_path"]) <= lesson["length"](lesson["astar_path"]) + 1e-6
    assert len(lesson["theta_path"]) < len(lesson["astar_path"])
    assert lesson["result"].success and lesson["error"] < 0.1


def test_reinforcement_learning():
    pytest.importorskip("gymnasium")
    lesson = run_lesson("03-reinforcement-learning.md")
    assert lesson["hint_score"][0] >= 0.8 > lesson["random_score"][0]
    assert lesson["hint_score"][1] > lesson["random_score"][1]
    assert lesson["finished"] > 0
