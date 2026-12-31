"""Code blocks in docs/recipes.md must be syntactically valid Python (no third-party imports)."""
import ast
import re
from pathlib import Path

RECIPES = Path(__file__).resolve().parents[1] / "docs" / "recipes.md"
FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _blocks():
    return FENCE.findall(RECIPES.read_text(encoding="utf-8"))


def test_recipes_page_has_python_blocks():
    assert len(_blocks()) >= 3


def test_recipe_blocks_parse():
    for i, src in enumerate(_blocks()):
        try:
            ast.parse(src)
        except SyntaxError as e:  # pragma: no cover - failure path
            raise AssertionError(f"docs/recipes.md python block {i} does not parse: {e}") from e


def test_each_block_defines_a_strategy_and_runs_a_study():
    for src in _blocks():
        assert "@study.strategy" in src and "study.run(" in src
