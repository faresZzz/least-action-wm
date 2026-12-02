"""The J1 and J1-bis tables count *held* episodes (reports/j1_analyse/tables.md, reports/j1bis_analyse/tables.md).

The count is checked on the real functions and on a defective one that counts every episode reaching the goal box.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


J1, J1BIS = _load("j1_analyse"), _load("j1bis_analyse")


def episodes(seeds):
    """Seed 0: three episodes reach the box, one of them stays in it. Other seeds: none."""
    E = {("a0q", s, "k"): {"ms": [dict(lifted=False, held=False)] * 3} for s in seeds}
    E[("a0q", seeds[0], "k")] = {"ms": [dict(lifted=True, held=True), dict(lifted=True, held=False),
                                        dict(lifted=True, held=False)]}
    return E


def check(count, seeds):
    E = episodes(seeds)
    rest = [0] * (len(seeds) - 1)
    assert count(E, "a0q", "k") == [1] + rest
    assert count(E, "a0q", "k", what="lifted") == [3] + rest


@pytest.mark.parametrize("module", [J1, J1BIS], ids=["j1", "j1bis"])
def test_count_real(module):
    check(module.count, module.SEEDS)


def test_count_lifted_mutant():
    def count_lifted(E, arm, k, what="held"):
        return [sum(m["lifted"] for m in E[(arm, s, k)]["ms"]) for s in J1.SEEDS]

    with pytest.raises(AssertionError):
        check(count_lifted, J1.SEEDS)
