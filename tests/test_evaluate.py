import pytest

from colorsort.evaluate import evaluate, wilson
from colorsort.scripted import ScriptedPolicy


def test_wilson():
    assert wilson(95, 100) == pytest.approx((0.888, 0.978), abs=0.002)
    lo, hi = wilson(0, 0)
    assert (lo, hi) == (0.0, 1.0)


def test_evaluation_is_repeatable():
    a = evaluate(ScriptedPolicy(), n=6)
    assert a == evaluate(ScriptedPolicy(), n=6)
    assert a["trials"] == 6
