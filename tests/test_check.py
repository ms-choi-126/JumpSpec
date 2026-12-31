"""The verdicts of integrations/sglang/check.py, without a server."""
import importlib.util
import math
import pathlib

import pytest

PATH = pathlib.Path(__file__).parents[1] / "integrations/sglang/check.py"
SPEC = importlib.util.spec_from_file_location("sglang_check", PATH)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def _answer(ids, rounds=1):
    return {"ids": ids, "budget": len(ids), "meta": {"finish_reason": {"type": "length"}, "spec_verify_ct": rounds}}


@pytest.mark.parametrize("value,own,verdict", [
    (1.4, 9.0, 0), (1.5, 0.0, 0),                       # within the limit, whatever the target does
    (1.6, 0.0, 1), (1.6, 1.5, 1), (20.0, 1.6, 1),       # only JumpSpec is above it, or far more than the target
    (1.78, 1.78, 2), (1.9, 1.6, 2)])
def test_a_gap_that_the_target_has_too_is_undecided(value, own, verdict):
    assert CHECK.compare(value, own, 1.5) == verdict


def test_judge():
    same = _answer([5, 6, 7])
    assert CHECK.judge(same, same, [0.0, 0.0, 0.2], {1}) == ("same", True, 0.2)
    assert CHECK.judge(_answer([5, 8, 7]), same, [0.0, 0.1, 0.0], {1}) == ("near tie at 1", True, 0.1)
    assert CHECK.judge(same, same, [0.0, 1.78, 0.0], {1}) == ("over the limit at 1", True, 1.78)
    assert not CHECK.judge(same, same, [0.0, math.nan, 0.0], {1})[1]
    assert not CHECK.judge(_answer([5, 1, 7]), same, [0.0] * 3, {1})[1]          # went on after a stop token
    assert not CHECK.judge(_answer([5, 6, 7], rounds=0), same, [0.0] * 3, {1})[1]          # the drafter never ran
