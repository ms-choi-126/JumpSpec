"""The verdicts of integrations/sglang/check.py, without a server."""
import importlib.util
import pathlib
import sys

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
    assert not CHECK.judge(_answer([5, 1, 7]), same, [0.0] * 3, {1})[1]          # went on after a stop token
    assert not CHECK.judge(_answer([5, 6, 7], rounds=0), same, [0.0] * 3, {1})[1]          # the drafter never ran


def _scores(best, chosen):
    server = object.__new__(CHECK.Server)
    server.log = "server.log"
    server.post = lambda body: {"meta_info": {"input_token_logprobs": [[c, t, None] for c, t in zip(chosen, (5, 6))],
                                              "input_top_logprobs": [[[b, 9, None]] for b in best]}}
    return server.gaps([1, 2], [5, 6])


@pytest.mark.parametrize("bad", [None, float("nan"), float("-inf")])
def test_a_score_that_is_not_finite_ends_the_check(bad):
    """Whichever server's answer it is for: without its score there is nothing to compare."""
    assert _scores([-0.5, -1.0], [-0.5, -1.25]) == [0.0, 0.25]
    for best, chosen in (([-0.5, bad], [-0.5, -1.0]), ([-0.5, -1.0], [-0.5, bad])):
        with pytest.raises(SystemExit, match="token 1 .* not finite"):
            _scores(best, chosen)


@pytest.mark.parametrize("option", ["--max-running-requests-cap", "--pp-max-micro-batch-size=1", "--max-running",
                                    "--speculative-draft-model-revision=v1", "--speculative-draft-model-rev"])
def test_an_option_that_changes_the_comparison_is_refused(monkeypatch, capsys, option):
    monkeypatch.setattr(sys, "argv", ["check.py", "--adapter", "a", "--", option, "1"])
    with pytest.raises(SystemExit):
        CHECK.main()
    assert "would change what is compared" in capsys.readouterr().err


def test_the_revision_picks_the_adapter_that_is_served(monkeypatch, tmp_path, capsys):
    """Resolved once: both the comparison and the server get the folder of that revision."""
    import types
    asked = []

    def resolve(path, *, revision=None):
        asked.append((path, revision))
        raise KeyboardInterrupt                     # before anything is downloaded

    for name, attributes in {"huggingface_hub": {"snapshot_download": None},
                             "sglang.srt.speculative.jumpspec_checkpoint": {"resolve_jumpspec_path": resolve},
                             "transformers": {"AutoTokenizer": None, "GenerationConfig": None}}.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("sglang", "sglang.srt", "sglang.srt.speculative"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(CHECK.signal, "signal", lambda *_: None)
    for extra, revision in (([], None), (["--adapter-revision", "v1"], "v1")):
        monkeypatch.setattr(sys, "argv", ["check.py", "--adapter", "org/adapter", "--logs", str(tmp_path / "logs"), *extra])
        with pytest.raises(KeyboardInterrupt):
            CHECK.main()
        assert asked.pop() == ("org/adapter", revision)
    monkeypatch.setattr(sys, "argv", ["check.py", "--adapter", str(tmp_path), "--adapter-revision", "v1"])
    with pytest.raises(SystemExit):
        CHECK.main()
    assert "--adapter is a folder" in capsys.readouterr().err
