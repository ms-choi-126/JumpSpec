"""train.sh on a CPU with a tiny target: order of the steps, a start without a checkpoint, and the export."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from _train_worker import tiny_cfg, tiny_target, write_corpus_manifest, write_shards
from jumpspec.model.hybrid import save_hf_snapshot
from jumpspec.train import make_configs as MC
from jumpspec.train.trainer import lock_run

SCRIPT = Path(__file__).resolve().parents[1] / "train.sh"


@pytest.fixture
def sh(tmp_path, monkeypatch):
    monkeypatch.setenv("JUMPSPEC_TEST_MODE", "1")
    data, run = tmp_path / "data", tmp_path / "run"
    save_hf_snapshot(tiny_target(), tmp_path / "snap")
    write_shards(data / "train", 16, seed=1)
    write_shards(data / "heldout", 4, seed=2)
    write_corpus_manifest(data, steps=4)
    (tmp_path / "recipe.json").write_text(json.dumps(dict(tiny_cfg(data), name="tiny", corpus_check="corpus600k")))
    MC.main(["--template", str(tmp_path / "recipe.json"), "--target-snapshot", str(tmp_path / "snap"),
             "--train-data", str(data / "train"), "--heldout-data", str(data / "heldout"),
             "--out-dir", str(run / "configs")])
    # torchrun with an address, because the host name does not resolve on every machine
    py = tmp_path / "py"
    py.write_text(f"""#!/bin/bash
if [[ "$1 $2" == "-m torch.distributed.run" ]]; then
  shift 2; exec {sys.executable} -m torch.distributed.run --local-addr 127.0.0.1 "$@"
fi
exec {sys.executable} "$@"
""")
    py.chmod(0o755)

    def step(*args, **env):
        base = {"RUN": "run", "PY": str(py), "NPROC": "1", "JUMPSPEC_SPEED": "off", "JUMPSPEC_ALLOW_CPU": "1",
                "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"}
        r = subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, env=dict(os.environ, **(base | env)),
                           capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout + r.stderr
    return step, run


def test_usage(sh):
    step, _ = sh
    assert step()[0] == step("other")[0] == step("epoch1", RUN="")[0] == 2


def test_steps_in_order(sh):
    step, run = sh
    code, text = step("epoch2_3")
    assert code == 1 and "epoch1 has not finished" in text and not (run / "epoch2_3").exists()

    # an earlier start that was killed before its first checkpoint was complete
    (run / "epoch1" / "ckpt-00000002.tmp").mkdir(parents=True)
    (run / "epoch1" / "ckpt-00000002.tmp" / "trainer.pt").write_bytes(b"partial")
    (run / "epoch1" / "metrics.jsonl").write_text(json.dumps({"step": 1}) + "\n")
    code, text = step("epoch1")
    assert code == 0, text
    assert (run / "epoch1" / "ckpt-00000004" / "trainer.pt").exists()
    assert '"event": "restart"' in (run / "epoch1" / "metrics.jsonl").read_text()

    code, text = step("export")
    assert code == 1 and "epoch2_3 has not finished" in text
    (run / "epoch2_3" / "ckpt-00000006.backup2").mkdir(parents=True)                # a copy is no checkpoint to resume
    (run / "epoch2_3" / "ckpt-00000006.backup2" / "trainer.pt").write_bytes(b"mine")
    code, text = step("epoch2_3")
    assert code == 0, text
    code, text = step("export")
    assert code == 0 and (run / "adapter" / "model.safetensors").exists(), text
    code, text = step("export")
    assert code == 1 and "Move it away" in text


def test_smoke_can_be_repeated(sh):
    step, _ = sh
    for _ in range(2):
        code, text = step("smoke")
        assert code == 0, text


def test_one_run_per_directory(sh):
    step, run = sh
    held = lock_run(run / "smoke")
    code, text = step("smoke")
    held.close()
    assert code != 0 and "another trainer is running" in text


def test_lock_that_does_not_hold(tmp_path, monkeypatch):
    """On another node the lock may succeed although a trainer runs: a fresh log refuses, an old one does not."""
    lock_run(tmp_path).close()
    (tmp_path / "metrics.jsonl").write_text("{}\n")
    lock_run(tmp_path).close()                      # the same host: the lock is enough
    (tmp_path / ".lock").write_text("another-node")
    with pytest.raises(FileExistsError, match="another-node wrote"):
        lock_run(tmp_path)
    os.utime(tmp_path / "metrics.jsonl", (0, 0))
    lock_run(tmp_path).close()
