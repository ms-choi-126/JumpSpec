"""``train.sh verify``: it hashes the corpus it is told to, against the manifest of the run's config."""

import json
import shutil

import numpy as np
import pytest

from _train_worker import tiny_cfg, write_corpus_manifest, write_shards
from jumpspec.train.provenance import corpus_sha256, verify_run


def test_verify_reads_the_copy_it_is_given(tmp_path):
    data = tmp_path / "data"
    write_shards(data / "train", 24, 1)
    write_shards(data / "heldout", 4, 2)
    write_corpus_manifest(data, 6)
    cfg = tiny_cfg(data, steps=6, corpus_check="corpus600k")
    cfg["corpus_manifest_sha256"] = corpus_sha256(cfg)
    config = tmp_path / "epoch1.json"
    config.write_text(json.dumps(cfg))
    copy = tmp_path / "copy"
    shutil.copytree(data, copy)
    assert str(data) in verify_run(config) and str(copy) in verify_run(config, str(copy))

    shard = next((copy / "train").glob("*.ids.npy"))
    np.save(shard, np.load(shard)[::-1])
    verify_run(config)
    with pytest.raises(ValueError, match="sha256"):
        verify_run(config, str(copy))
    write_corpus_manifest(copy, 6)                          # another corpus with a manifest of its own
    with pytest.raises(ValueError, match="not the manifest"):
        verify_run(config, str(copy))
