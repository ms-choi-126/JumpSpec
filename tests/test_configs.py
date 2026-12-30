"""make_configs: the released recipe, a corpus marked smoke-only, configs left by another corpus."""

import json

import pytest

from _train_worker import tiny_cfg, tiny_target, write_corpus_manifest, write_shards
from jumpspec.model.hybrid import save_hf_snapshot
from jumpspec.train import make_configs as MC
from jumpspec.train.trainer import epochs_config, lr_at, validate


RELEASED = {'name': 'jumpspec_qwen3.8_27b',
 'target_snapshot': '<set by make_configs>',
 'target_revision': '37561816e66b5b9153b1b64c10968c18c1e6f4a0',
 'train_data': '<set by make_configs>',
 'heldout_data': '<set by make_configs>',
 'steps': '<set by make_configs>',
 'grad_clip': 10.0,
 'k': 32,
 'block': 15,
 'max_block': 16,
 'rank': 128,
 'alpha': 90.50966799187809,
 'late_bonus_rank': 64,
 'targets': ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj',
             'up_proj', 'down_proj'],
 'gdn_mode': 'scan',
 'anchors': 512,
 'seqs_per_step': 32,
 'max_len': 4096,
 'mask_chunk': 64,
 'propose_chunk': 128,
 'tail_chunk': 128,
 'lr': 0.0002,
 'warmup_steps': 200,
 'min_lr_ratio': 0.0,
 'betas': [0.9, 0.999],
 'adam_eps': 1e-08,
 'weight_decay': 0.0,
 'lora_plus_ratio': 16.0,
 'hc_forks': 1,
 'hc_fork_weight': 1.0,
 'r_lc_topk': 16,
 'r_lc_rank': 1024,
 'r_lc_message': 512,
 'r_lc_readout_init': 'pca',
 'r_lc_lr': 0.0004,
 'r_lc_refine_weight': 2.262235,
 'r_lc_mass_threshold': 0.0001,
 'loss_form': 'drv',
 'drv_temperature_mix': [0.5, 0.5],
 'drv_accept_topk': 16,
 'drv_t1_term': 'soft_ce',
 'seed': 20260923,
 'dtype': 'bfloat16',
 'context_gdn': 'auto',
 'checkpoint_steps': [],
 'ckpt_every': 250,
 'keep_last': 3,
 'eval_every': 1000,
 'eval_rows': 32,
 'eval_anchors': 64,
 'print_every': 1,
 'guard': {'window': 10,
           'loss_rise': 1.0,
           'gnorm_factor': 5.0,
           'hits': 3,
           'lr_factor': 0.7,
           'max_rollbacks': 3}}


def test_released_recipe_is_pinned():
    recipe = json.loads(MC.RECIPE.read_text())
    recipe.pop("comment")
    assert recipe == RELEASED


def test_released_recipe_is_valid():
    recipe = dict(json.loads(MC.RECIPE.read_text()), steps=1000)
    cfg = validate(recipe)
    assert (cfg["lr"], cfg["r_lc_lr"], cfg["grad_clip"]) == (2e-4, pytest.approx(4e-4), 10.0) and cfg["guard"]
    later = validate(epochs_config(dict(recipe, checkpoint_steps=[1000]), 1000))
    assert later["steps"] == 3000 and lr_at(1200, later) == lr_at(200, cfg) == 2e-4


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("JUMPSPEC_TEST_MODE", "1")
    data = tmp_path / "data"
    save_hf_snapshot(tiny_target(), tmp_path / "snap")
    write_shards(data / "train", 16, seed=1)
    write_shards(data / "heldout", 4, seed=2)
    (tmp_path / "recipe.json").write_text(json.dumps(dict(tiny_cfg(data), name="tiny", corpus_check="corpus600k")))
    out = tmp_path / "configs"

    def run():
        MC.main(["--template", str(tmp_path / "recipe.json"), "--target-snapshot", str(tmp_path / "snap"),
                 "--train-data", str(data / "train"), "--heldout-data", str(data / "heldout"), "--out-dir", str(out)])
        return sorted(p.name for p in out.iterdir())
    return run, write_corpus_manifest(data, steps=4), out


def test_configs_of_a_corpus(make):
    run, _, out = make
    assert run() == run() == ["epoch1.json", "epoch2_3.json", "smoke.json"]
    first, later = (json.loads((out / n).read_text()) for n in ("epoch1.json", "epoch2_3.json"))
    assert first["steps"] == 4 and first["checkpoint_steps"] == [4]
    assert later["steps"] == 12 and later["checkpoint_steps"] == [4, 8, 12]
    assert first["corpus_manifest_sha256"] == later["corpus_manifest_sha256"]


def test_smoke_only_corpus_gives_only_a_smoke_config(make):
    run, manifest, _ = make
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), smoke_only=True)))
    assert run() == ["smoke.json"]


def test_configs_of_another_corpus_are_not_overwritten(make):
    run, _, out = make
    run()
    old = json.loads((out / "epoch1.json").read_text())
    (out / "epoch1.json").write_text(json.dumps(dict(old, corpus_manifest_sha256="0" * 64)))
    with pytest.raises(SystemExit, match="another corpus"):
        run()
