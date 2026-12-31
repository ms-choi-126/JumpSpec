"""The exported folder holds every trained tensor unchanged, under the names the server reads."""

import json

import pytest
import torch
from safetensors.torch import load_file

from jumpspec.model.jumpspec import save_adapters
from jumpspec.train.export import export
from test_jumpspec_step import make_model


def test_export(tmp_path):
    model = make_model("scan")
    save_adapters(model, tmp_path / "adapters.pt",
                  extra={"config": {"lr": 1.0, "train_data": "/private/path"}, "step": 7,
                         "guard": {"lr_scale": 0.7, "rollbacks": [{"alarm_step": 5, "to_step": 2, "lr_scale": 0.7, "from": {
                             "ckpt": "/private/path"}}]}})
    cfg = export(tmp_path, tmp_path / "out")
    assert cfg == json.loads((tmp_path / "out/jumpspec_config.json").read_text())
    assert cfg["draft_start_layer"] == model.join_layer and cfg["num_hidden_layers"] == model.n
    assert cfg["block_size"] == model.block and cfg["lora_scale"] == model.alpha / model.rank

    left = load_file(tmp_path / "out/model.safetensors")
    head = {f"readouts.{model.n - 1}.weight": "readout", f"writes.{model.n - 1}.weight": "write"}
    for name, value in model.trainable().items():
        if name.startswith("refine_head."):
            name = name.removeprefix("refine_head.")
            name = "head." + head.get(name, name.removesuffix(".weight"))
        name = name.removeprefix("target.").replace("bonus_projection.", "bonus.")
        assert torch.equal(left.pop(name), value.detach()), name
    assert sorted(left) == ["head.basis.check_codes", "head.basis.check_tokens", "head.basis.directions",
                            "head.basis.mean", "head.basis.values"]

    record = json.loads((tmp_path / "out/training.json").read_text())
    assert record["step"] == 7 and record["config"] == {"lr": 1.0}
    assert record["lr_scale"] == 0.7 and record["rollbacks"] == [{"alarm_step": 5, "to_step": 2, "lr_scale": 0.7}]
    with pytest.raises(FileExistsError):
        export(tmp_path, tmp_path / "out")


def test_a_value_that_is_not_finite_is_refused(tmp_path):
    model = make_model("scan")
    with torch.no_grad():
        model.slot_embed[0, 0] = float("nan")
    save_adapters(model, tmp_path / "adapters.pt")
    with pytest.raises(ValueError, match="slot_embed"):
        export(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_scale_that_is_not_finite_is_refused(tmp_path):
    save_adapters(make_model("scan"), tmp_path / "adapters.pt")
    state = torch.load(tmp_path / "adapters.pt", weights_only=True)
    state["meta"]["alpha"] = float("inf")
    torch.save(state, tmp_path / "adapters.pt")
    with pytest.raises(ValueError, match="alpha"):
        export(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_adapter_of_another_step_is_refused(tmp_path):
    ck = tmp_path / "ckpt-00000004"
    ck.mkdir()
    save_adapters(make_model("scan"), ck / "adapters.pt", extra={"step": 2})
    with pytest.raises(ValueError, match="step 2"):
        export(ck, tmp_path / "out")
    save_adapters(make_model("scan"), ck / "adapters.pt", extra={"step": 4})
    export(ck, tmp_path / "out")
