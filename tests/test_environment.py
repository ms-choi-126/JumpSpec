from jumpspec.train import environment as E


def test_differences_names_only_what_differs():
    assert E.differences({"torch": "2.13.0+cu130", "cuda": "13.0", "triton": "3.7.1"}) == []
    out = E.differences({"torch": "2.13.0+cu130", "cuda": "12.8", "triton": None})
    assert len(out) == 2 and "cuda 12.8" in out[0] and "triton None" in out[1]


def test_forced_precision():
    assert E.forced_precision({}) == []
    assert E.forced_precision({"CUBLAS_EMULATE_SINGLE_PRECISION": "0"}) == []
    assert E.forced_precision({"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "1"}) == ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1"]


def test_gdn_backend():
    assert E.gdn_backend("auto", "cpu") == "torch" and E.gdn_backend("auto", "cuda") == "triton"
    assert E.gdn_backend("torch", "cuda") == "torch"
