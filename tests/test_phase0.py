import json
import math

import numpy as np
import torch

from src.smoke_check import run_smoke
from src.utils import SEED, env_info, get_device, save_env_info, set_seed


def test_seed_torch_reproducible():
    set_seed(42); a = torch.rand(5)
    set_seed(42); b = torch.rand(5)
    assert torch.equal(a, b)


def test_seed_numpy_reproducible():
    set_seed(42); a = np.random.rand(5)
    set_seed(42); b = np.random.rand(5)
    assert np.array_equal(a, b)


def test_device_is_cpu():
    assert get_device().type == "cpu"


def test_env_info_keys_and_versions():
    info = env_info()
    assert info["seed"] == SEED
    assert info["device"] == "cpu"
    for pkg in ["torch", "torchvision", "numpy", "scikit-learn"]:
        assert info["packages"][pkg]


def test_save_env_info_roundtrip(tmp_path):
    p = save_env_info(tmp_path / "sub" / "env.json")
    assert json.loads(p.read_text(encoding="utf-8"))["seed"] == SEED


def test_smoke_step_valid():
    r = run_smoke()
    assert r["logits_shape"] == (16, 10)
    assert r["grads_finite"]
    assert math.isfinite(r["loss_first"]) and math.isfinite(r["loss_last"])
    assert r["loss_last"] < r["loss_first"]


def test_smoke_deterministic():
    assert run_smoke()["loss_first"] == run_smoke()["loss_first"]
