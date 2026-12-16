import jax
import numpy as np
import pytest

from openpi.shared import array_typing as at
from openpi.training import weight_loaders


def _load(monkeypatch, tmp_path, checkpoint):
    monkeypatch.setattr(weight_loaders._model, "restore_params", lambda *args, **kwargs: checkpoint)
    spec = jax.ShapeDtypeStruct((2,), np.float32)
    expected = {"action_in_proj": spec, "target_memory": {"w": spec, "b": spec}}
    params = weight_loaders.CheckpointWeightLoader(str(tmp_path)).load(expected)
    at.check_pytree_equality(expected=expected, got=params, check_shapes=True, check_dtypes=True)
    return params


def test_finetune_initializes_only_the_absent_memory(monkeypatch, tmp_path):
    weights = np.ones(2, np.float16)
    params = _load(monkeypatch, tmp_path, {"action_in_proj": weights})
    np.testing.assert_array_equal(params["action_in_proj"], weights)
    assert all(isinstance(x, jax.ShapeDtypeStruct) for x in params["target_memory"].values())

    bank = {"w": weights, "b": -weights}
    restored = _load(monkeypatch, tmp_path, {"action_in_proj": weights, "target_memory": bank})
    for name, value in bank.items():
        np.testing.assert_array_equal(restored["target_memory"][name], value)


def test_finetune_rejects_partial_memory_and_missing_backbone(monkeypatch, tmp_path):
    weights = np.ones(2, np.float32)
    with pytest.raises(ValueError, match="different structure"):
        _load(monkeypatch, tmp_path, {"action_in_proj": weights, "target_memory": {"w": weights}})
    with pytest.raises(ValueError, match="different structure"):
        _load(monkeypatch, tmp_path, {})
