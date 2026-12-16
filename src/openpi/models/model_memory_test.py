import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from openpi.models import model as _model

_KEYS = ("base_0_rgb",)


def _observation_dict(*, units=3, memory=4, resolution=(8, 6)):
    shape = (2, units, *resolution, 3) if units > 1 else (2, *resolution, 3)
    return {
        "image": {"base_0_rgb": jnp.zeros(shape, dtype=jnp.float32)},
        "image_mask": {"base_0_rgb": jnp.ones((2,), dtype=jnp.bool_)},
        "state": jnp.zeros((2, 32), dtype=jnp.float32),
        "tokenized_prompt": jnp.zeros((2, units, 8) if units > 1 else (2, 8), dtype=jnp.int32),
        "tokenized_prompt_mask": jnp.ones((2, units, 8) if units > 1 else (2, 8), dtype=jnp.bool_),
        "history_mask": jnp.ones((2, units), dtype=jnp.bool_),
        "memory_images": jnp.zeros((2, memory, *resolution, 3), dtype=jnp.float32),
        "memory_mask": jnp.ones((2, memory), dtype=jnp.bool_),
    }


def test_from_dict_carries_history_and_memory():
    data = _observation_dict()
    data["memory_images"] = jnp.full((2, 4, 8, 6, 3), 255, dtype=jnp.uint8)
    observation = _model.Observation.from_dict(data)

    assert observation.images["base_0_rgb"].shape == (2, 3, 8, 6, 3)
    assert observation.tokenized_prompt.shape == (2, 3, 8)
    np.testing.assert_array_equal(observation.history_mask, np.ones((2, 3), dtype=bool))
    np.testing.assert_array_equal(observation.memory_mask, np.ones((2, 4), dtype=bool))
    # Memory frames are normalized like every other image.
    assert observation.memory_images.dtype == jnp.float32
    np.testing.assert_allclose(observation.memory_images, np.ones((2, 4, 8, 6, 3)))


def test_from_dict_without_memory_leaves_the_new_fields_none():
    observation = _model.Observation.from_dict(
        {
            "image": {"base_0_rgb": jnp.zeros((2, 8, 6, 3), dtype=jnp.float32)},
            "image_mask": {"base_0_rgb": jnp.ones((2,), dtype=jnp.bool_)},
            "state": jnp.zeros((2, 32), dtype=jnp.float32),
        }
    )

    assert observation.history_mask is None
    assert observation.memory_images is None
    assert observation.memory_mask is None


def test_to_dict_round_trips_the_new_fields():
    data = _observation_dict()
    observation = _model.Observation.from_dict(data)
    restored = observation.to_dict()

    assert restored["memory_images"].shape == (2, 4, 8, 6, 3)
    assert restored["memory_mask"].shape == (2, 4)
    assert restored["history_mask"].shape == (2, 3)


@pytest.mark.parametrize("shape", [(2, 4, 6, 8, 3), (2, 6, 8, 3)])
def test_torch_uint8_images_keep_channels_first(shape):
    converted = _model._to_model_image(torch.zeros(shape, dtype=torch.uint8))

    assert converted.dtype == torch.float32
    assert converted.shape == (*shape[:-3], 3, *shape[-3:-1])


def test_preprocess_observation_resizes_memory_images():
    observation = _model.Observation.from_dict(_observation_dict(resolution=(8, 6)))
    processed = _model.preprocess_observation(
        None, observation, image_keys=_KEYS, image_resolution=(12, 12), train=False
    )

    assert processed.images["base_0_rgb"].shape == (2, 3, 12, 12, 3)
    assert processed.memory_images.shape == (2, 4, 12, 12, 3)


def test_preprocess_observation_augments_memory_images():
    observation = _model.Observation.from_dict(_observation_dict(resolution=(12, 12)))
    images = jax.random.uniform(jax.random.key(0), (2, 4, 12, 12, 3), minval=-1.0, maxval=1.0)
    processed = _model.preprocess_observation(
        jax.random.key(1),
        observation.replace(memory_images=images),
        image_keys=_KEYS,
        image_resolution=(12, 12),
        train=True,
    )

    assert processed.memory_images.shape == (2, 4, 12, 12, 3)
    assert float(jnp.max(jnp.abs(processed.memory_images))) <= 1.0
    assert not jnp.array_equal(processed.memory_images, images)


def test_preprocess_observation_fills_default_masks():
    data = _observation_dict()
    data.pop("history_mask")
    data.pop("memory_mask")
    observation = _model.Observation.from_dict(data)
    processed = _model.preprocess_observation(None, observation, image_keys=_KEYS, train=False)

    np.testing.assert_array_equal(processed.history_mask, np.ones((2, 3), dtype=bool))
    np.testing.assert_array_equal(processed.memory_mask, np.ones((2, 4), dtype=bool))


def test_preprocess_observation_keeps_single_frame_observations_unchanged():
    data = _observation_dict(units=1)
    data.pop("history_mask")
    data.pop("memory_images")
    data.pop("memory_mask")
    observation = _model.Observation.from_dict(data)
    processed = _model.preprocess_observation(None, observation, image_keys=_KEYS, train=False)

    assert processed.history_mask is None
    assert processed.memory_images is None
    assert processed.memory_mask is None


def test_preprocess_observation_keeps_explicit_masks():
    data = _observation_dict()
    data["history_mask"] = jnp.asarray([[False, True, True], [True, False, True]])
    data["memory_mask"] = jnp.asarray([[False] * 4, [True] * 4])
    observation = _model.Observation.from_dict(data)
    processed = _model.preprocess_observation(None, observation, image_keys=_KEYS, train=False)

    np.testing.assert_array_equal(processed.history_mask, [[False, True, True], [True, False, True]])
    np.testing.assert_array_equal(processed.memory_mask, [[False] * 4, [True] * 4])
