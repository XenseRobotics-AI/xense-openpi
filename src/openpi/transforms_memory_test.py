import numpy as np
import pytest

from openpi import transforms
from openpi.policies import bi_elite_policy


def _frames():
    return np.broadcast_to(np.arange(11)[:, None, None, None], (11, 2, 4, 3))


def test_temporal_jitter_disabled_preserves_order(monkeypatch):
    def unexpected_random_choice(_):
        pytest.fail("Jitter must not sample an offset when disabled.")

    monkeypatch.setattr(transforms.random, "choice", unexpected_random_choice)
    sample_history = transforms.TemporalJitter((-2, -1, 0, 1, 2), 5, 3, ("head",), enable_jitter=False)
    frames = _frames()

    for _ in range(2):
        np.testing.assert_array_equal(sample_history({"head": frames})["head"], frames[[0, 5, 10]])


def test_temporal_jitter_draws_one_offset_per_key_and_clips(monkeypatch):
    offsets = iter((-2, 2))
    jitter_range = (-2, -1, 0, 1, 2)

    def choose(choices):
        assert choices == jitter_range
        return next(offsets)

    monkeypatch.setattr(transforms.random, "choice", choose)
    frames = _frames()
    sample_history = transforms.TemporalJitter(jitter_range, 5, 3, ("left", "right"), enable_jitter=True)
    data = sample_history({"left": frames, "right": frames + 100, "state": np.ones(20)})

    np.testing.assert_array_equal(data["left"], frames[[0, 3, 8]])
    np.testing.assert_array_equal(data["right"], frames[[2, 7, 10]] + 100)
    np.testing.assert_array_equal(data["state"], np.ones(20))


@pytest.mark.parametrize("history_shape", [(), (3,)])
def test_bi_elite_image_conversion(history_shape):
    shape = (*history_shape, 3, 2, 4)
    pixels = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    for image in (pixels, pixels.astype(np.float32) / 255):
        converted = bi_elite_policy._convert_image(image)
        assert converted.dtype == np.uint8
        np.testing.assert_array_equal(converted, np.moveaxis(pixels, -3, -1))


def test_bi_elite_rejects_unexpected_image_rank():
    with pytest.raises(ValueError, match="Expected a CHW image or a TCHW history"):
        bi_elite_policy._convert_image(np.zeros((5, 5), dtype=np.uint8))


def test_resize_history_with_missing_wrist():
    head = np.broadcast_to(np.array([10, 20, 30], dtype=np.uint8)[:, None, None, None], (3, 3, 2, 4))
    data = bi_elite_policy.BiEliteInputs()({"images": {"head": head}, "state": np.zeros(20)})
    resized = transforms.ResizeImages(4, 4)(data)

    assert resized["image"]["base_0_rgb"].shape == (3, 4, 4, 3)
    np.testing.assert_array_equal(resized["image"]["base_0_rgb"][:, 1, 0, 0], [10, 20, 30])
    for wrist in ("left_wrist_0_rgb", "right_wrist_0_rgb"):
        assert resized["image"][wrist].shape == (3, 4, 4, 3)
        assert not resized["image"][wrist].any()
        assert not resized["image_mask"][wrist]
