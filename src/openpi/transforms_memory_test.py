import numpy as np
import pytest

from openpi import transforms
from openpi.policies import bi_elite_policy

_INTERVAL = 5
_UNITS = 3
_JITTER = (-2, -1, 0, 1, 2)
# Every frame is labelled with its own offset, so a selected frame names the dataset frame it
# came from and a memory frame can never be mistaken for a window frame.
_LABEL = 100


def _offsets(*, enable_jitter=False, memory=0):
    return transforms.temporal_frame_offsets(
        hist_interval=_INTERVAL,
        hist_horizon=_UNITS,
        jitter_range=_JITTER,
        enable_jitter=enable_jitter,
        memory_history=memory,
    )


def _history_data(*keys, memory_key=None, memory=0, enable_jitter=False, padded=()):
    """Raw dataset dict laid out like the requested offsets, with the flags LeRobot emits.

    Only `memory_key` carries the pre-window memory frames, exactly as the data loader requests
    them: the other keys hold the window alone.
    """
    memory_offsets, window_offsets = _offsets(enable_jitter=enable_jitter, memory=memory)
    data = {}
    for key in keys:
        offsets = memory_offsets + window_offsets if key == memory_key else window_offsets
        values = np.asarray([_LABEL + offset for offset in offsets], dtype=np.float32)
        if key.endswith("right"):
            values = values + 1000
        data[key] = np.broadcast_to(values[:, None, None, None], (len(offsets), 2, 4, 3)).copy()
        data[f"{key}_is_pad"] = np.isin(offsets, list(padded))
    return data


def _state_for(offsets, padded=()):
    values = np.asarray([_LABEL + offset for offset in offsets], dtype=np.float32)
    return {
        "state": np.broadcast_to(values[:, None], (len(offsets), 20)).copy(),
        "state_is_pad": np.isin(offsets, list(padded)),
    }


def test_temporal_jitter_disabled_requests_only_the_units(monkeypatch):
    def unexpected_random_choice(_):
        pytest.fail("Jitter must not sample an offset when disabled.")

    monkeypatch.setattr(transforms.random, "choice", unexpected_random_choice)
    sample_history = transforms.TemporalJitter(_JITTER, _INTERVAL, _UNITS, ("head",), enable_jitter=False)
    data = _history_data("head")

    for _ in range(2):
        result = sample_history(data)
        # Three units five frames apart, requested sparsely instead of as a dense window.
        np.testing.assert_array_equal(result["head"][:, 0, 0, 0], [90, 95, 100])
        np.testing.assert_array_equal(result[transforms.HISTORY_MASK_KEY], [True, True, True])


def test_temporal_jitter_shares_one_offset_per_gap_across_keys(monkeypatch):
    offsets = iter((-2, 2))

    def choose(choices):
        assert choices == _JITTER
        return next(offsets)

    monkeypatch.setattr(transforms.random, "choice", choose)
    sample_history = transforms.TemporalJitter(_JITTER, _INTERVAL, _UNITS, ("left", "right"), enable_jitter=True)
    data = sample_history(_history_data("left", "right", enable_jitter=True))

    # One draw per gap, reused for every key: gap offsets are -2 then +2, the current frame stays put.
    np.testing.assert_array_equal(data["left"][:, 0, 0, 0], [90, 93, 100])
    np.testing.assert_array_equal(data["right"][:, 0, 0, 0], [1090, 1093, 1100])
    np.testing.assert_array_equal(data[transforms.HISTORY_MASK_KEY], [True, True, True])


def test_temporal_jitter_max_negative_offset_keeps_views_state_and_mask_aligned(monkeypatch):
    monkeypatch.setattr(transforms.random, "choice", lambda choices: -2)
    sample_history = transforms.TemporalJitter(
        _JITTER,
        _INTERVAL,
        _UNITS,
        ("head", "left", "state"),
        enable_jitter=True,
        memory_key="head",
        memory_history=4,
    )
    memory_offsets, window_offsets = _offsets(enable_jitter=True, memory=4)
    data = _history_data("head", "left", memory_key="head", memory=4, enable_jitter=True, padded=(-14, -7))
    data.update(_state_for(window_offsets, padded=(-14, -7)))

    result = sample_history(data)

    # Every gap draws -2, so the oldest unit sits at -14: the edge of the requested window, not
    # a clipped frame and not one of the memory frames in front of it.
    for key in ("head", "left"):
        np.testing.assert_array_equal(result[key][:, 0, 0, 0], [86, 93, 100])
    np.testing.assert_array_equal(result["state"][:, 0], [86, 93, 100])
    np.testing.assert_array_equal(result[transforms.HISTORY_MASK_KEY], [False, False, True])
    np.testing.assert_array_equal(
        result[transforms.MEMORY_HEAD_KEY][:, 0, 0, 0], [_LABEL + offset for offset in memory_offsets]
    )
    np.testing.assert_array_equal(result[transforms.MEMORY_MASK_KEY], np.ones(4, dtype=bool))
    assert result["head"].shape[0] == _UNITS


def test_temporal_jitter_masks_units_padded_at_the_episode_start():
    sample_history = transforms.TemporalJitter(_JITTER, _INTERVAL, _UNITS, ("head",), enable_jitter=False)
    data = sample_history(_history_data("head", padded=(-10,)))

    # LeRobot clamps an out-of-episode frame to the episode's first frame and flags it; only the
    # flag tells it apart from a real observation of that unit.
    np.testing.assert_array_equal(data["head"][:, 0, 0, 0], [90, 95, 100])
    np.testing.assert_array_equal(data[transforms.HISTORY_MASK_KEY], [False, True, True])


def test_temporal_jitter_requires_pad_flags():
    sample_history = transforms.TemporalJitter(_JITTER, _INTERVAL, _UNITS, ("head",), enable_jitter=False)
    data = _history_data("head")
    del data["head_is_pad"]

    with pytest.raises(ValueError, match="head_is_pad"):
        sample_history(data)


def test_temporal_jitter_rejects_a_key_with_its_own_timestamps():
    sample_history = transforms.TemporalJitter(_JITTER, _INTERVAL, _UNITS, ("head", "state"), enable_jitter=False)
    data = _history_data("head")
    data.update(_state_for([-2, -1, 0, 1]))

    with pytest.raises(ValueError, match="expected 3"):
        sample_history(data)


@pytest.mark.parametrize("offsets", [(), (1,), _JITTER])
def test_temporal_jitter_rejects_empty_or_nonpositive_gaps_before_sampling(offsets):
    with pytest.raises(ValueError, match="jitter_range"):
        transforms.temporal_frame_offsets(hist_interval=1, hist_horizon=3, jitter_range=offsets, enable_jitter=True)


def test_memory_head_is_split_off_and_never_enters_the_window():
    sample_history = transforms.TemporalJitter(
        _JITTER, _INTERVAL, _UNITS, ("head", "left", "state"), enable_jitter=False, memory_key="head", memory_history=4
    )
    memory_offsets, window_offsets = _offsets(memory=4)
    data = _history_data("head", "left", memory_key="head", memory=4, padded=(-30, -25))
    data.update(_state_for(window_offsets))

    result = sample_history(data)

    # Memory frames come first in the head array and are moved out untouched, oldest first.
    np.testing.assert_array_equal(
        result[transforms.MEMORY_HEAD_KEY][:, 0, 0, 0], [_LABEL + offset for offset in memory_offsets]
    )
    np.testing.assert_array_equal(result["head"][:, 0, 0, 0], [90, 95, 100])
    np.testing.assert_array_equal(result["left"][:, 0, 0, 0], [90, 95, 100])
    np.testing.assert_array_equal(result["state"][:, 0], [90, 95, 100])
    # The two oldest memory frames were padded at the episode start; the window is untouched.
    np.testing.assert_array_equal(result[transforms.MEMORY_MASK_KEY], [False, False, True, True])
    np.testing.assert_array_equal(result[transforms.HISTORY_MASK_KEY], [True, True, True])


def test_memory_key_must_be_a_history_key():
    with pytest.raises(ValueError, match="memory_key"):
        transforms.TemporalJitter(
            _JITTER, _INTERVAL, _UNITS, ("head",), enable_jitter=False, memory_key="other", memory_history=2
        )


def test_temporal_frame_offsets_without_jitter_is_sparse():
    assert transforms.temporal_frame_offsets(hist_interval=5, hist_horizon=3) == ([], [-10, -5, 0])
    assert transforms.temporal_frame_offsets(hist_interval=5, hist_horizon=1) == ([], [0])


def test_temporal_frame_offsets_with_jitter_covers_every_reachable_unit():
    _, window = transforms.temporal_frame_offsets(
        hist_interval=5, hist_horizon=3, jitter_range=_JITTER, enable_jitter=True
    )

    # Two gaps of 5 frames, each able to shrink or grow by 2: the oldest unit can sit at -14.
    assert window == list(range(-14, 1))


@pytest.mark.parametrize("enable_jitter", [False, True])
def test_memory_frames_precede_the_oldest_candidate(enable_jitter):
    memory, window = transforms.temporal_frame_offsets(
        hist_interval=5,
        hist_horizon=3,
        jitter_range=_JITTER,
        enable_jitter=enable_jitter,
        memory_history=36,
    )

    assert len(memory) == 36
    assert memory == sorted(memory)
    assert len(set(memory + window)) == len(memory) + len(window)
    assert memory[-1] < window[0]
    assert memory[0] == window[0] - 36 * 5


@pytest.mark.parametrize(
    ("state_shape", "actions_shape", "newest_state"),
    [
        ((20,), (4, 20), lambda state: state),
        ((3, 20), (4, 20), lambda state: state[-1]),
        ((2, 20), (2, 4, 20), lambda state: state),
        ((2, 3, 20), (2, 4, 20), lambda state: state[:, -1]),
    ],
    ids=["sample", "sample-with-history", "batch", "batch-with-history"],
)
def test_delta_actions_uses_the_newest_state(state_shape, actions_shape, newest_state):
    mask = transforms.make_bool_mask(2, -2)
    state = np.arange(np.prod(state_shape), dtype=np.float32).reshape(state_shape)
    actions = np.ones(actions_shape, dtype=np.float32) * 100
    data = transforms.DeltaActions(mask)({"state": state, "actions": actions})

    expected = np.ones(actions_shape, dtype=np.float32) * 100
    expected[..., 0:2] -= np.expand_dims(newest_state(state)[..., 0:2], axis=-2)
    np.testing.assert_allclose(data["actions"], expected)


def test_tokenize_prompt_per_history_frame_and_keeps_the_newest_state():
    class FakeTokenizer:
        def tokenize(self, prompt, state):
            return np.asarray([int(state[0]), len(prompt)], dtype=np.int32), np.asarray([True, False])

    data = {
        "prompt": "track",
        "state": np.asarray([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32),
        "actions": np.zeros((4, 20), dtype=np.float32),
    }
    result = transforms.TokenizePrompt(FakeTokenizer(), discrete_state_input=True)(data)

    np.testing.assert_array_equal(result["tokenized_prompt"], [[1, 5], [2, 5], [3, 5]])
    np.testing.assert_array_equal(result["tokenized_prompt_mask"], [[True, False]] * 3)
    np.testing.assert_array_equal(result["state"], [3.0, 0.0])


def test_tokenize_prompt_without_history_is_unchanged():
    class FakeTokenizer:
        def tokenize(self, prompt, state):
            return np.asarray([len(prompt)], dtype=np.int32), np.asarray([True])

    state = np.zeros(20, dtype=np.float32)
    result = transforms.TokenizePrompt(FakeTokenizer(), discrete_state_input=True)({"prompt": "track", "state": state})

    np.testing.assert_array_equal(result["tokenized_prompt"], [5])
    np.testing.assert_array_equal(result["state"], state)

    history = np.stack([state, state + 1])
    sample = {"prompt": "track", "state": history, "history_mask": np.ones(2, dtype=bool)}
    result = transforms.TokenizePrompt(FakeTokenizer(), discrete_state_input=False)(sample)
    np.testing.assert_array_equal(result["tokenized_prompt"], [5])
    np.testing.assert_array_equal(result["state"], history[-1])


def test_resize_images_resizes_memory_images():
    data = {
        "image": {"base_0_rgb": np.zeros((3, 2, 4, 3), dtype=np.uint8)},
        transforms.MEMORY_IMAGES_KEY: np.ones((2, 2, 4, 3), dtype=np.uint8),
    }
    resized = transforms.ResizeImages(4, 4)(data)

    assert resized["image"]["base_0_rgb"].shape == (3, 4, 4, 3)
    assert resized[transforms.MEMORY_IMAGES_KEY].shape == (2, 4, 4, 3)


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


def test_bi_elite_passes_memory_head_and_masks_through():
    head = np.zeros((3, 3, 2, 4), dtype=np.uint8)
    memory = np.broadcast_to(np.array([1, 2], dtype=np.uint8)[:, None, None, None], (2, 3, 2, 4))
    data = bi_elite_policy.BiEliteInputs()(
        {
            "images": {"head": head},
            "state": np.zeros((3, 20)),
            transforms.MEMORY_HEAD_KEY: memory,
            transforms.HISTORY_MASK_KEY: np.asarray([True, False, True]),
            transforms.MEMORY_MASK_KEY: np.asarray([False, True]),
        }
    )

    assert data[transforms.MEMORY_IMAGES_KEY].shape == (2, 2, 4, 3)
    np.testing.assert_array_equal(data[transforms.MEMORY_IMAGES_KEY][:, 0, 0, 0], [1, 2])
    np.testing.assert_array_equal(data[transforms.HISTORY_MASK_KEY], [True, False, True])
    np.testing.assert_array_equal(data[transforms.MEMORY_MASK_KEY], [False, True])
    assert data[transforms.MEMORY_IMAGES_KEY].dtype == np.uint8


def test_bi_elite_without_memory_leaves_the_keys_out():
    data = bi_elite_policy.BiEliteInputs()(
        {"images": {"head": np.zeros((3, 2, 4), dtype=np.uint8)}, "state": np.zeros(20)}
    )

    assert transforms.MEMORY_IMAGES_KEY not in data
    assert transforms.MEMORY_MASK_KEY not in data
    assert transforms.HISTORY_MASK_KEY not in data
