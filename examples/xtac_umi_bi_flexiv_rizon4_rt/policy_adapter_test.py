"""Check the Flexiv / mirrored-v1 TCP mapping and rebased pass-through."""

import numpy as np
import pytest
from xense_client import base_policy as _base_policy

from examples.xtac_umi_bi_flexiv_rizon4_rt.policy_adapter import XtacUmiPolicyAdapter

_UNROTATED_DIMS = (0, 1, 2, 9, 10, 11, 12, 19)


class _EchoPolicy(_base_policy.BasePolicy):
    """Record the request and return a supplied chunk or echo a single state."""

    def __init__(self, actions=None) -> None:
        self.actions = actions
        self.request: dict | None = None
        self.kwargs: dict | None = None

    def infer(self, obs: dict, **kwargs) -> dict:
        self.request, self.kwargs = obs, kwargs
        actions = self.actions if self.actions is not None else np.tile(obs["state"], (3, 1))
        return {"actions": actions, "state": obs["state"], "server_timing": {"infer_ms": 1.0}}


def _observation() -> dict:
    image = np.zeros((3, 224, 224), dtype=np.uint8)
    return {
        "state": np.random.default_rng(0).normal(size=20),
        "images": {"left_wrist": image, "right_wrist": image, "head": image},
    }


def _frames(count: int, dtype=np.float32) -> np.ndarray:
    """Independent poses for each hand and frame, stored as two rotation columns."""
    rng = np.random.default_rng(count)
    frames = rng.uniform(size=(count, 20)).astype(dtype)
    for start in (3, 13):
        rotations = np.linalg.qr(rng.normal(size=(count, 3, 3)))[0]
        frames[:, start : start + 3] = rotations[:, :, 0]
        frames[:, start + 3 : start + 6] = rotations[:, :, 1]
    return frames


def test_rebased_state_prefix_and_actions_pass_through_unchanged():
    inner = _EchoPolicy()
    observation = _observation()
    previous = np.tile(observation["state"], (2, 1))

    result = XtacUmiPolicyAdapter(inner, prompt="pick").infer(observation, prev_chunk_left_over=previous)

    np.testing.assert_array_equal(inner.request["state"], observation["state"])
    np.testing.assert_array_equal(inner.kwargs["prev_chunk_left_over"], previous)
    np.testing.assert_array_equal(result["actions"], np.tile(observation["state"], (3, 1)))
    # Only the wrist cameras and the prompt go to the server.
    assert set(inner.request["images"]) == {"left_wrist", "right_wrist"}
    assert inner.request["prompt"] == "pick"
    # The array-valued server state is not an executable action and is dropped.
    assert set(result) == {"actions", "server_timing"}


def test_missing_wrist_camera_is_rejected():
    observation = _observation()
    del observation["images"]["right_wrist"]
    with pytest.raises(ValueError, match="right_wrist"):
        XtacUmiPolicyAdapter(_EchoPolicy()).infer(observation)


def test_head_enabled_forwards_all_required_cameras():
    inner = _EchoPolicy()
    observation = _observation()
    observation["images"]["head"] = np.full((3, 224, 224), 42, dtype=np.uint8)
    observation["images"]["head_depth"] = np.zeros((224, 224), dtype=np.uint16)

    XtacUmiPolicyAdapter(inner, use_head_camera=True).infer(observation)

    assert set(inner.request["images"]) == {"left_wrist", "right_wrist", "head"}
    np.testing.assert_array_equal(inner.request["images"]["head"], observation["images"]["head"])


def test_head_enabled_rejects_missing_head_and_reports_received_cameras():
    observation = _observation()
    del observation["images"]["head"]

    with pytest.raises(ValueError, match=r"head.*Received camera keys.*left_wrist.*right_wrist"):
        XtacUmiPolicyAdapter(_EchoPolicy(), use_head_camera=True).infer(observation)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_frame_relative_converts_both_frames_rtc_prefix_and_every_target(dtype):
    state, prefix, actions = (_frames(n, dtype) for n in (2, 3, 20))
    for frames in (state, prefix, actions):
        frames.setflags(write=False)
    inner = _EchoPolicy(actions)
    result = XtacUmiPolicyAdapter(inner, convert_tcp_axes=True).infer(
        {**_observation(), "state": state}, prev_chunk_left_over=prefix, inference_delay=2
    )

    assert inner.kwargs["inference_delay"] == 2
    assert set(result) == {"actions", "server_timing"}
    for original, converted, outbound in (
        (state, inner.request["state"], True),
        (prefix, inner.kwargs["prev_chunk_left_over"], True),
        (actions, result["actions"], False),
    ):
        assert converted.dtype == original.dtype
        np.testing.assert_array_equal(converted[:, _UNROTATED_DIMS], original[:, _UNROTATED_DIMS])
        for start in (3, 13):
            x, y = np.split(original[:, start : start + 6], 2, axis=1)
            z = np.cross(x, y)
            # The UMI frame stores Flexiv (Z, X). The inverse stores UMI (Y, Z).
            expected = np.concatenate((z, x) if outbound else (y, z), axis=1)
            np.testing.assert_allclose(converted[:, start : start + 6], expected, atol=1e-6)


def test_frame_relative_fingertip_axis_on_each_hand():
    state = _frames(2)
    state[:, 3:9] = [1, 0, 0, 0, 1, 0]  # Left TCP at identity.
    state[:, 13:19] = [1, 0, 0, 0, 0, 1]  # Right TCP rotated +90 degrees about X.
    actions = state[1:].copy()
    actions[:, 3:9] = [0, 0, 1, 1, 0, 0]
    actions[:, 13:19] = [0, -1, 0, 1, 0, 0]
    inner = _EchoPolicy(actions)
    result = XtacUmiPolicyAdapter(inner, convert_tcp_axes=True).infer({**_observation(), "state": state})

    # UMI +X points along each TCP's own +Z, even when their world directions differ.
    np.testing.assert_array_equal(inner.request["state"][1], actions[0])
    np.testing.assert_array_equal(result["actions"][0], state[1])


@pytest.mark.parametrize("prefix", [None, np.empty((0, 20))])
def test_frame_relative_accepts_missing_or_empty_prefix(prefix):
    inner = _EchoPolicy(_frames(1))
    XtacUmiPolicyAdapter(inner, convert_tcp_axes=True).infer(
        {**_observation(), "state": _frames(2)}, prev_chunk_left_over=prefix
    )
    np.testing.assert_array_equal(inner.kwargs["prev_chunk_left_over"], prefix)


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("state", _frames(1)[0]),
        ("state", _frames(3)),
        ("state", _frames(2)[:, :19]),
        ("state", _frames(2).astype(np.int32)),
        ("state", np.full((2, 20), np.nan)),
        ("prev_chunk_left_over", _frames(3)[:, :19]),
        ("prev_chunk_left_over", np.full((1, 20), np.inf)),
        ("actions", _frames(1)[:, :19]),
        ("actions", np.empty((0, 20))),
        ("actions", np.full((2, 20), np.nan)),
    ],
)
def test_frame_relative_rejects_invalid_frames(field, invalid):
    frames = {"state": _frames(2), "prev_chunk_left_over": _frames(3), "actions": _frames(4)}
    frames[field] = invalid
    inner = _EchoPolicy(frames["actions"])
    with pytest.raises(ValueError, match=field):
        XtacUmiPolicyAdapter(inner, convert_tcp_axes=True).infer(
            {**_observation(), "state": frames["state"]}, prev_chunk_left_over=frames["prev_chunk_left_over"]
        )


def test_frame_relative_rejects_degenerate_rotation_on_right_hand():
    actions = _frames(3)
    actions[1, 13:19] = 0
    with pytest.raises(ValueError, match="Invalid 6D rotation"):
        XtacUmiPolicyAdapter(_EchoPolicy(actions), convert_tcp_axes=True).infer({**_observation(), "state": _frames(2)})
