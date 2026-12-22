"""Tests for the mirrored-v1 relative-trajectory codec.

The codec turns a recorded segment into per-hand SE(3) motion and applies it to a
measured robot TCP, so pin what it must guarantee: each hand is decoded against its own
measurement, the mirrored-v1 body axes survive the round trip, gripper openings stay
absolute, a short tail segment is neither padded nor truncated, decode does not
interpolate, and the result agrees with the repo chunk_relative training codec and with
the deployment adapter that shares its axis matrix.

The axis mapping is gripper_frame.UMI_AXES_IN_FLEXIV, the one the deployment adapter
uses. The module under test is imported directly, so its own import errors fail the
suite; only the optional stacks a comparison needs are guarded.
"""

import numpy as np
import pytest

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_trajectory as trajectory

LEFT, RIGHT = rebase.LEFT_TCP, rebase.RIGHT_TCP
GRIPPERS = (9, 19)
UNROTATED = [0, 1, 2, 9, 10, 11, 12, 19]
BASIS = gripper_frame.UMI_AXES_IN_FLEXIV
# What importing the training codec pulls in: openpi.transforms (jax, flax, xense_client),
# openpi.models.tokenizer (orbax, sentencepiece, transformers) and the policy module (torch, einops).
_TRAINING_STACK = (
    "jax",
    "flax",
    "torch",
    "einops",
    "xense_client",
    "orbax.checkpoint",
    "sentencepiece",
    "transformers",
)


def _rotation(axis: str, degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _pose9(rotation: np.ndarray, position) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = position
    return gripper_frame.matrix_to_pose9(matrix)


def _vector(left: np.ndarray, right: np.ndarray, grippers=(0.5, 0.5)) -> np.ndarray:
    return np.concatenate((left, [grippers[0]], right, [grippers[1]]))


def _robot(left, right, grippers=(0.5, 0.5)) -> np.ndarray:
    """A 20D state from two (rotation, position) pairs."""
    return _vector(_pose9(*left), _pose9(*right), grippers=grippers)


def _state() -> np.ndarray:
    """A plain 20D state with both TCP orientations at identity."""
    return _robot((np.eye(3), [0.7, 0.2, 0.15]), (np.eye(3), [0.6, -0.2, 0.2]))


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


def _random_vector(rng: np.random.Generator) -> np.ndarray:
    return _vector(
        _pose9(_random_rotation(rng), rng.normal(scale=0.3, size=3)),
        _pose9(_random_rotation(rng), rng.normal(scale=0.3, size=3)),
        grippers=tuple(rng.uniform(size=2)),
    )


def _change_axes(frames: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Right-multiply every TCP orientation by basis; positions and grippers unchanged."""
    array = np.asarray(frames, dtype=np.float64)
    flat = np.atleast_2d(array)
    out = flat.copy()
    for tcp in (LEFT, RIGHT):
        matrix = gripper_frame.pose9_to_matrix(flat[:, tcp])
        matrix[:, :3, :3] = matrix[:, :3, :3] @ basis
        out[:, tcp] = gripper_frame.matrix_to_pose9(matrix)
    return out.reshape(array.shape)


def _to_flexiv(frames: np.ndarray) -> np.ndarray:
    """mirrored-v1 recording poses -> the same poses in Flexiv TCP axes."""
    return _change_axes(frames, BASIS.T)


def _to_umi(frames: np.ndarray) -> np.ndarray:
    """Flexiv TCP poses -> the same poses in the recording mirrored-v1 axes."""
    return _change_axes(frames, BASIS)


# --- axes and hands


def test_the_shared_matrix_is_the_reviewed_deployment_mapping():
    np.testing.assert_array_equal(BASIS, [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    np.testing.assert_allclose(BASIS @ BASIS.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(BASIS) == pytest.approx(1.0)
    assert BASIS.dtype == np.float64


@pytest.mark.parametrize(
    ("umi_axis", "flexiv_axis"),
    [((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0)), ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0))],
)
def test_a_step_along_a_umi_body_axis_lands_on_the_matching_flexiv_axis(umi_axis, flexiv_axis):
    """mirrored-v1: UMI +X, +Y, +Z are Flexiv TCP +Z, +X, +Y, in the arm own frame."""
    relative = _vector(_pose9(np.eye(3), umi_axis), _pose9(np.eye(3), [0.0, 0.0, 0.0]))[None]
    right = _pose9(_rotation("x", -40), [0.6, -0.2, 0.2])
    world_steps = []
    for rotation in (np.eye(3), _rotation("z", 90) @ _rotation("x", 90)):
        robot = _vector(_pose9(rotation, [0.7, 0.2, 0.15]), right)
        target = trajectory.decode_chunk(robot, relative)[0]
        home = gripper_frame.pose9_to_matrix(robot[LEFT])
        moved = gripper_frame.pose9_to_matrix(target[LEFT])
        world_steps.append(moved[:3, 3] - home[:3, 3])
        # The step is the same in the arm own TCP frame, whatever its world heading...
        np.testing.assert_allclose(home[:3, :3].T @ world_steps[-1], np.asarray(flexiv_axis), atol=1e-12)
        # ...a pure translation leaves the orientation alone...
        np.testing.assert_allclose(moved[:3, :3], home[:3, :3], atol=1e-12)
        # ...and the right hand, given no motion, stays where it was measured.
        np.testing.assert_allclose(target[RIGHT], robot[RIGHT], atol=1e-12)
    assert not np.allclose(world_steps[0], world_steps[1])


def test_each_hand_is_decoded_against_its_own_measurement():
    rng = np.random.default_rng(0)
    relative = np.stack(
        [
            _vector(
                _pose9(_random_rotation(rng), rng.normal(scale=0.02, size=3)),
                _pose9(_random_rotation(rng), rng.normal(scale=0.02, size=3)),
            )
            for _ in range(5)
        ]
    )
    left = _pose9(_rotation("y", 20), [0.7, 0.2, 0.15])
    right = _pose9(_rotation("z", -15), [0.6, -0.2, 0.2])
    base = trajectory.decode_chunk(_vector(left, right), relative)

    moved_right = trajectory.decode_chunk(_vector(left, _pose9(_rotation("z", 60), [0.9, -0.1, 0.3])), relative)
    np.testing.assert_allclose(moved_right[:, LEFT], base[:, LEFT], atol=1e-12)
    assert not np.allclose(moved_right[:, RIGHT], base[:, RIGHT])

    moved_left = trajectory.decode_chunk(_vector(_pose9(_rotation("y", -70), [0.2, 0.4, 0.5]), right), relative)
    np.testing.assert_allclose(moved_left[:, RIGHT], base[:, RIGHT], atol=1e-12)
    assert not np.allclose(moved_left[:, LEFT], base[:, LEFT])


# --- rotation


def test_rotation_deltas_are_conjugated_by_the_axis_mapping():
    """A turn about UMI +X, the fingertip axis, becomes a turn about Flexiv +Z."""
    rng = np.random.default_rng(3)
    robot = _vector(
        _pose9(_random_rotation(rng), rng.normal(scale=0.3, size=3)),
        _pose9(np.eye(3), [0.6, -0.2, 0.2]),
    )
    home = gripper_frame.pose9_to_matrix(robot[LEFT])
    still = _pose9(np.eye(3), [0.0, 0.0, 0.0])

    turn = trajectory.decode_chunk(robot, _vector(_pose9(_rotation("x", 30), [0.0, 0.0, 0.0]), still)[None])
    moved = gripper_frame.pose9_to_matrix(turn[0][LEFT])
    np.testing.assert_allclose(moved[:3, :3], home[:3, :3] @ _rotation("z", 30), atol=1e-12)
    # A pure rotation about the TCP origin moves no point of it.
    np.testing.assert_allclose(moved[:3, 3], home[:3, 3], atol=1e-12)

    rotation, step = _random_rotation(rng), np.array([0.05, -0.02, 0.01])
    both = trajectory.decode_chunk(robot, _vector(_pose9(rotation, step), _pose9(rotation, step))[None])
    moved = gripper_frame.pose9_to_matrix(both[0][LEFT])
    np.testing.assert_allclose(moved[:3, :3], home[:3, :3] @ BASIS @ rotation @ BASIS.T, atol=1e-12)
    np.testing.assert_allclose(moved[:3, 3], home[:3, 3] + home[:3, :3] @ BASIS @ step, atol=1e-12)


# --- encode / decode round trip


def test_encode_and_decode_invert_each_other_through_the_axis_mapping():
    rng = np.random.default_rng(1)
    state, robot = _random_vector(rng), _random_vector(rng)
    actions = np.stack([_random_vector(rng) for _ in range(50)])
    targets = np.stack([_random_vector(rng) for _ in range(20)])

    # A robot standing exactly where the hand was reproduces the recording, in Flexiv axes.
    relative = trajectory.encode_chunk(state, actions)
    np.testing.assert_allclose(trajectory.decode_chunk(_to_flexiv(state), relative), _to_flexiv(actions), atol=1e-9)

    # And a recording expressed in the robot axes decodes back to the robot targets.
    relative = trajectory.encode_chunk(_to_umi(robot), _to_umi(targets))
    np.testing.assert_allclose(trajectory.decode_chunk(robot, relative), targets, atol=1e-9)


# --- gripper


def test_gripper_openings_stay_absolute_and_never_enter_the_motion():
    left, right = _pose9(np.eye(3), [0.3, 0.2, -0.4]), _pose9(np.eye(3), [0.3, -0.2, -0.4])
    actions = np.stack([_vector(left, right, grippers=(0.25, 0.75)) for _ in range(4)])

    relative = trajectory.encode_chunk(_vector(left, right, grippers=(0.0, 1.0)), actions)
    np.testing.assert_array_equal(relative[:, GRIPPERS], actions[:, GRIPPERS])

    # The measured grippers are something else entirely and must not leak in.
    targets = trajectory.decode_chunk(_vector(left, right, grippers=(0.9, 0.1)), relative)
    np.testing.assert_array_equal(targets[:, GRIPPERS], actions[:, GRIPPERS])


# --- variable length, and no interpolation


@pytest.mark.parametrize("length", [1, 7, 37, 50])
def test_a_short_tail_segment_is_neither_padded_nor_truncated(length):
    rng = np.random.default_rng(4)
    state, robot = _random_vector(rng), _random_vector(rng)
    actions = np.stack([_random_vector(rng) for _ in range(50)])
    full_relative = trajectory.encode_chunk(state, actions)
    full_targets = trajectory.decode_chunk(robot, full_relative)

    relative = trajectory.encode_chunk(state, actions[:length])
    targets = trajectory.decode_chunk(robot, relative)

    assert relative.shape == targets.shape == (length, rebase.HAND_DIM)
    # Every row is independent of how long the segment is.
    np.testing.assert_allclose(relative, full_relative[:length], atol=1e-12)
    np.testing.assert_allclose(targets, full_targets[:length], atol=1e-12)


def test_decode_returns_one_target_per_source_frame():
    """No interpolation here: one relative row in, one target out, exactly that step."""
    robot = _state()
    relative = _vector(_pose9(np.eye(3), [0.01, 0.0, 0.0]), _pose9(np.eye(3), [0.0, 0.01, 0.0]))[None]

    targets = trajectory.decode_chunk(robot, relative)

    assert len(targets) == 1
    home = gripper_frame.pose9_to_matrix(robot[LEFT])
    moved = gripper_frame.pose9_to_matrix(targets[0][LEFT])
    np.testing.assert_allclose(moved[:3, 3] - home[:3, 3], [0.0, 0.0, 0.01], atol=1e-12)


# --- boundary checks and purity


@pytest.mark.parametrize("codec", [trajectory.encode_chunk, trajectory.decode_chunk])
@pytest.mark.parametrize("bad", [np.zeros(19), np.zeros((1, 20)), np.full(20, np.nan)])
def test_a_malformed_state_is_rejected(codec, bad):
    with pytest.raises(ValueError, match=r"shaped|finite"):
        codec(bad, np.zeros((2, rebase.HAND_DIM)))


@pytest.mark.parametrize("codec", [trajectory.encode_chunk, trajectory.decode_chunk])
@pytest.mark.parametrize("bad", [np.zeros((0, 20)), np.zeros((2, 19)), np.zeros(20), np.full((2, 20), np.inf)])
def test_a_malformed_chunk_is_rejected(codec, bad):
    """An empty chunk counts as malformed: a segment always has at least one target."""
    with pytest.raises(ValueError, match=r"at least one target|shaped|finite"):
        codec(_state(), bad)


def test_the_codec_is_pure():
    """Inputs are never modified, and no output aliases them."""
    rng = np.random.default_rng(5)
    state, robot = _random_vector(rng), _random_vector(rng)
    actions = np.stack([_random_vector(rng) for _ in range(10)])
    poses = np.stack([_random_vector(rng) for _ in range(4)])
    for array in (state, actions, poses):
        array.setflags(write=False)

    relative = trajectory.encode_chunk(state, actions)
    relative.setflags(write=False)
    targets = trajectory.decode_chunk(robot, relative)
    steps = trajectory.resample(poses, 1.0)

    for output in (relative, targets, steps):
        assert output.dtype == np.float64
        assert all(output is not source for source in (state, robot, actions, poses))
    assert targets is not relative

    mutable = trajectory.encode_chunk(state, actions)
    mutable[0, 0] = 123.0
    assert actions[0, 0] != 123.0


# --- resample


def _track(steps: int = 10) -> np.ndarray:
    """Both hands translate 10 cm forward and 5 cm up while turning 30 deg, as [T+1, 20]."""
    left = _pose9(_rotation("z", -40) @ _rotation("y", 20), [0.3, 0.2, -0.4])
    right = _pose9(_rotation("z", 40) @ _rotation("y", 20), [0.3, -0.2, -0.4])
    frames = [_vector(left, right, grippers=(0.5, 0.5))]
    for k in range(1, steps + 1):
        fraction = k / steps
        turn = _rotation("z", 30 * fraction)
        sides = []
        for start in (left, right):
            matrix = gripper_frame.pose9_to_matrix(start)
            sides.append(_pose9(turn @ matrix[:3, :3], matrix[:3, 3] + np.array([0.10, 0.0, 0.05]) * fraction))
        frames.append(_vector(sides[0], sides[1], grippers=(0.5 + 0.4 * fraction, 0.5 - 0.4 * fraction)))
    return np.stack(frames)


def test_resample_stretches_time_and_keeps_the_path():
    poses = _track()
    full = trajectory.resample(poses, 1.0)
    slow = trajectory.resample(poses, 0.25)

    # At full speed the targets are the poses themselves, one per source frame.
    np.testing.assert_allclose(full, poses[1:], atol=1e-12)
    assert len(slow) == 40
    np.testing.assert_allclose(slow[3::4], full, atol=1e-12)
    # A quarter of the way into the first source frame: a quarter of its motion.
    np.testing.assert_allclose(slow[0, LEFT][:3] - poses[0, LEFT][:3], [0.0025, 0.0, 0.00125], atol=1e-12)
    np.testing.assert_allclose(
        gripper_frame.pose9_to_matrix(slow[0, LEFT])[:3, :3],
        _rotation("z", 0.75) @ gripper_frame.pose9_to_matrix(poses[0, LEFT])[:3, :3],
        atol=1e-12,
    )
    # Grippers interpolate linearly.
    assert slow[0, 9] == pytest.approx(0.5 + 0.4 * 0.025)
    assert slow[0, 19] == pytest.approx(0.5 - 0.4 * 0.025)


@pytest.mark.parametrize("speed_scale", [0.3, 0.5, 0.7])
def test_resample_always_ends_on_the_last_frame(speed_scale):
    poses = _track()
    slow = trajectory.resample(poses, speed_scale)
    np.testing.assert_allclose(slow[-1], trajectory.resample(poses, 1.0)[-1], atol=1e-12)


def test_resample_does_not_repeat_a_rounded_endpoint():
    poses = _track(steps=29)
    steps = trajectory.resample(poses, 0.58)
    assert len(steps) == 50
    np.testing.assert_allclose(steps[-1], poses[-1], atol=1e-12)


@pytest.mark.parametrize("speed_scale", [0.25, 0.3, 0.5, 1.0])
def test_resample_never_emits_a_zero_length_step(speed_scale):
    steps = trajectory.resample(_track(steps=7), speed_scale)
    assert np.all(np.any(np.diff(steps, axis=0) != 0.0, axis=1))
    rotations = gripper_frame.pose9_to_matrix(steps[:, LEFT])[:, :3, :3]
    np.testing.assert_allclose(
        rotations @ np.swapaxes(rotations, -1, -2), np.broadcast_to(np.eye(3), rotations.shape), atol=1e-12
    )


@pytest.mark.parametrize("speed_scale", [0.0, -1.0, 1.5])
def test_resample_rejects_a_speed_scale_out_of_range(speed_scale):
    with pytest.raises(ValueError, match="speed_scale"):
        trajectory.resample(_track(), speed_scale)


@pytest.mark.parametrize("bad", [np.zeros((3, 19)), np.zeros(20), np.zeros((1, 20)), np.full((3, 20), np.nan)])
def test_resample_rejects_malformed_poses(bad):
    with pytest.raises(ValueError, match=r"shaped|finite"):
        trajectory.resample(bad, 1.0)


# --- agreement with the repository training codec and the deployment adapter


def test_matches_the_repo_chunk_relative_training_codec():
    """encode_chunk / decode_chunk are the chunk_relative training codec plus C.

    The training transform encodes inv(T_t) @ A_k for every target in the chunk and
    decodes A_k = T_t @ dT_k; decode_chunk is that decode composed with the mirrored-v1
    axis mapping, applied to a Flexiv robot state.
    """
    # Guard the third-party stack the codec imports, never the repo module: a broken
    # openpi import must still fail the suite.
    for dependency in _TRAINING_STACK:
        pytest.importorskip(dependency, reason="the training codec needs the training stack")
    from openpi import transforms
    from openpi.policies import xtac_umi_frame_relative_policy as policy

    rng = np.random.default_rng(7)
    state = _random_vector(rng)
    actions = np.stack([_random_vector(rng) for _ in range(50)])

    encoded = policy.XtacUmiFrameRelativePoses(state_anchor="episode_start", action_representation="chunk_relative")(
        {"state": np.stack((state, state)), "actions": actions}
    )
    np.testing.assert_allclose(encoded["actions"], trajectory.encode_chunk(state, actions), atol=1e-9)

    decoded = policy.XtacUmiFrameAbsolutePoses(action_representation="chunk_relative")(
        {"actions": encoded["actions"], transforms.INFERENCE_CONTEXT_KEY: {"absolute_state": state}}
    )
    np.testing.assert_allclose(
        trajectory.decode_chunk(_to_flexiv(state), encoded["actions"]),
        _to_flexiv(decoded["actions"]),
        atol=1e-9,
    )


def test_the_policy_adapter_converts_with_the_same_shared_matrix():
    """The deployment adapter and the codec must not drift apart."""
    pytest.importorskip("xense_client", reason="the adapter needs the websocket client stack")
    from xense_client import base_policy as _base_policy

    from examples.xtac_umi_bi_flexiv_rizon4_rt import policy_adapter

    class _EchoPolicy(_base_policy.BasePolicy):
        def __init__(self, actions):
            self.actions = actions
            self.request = None

        def infer(self, obs, **kwargs):
            self.request = obs
            return {"actions": self.actions}

    rng = np.random.default_rng(8)
    state = np.stack([_random_vector(rng) for _ in range(2)])
    actions = np.stack([_random_vector(rng) for _ in range(3)])
    inner = _EchoPolicy(actions)

    result = policy_adapter.XtacUmiPolicyAdapter(inner, convert_tcp_axes=True).infer(
        {
            "state": state,
            "images": {"left_wrist": np.zeros((3, 4, 4), np.uint8), "right_wrist": np.zeros((3, 4, 4), np.uint8)},
        }
    )

    for tcp in (LEFT, RIGHT):
        # Outbound: Flexiv -> mirrored-v1, exactly the codec encode side.
        np.testing.assert_allclose(
            gripper_frame.pose9_to_matrix(inner.request["state"][:, tcp])[:, :3, :3],
            gripper_frame.pose9_to_matrix(state[:, tcp])[:, :3, :3] @ BASIS,
            atol=1e-12,
        )
        # Inbound: mirrored-v1 -> Flexiv, the same matrix inverted.
        np.testing.assert_allclose(
            gripper_frame.pose9_to_matrix(result["actions"][:, tcp])[:, :3, :3],
            gripper_frame.pose9_to_matrix(actions[:, tcp])[:, :3, :3] @ BASIS.T,
            atol=1e-12,
        )
    # Positions and grippers are untouched by the axis mapping on both ends.
    np.testing.assert_allclose(inner.request["state"][:, UNROTATED], state[:, UNROTATED])
    np.testing.assert_allclose(result["actions"][:, UNROTATED], actions[:, UNROTATED])
