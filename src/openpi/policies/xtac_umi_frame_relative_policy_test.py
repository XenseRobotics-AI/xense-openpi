"""Unit tests for the frame-relative XTac-UMI transforms.

The contract these tests pin: the model never sees a pose in the Pico world frame.
Actions are expressed relative to the previous target or the current observation.
``XtacUmiFrameAbsolutePoses`` restores them in the robot's coordinate system.
Everything here works on 20D hand-only data and on 29D
G1 data that keeps the headset pose, on single samples and on the batches the
norm-stats path feeds in.
"""

import numpy as np
import pytest

from openpi.policies import xtac_umi_common
from openpi.policies import xtac_umi_frame_relative_policy as frame_relative
from openpi.training import config as _config
import openpi.transforms as _transforms

_IDENTITY9 = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=float)


def _random_pose9(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    rotation = np.linalg.qr(rng.normal(size=(*shape, 3, 3)))[0]
    return np.concatenate((rng.normal(size=(*shape, 3)), rotation[..., :, 0], rotation[..., :, 1]), axis=-1)


def _random_hands(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    grippers = rng.uniform(size=(*shape, 2))
    return np.concatenate(
        (_random_pose9(rng, shape), grippers[..., :1], _random_pose9(rng, shape), grippers[..., 1:]), axis=-1
    )


def _random_g1(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return np.concatenate((_random_hands(rng, shape), _random_pose9(rng, shape)), axis=-1)


def _transform_hands(world_from_old: np.ndarray, hands: np.ndarray) -> np.ndarray:
    """Re-express both TCP poses in another world frame: T -> W @ T."""
    out = hands.copy()
    for tcp in (frame_relative.LEFT_TCP, frame_relative.RIGHT_TCP):
        pose = hands[..., tcp]
        rotation = world_from_old[:3, :3]
        out[..., tcp] = np.concatenate(
            (
                pose[..., :3] @ rotation.T + world_from_old[:3, 3],
                pose[..., 3:6] @ rotation.T,
                pose[..., 6:9] @ rotation.T,
            ),
            axis=-1,
        )
    return out


def _transform_poses(world_from_old: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Re-express every 9D pose block (hands, and the head when 29D) in another world frame."""
    out = _transform_hands(world_from_old, vector)
    if vector.shape[-1] == frame_relative.G1_STATE_DIM:
        rotation = world_from_old[:3, :3]
        head = vector[..., frame_relative.HEAD_POSE]
        out[..., frame_relative.HEAD_POSE] = np.concatenate(
            (
                head[..., :3] @ rotation.T + world_from_old[:3, 3],
                head[..., 3:6] @ rotation.T,
                head[..., 6:9] @ rotation.T,
            ),
            axis=-1,
        )
    return out


def _random_rigid(rng: np.random.Generator) -> np.ndarray:
    world_from_old = np.eye(4)
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    world_from_old[:3, :3] = rotation
    world_from_old[:3, 3] = rng.normal(size=3)
    return world_from_old


def _example() -> dict:
    return xtac_umi_common.make_xtac_umi_example()


# ---- state/actions layout gate ---------------------------------------------


def test_state_actions_keep_the_headset_pose_when_asked():
    sample = {"state": np.arange(29, dtype=np.float32), "actions": np.ones((3, 29), dtype=np.float32)}
    result = frame_relative.XtacUmiStateActions(use_head_pose=True)(sample)

    np.testing.assert_array_equal(result["state"], sample["state"])
    np.testing.assert_array_equal(result["actions"], sample["actions"])
    # Later transforms write in place; the caller's arrays must not be touched.
    assert result["state"] is not sample["state"]
    assert result["actions"] is not sample["actions"]


def test_state_actions_drop_the_headset_pose_by_default():
    sample = {"state": np.arange(29, dtype=np.float32), "actions": np.ones((3, 29), dtype=np.float32)}
    result = frame_relative.XtacUmiStateActions()(sample)

    assert result["state"].shape == (20,)
    assert result["actions"].shape == (3, 20)
    np.testing.assert_array_equal(result["state"], sample["state"][:20])
    np.testing.assert_array_equal(result["actions"], sample["actions"][:, :20])
    np.testing.assert_array_equal(sample["actions"], np.ones((3, 29), dtype=np.float32))


def test_hand_only_config_accepts_20d_state_at_inference():
    sample = {"state": np.arange(20, dtype=np.float32)}
    result = frame_relative.XtacUmiStateActions(use_head_pose=False)(sample)
    np.testing.assert_array_equal(result["state"], sample["state"])


def test_state_actions_slice_the_last_dim_of_a_batch():
    state = np.arange(3 * 2 * 29, dtype=np.float32).reshape(3, 2, 29)
    actions = np.ones((3, 4, 29), dtype=np.float32)
    result = frame_relative.XtacUmiStateActions()({"state": state, "actions": actions})

    assert result["state"].shape == (3, 2, 20)
    assert result["actions"].shape == (3, 4, 20)
    np.testing.assert_array_equal(result["state"], state[..., :20])


@pytest.mark.parametrize(("dims", "use_head_pose"), [(20, True), (28, False), (28, True), (41, False), (41, True)])
def test_state_actions_reject_unexpected_recording_layout(dims, use_head_pose):
    with pytest.raises(ValueError, match="XTac-UMI state must have"):
        frame_relative.XtacUmiStateActions(use_head_pose=use_head_pose)({"state": np.zeros(dims)})


def test_use_head_pose_requires_29d():
    with pytest.raises(ValueError, match="use_head_pose=True"):
        frame_relative.XtacUmiStateActions(use_head_pose=True)({"state": np.zeros(20)})


def test_state_actions_slice_state_and_actions_independently():
    """Each key is gated on its own: a hand-only policy can get 20D state with 29D actions."""
    result = frame_relative.XtacUmiStateActions()(
        {"state": np.arange(20, dtype=np.float32), "actions": np.ones((4, 29), dtype=np.float32)}
    )

    assert result["state"].shape == (20,)
    assert result["actions"].shape == (4, 20)
    np.testing.assert_array_equal(result["actions"], np.ones((4, 20), dtype=np.float32))


def test_state_actions_reject_actions_of_the_wrong_width():
    with pytest.raises(ValueError, match="XTac-UMI actions must have"):
        frame_relative.XtacUmiStateActions()({"state": np.zeros(20), "actions": np.zeros((4, 28))})


# ---- frame-relative poses ---------------------------------------------------


def test_frame_relative_example_and_grippers_stay_absolute():
    """3 cm along the fingertips and a 90 deg yaw read as such, in the moving frame."""
    previous = np.zeros(20)
    previous[frame_relative.LEFT_TCP] = [0.5, 0.2, 0.3, 0, 1, 0, -1, 0, 0]  # fingertips along world +y
    previous[frame_relative.RIGHT_TCP] = [0.5, -0.2, 0.3, 0, 1, 0, -1, 0, 0]
    previous[[9, 19]] = [0.8, 0.6]
    current = previous.copy()
    current[1] += 0.03  # left: 3 cm along world +y = along its own fingertips
    current[13:19] = [-1, 0, 0, 0, -1, 0]  # right: yawed 90 deg left
    current[[9, 19]] = [0.4, 0.3]

    out = frame_relative.XtacUmiFrameRelativePoses()({"state": np.stack((previous, current))})

    np.testing.assert_allclose(out["state"][frame_relative.LEFT_TCP], [0.03, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(out["state"][frame_relative.RIGHT_TCP], [0, 0, 0, 0, 1, 0, -1, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(out["state"][[9, 19]], [0.4, 0.3])
    np.testing.assert_array_equal(out[_transforms.INFERENCE_CONTEXT_KEY]["absolute_state"], current)


@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_first_frame_is_identity(dim):
    """At an episode start the loader clamps the previous frame to the frame itself."""
    rng = np.random.default_rng(3)
    frame = _random_g1(rng, ())[:dim]
    out = frame_relative.XtacUmiFrameRelativePoses()({"state": np.stack((frame, frame))})
    for pose in frame_relative._pose_slices(dim):
        np.testing.assert_allclose(out["state"][pose], _IDENTITY9, atol=1e-9)


@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_actions_chain_from_the_current_state(dim):
    rng = np.random.default_rng(4)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (5,))[..., :dim]
    out = frame_relative.XtacUmiFrameRelativePoses()({"state": state, "actions": actions})["actions"]

    before = np.concatenate((state[1:], actions[:-1]))
    for pose in frame_relative._pose_slices(dim):
        np.testing.assert_allclose(
            out[:, pose], frame_relative._relative_pose9(before[:, pose], actions[:, pose]), atol=1e-9
        )
    np.testing.assert_array_equal(out[:, [9, 19]], actions[:, [9, 19]])


@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_is_world_frame_invariant(dim):
    """Nothing about the Pico world frame (origin, heading) reaches the model."""
    rng = np.random.default_rng(5)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (6,))[..., :dim]
    world_from_old = _random_rigid(rng)
    transform = frame_relative.XtacUmiFrameRelativePoses()

    original = transform({"state": state, "actions": actions})
    moved = transform(
        {"state": _transform_poses(world_from_old, state), "actions": _transform_poses(world_from_old, actions)}
    )

    np.testing.assert_allclose(moved["state"], original["state"], atol=1e-9)
    np.testing.assert_allclose(moved["actions"], original["actions"], atol=1e-9)


@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_round_trips_through_inference_context(dim):
    """Chaining the relative actions onto the robot's current pose gives back absolute actions,
    in whatever frame that pose is in."""
    rng = np.random.default_rng(6)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (4,))[..., :dim]
    relative = frame_relative.XtacUmiFrameRelativePoses()({"state": state, "actions": actions})["actions"]

    robot_from_pico = _random_rigid(rng)
    robot_state = _transform_poses(robot_from_pico, state)
    inference = frame_relative.XtacUmiFrameRelativePoses()({"state": robot_state})
    padded = np.concatenate((relative, np.zeros((4, 32 - dim))), axis=-1)
    outputs = frame_relative.XtacUmiFrameAbsolutePoses()(
        {"actions": padded, _transforms.INFERENCE_CONTEXT_KEY: inference[_transforms.INFERENCE_CONTEXT_KEY]}
    )

    assert outputs["actions"].shape == (4, dim)
    np.testing.assert_allclose(outputs["actions"], _transform_poses(robot_from_pico, actions), atol=1e-6)
    assert _transforms.INFERENCE_CONTEXT_KEY not in outputs


def test_frame_relative_requires_two_state_frames():
    with pytest.raises(ValueError, match=r"[..., 2, D]"):
        frame_relative.XtacUmiFrameRelativePoses()({"state": np.zeros(20)})


def test_frame_relative_rejects_actions_of_another_width():
    rng = np.random.default_rng(8)
    state = _random_g1(rng, (2,))
    with pytest.raises(ValueError, match="actions are 20D but state is 29D"):
        frame_relative.XtacUmiFrameRelativePoses()({"state": state, "actions": np.zeros((3, 20))})


def test_frame_absolute_requires_the_stashed_state():
    with pytest.raises(ValueError, match="absolute state stashed by XtacUmiFrameRelativePoses"):
        frame_relative.XtacUmiFrameAbsolutePoses()({"actions": np.zeros((4, 32))})


def test_frame_absolute_refuses_actions_narrower_than_the_stashed_state():
    """A 20D model output cannot drive a 29D state; say so instead of broadcasting garbage."""
    rng = np.random.default_rng(9)
    state = _random_g1(rng, (2,))
    inference = frame_relative.XtacUmiFrameRelativePoses()({"state": state})
    context = inference[_transforms.INFERENCE_CONTEXT_KEY]
    with pytest.raises(ValueError, match="Model actions are 20D but the stashed state is 29D"):
        frame_relative.XtacUmiFrameAbsolutePoses()(
            {"actions": np.zeros((4, 20)), _transforms.INFERENCE_CONTEXT_KEY: context}
        )


def test_frame_absolute_passes_data_without_actions_through():
    data = {"actions_original": np.zeros((4, 32))}
    assert frame_relative.XtacUmiFrameAbsolutePoses()(data) is data


# ---- batches ----------------------------------------------------------------


@pytest.mark.parametrize("mode", ["frame_relative", "chunk_relative"])
@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_batches_match_per_sample(dim, mode):
    """The norm-stats path hands over [batch, 2, D] / [batch, horizon, D]."""
    rng = np.random.default_rng(14)
    state = _random_g1(rng, (3, 2))[..., :dim]
    actions = _random_g1(rng, (3, 5))[..., :dim]
    transform = frame_relative.XtacUmiFrameRelativePoses(action_representation=mode)

    batched = transform({"state": state, "actions": actions})
    singles = [transform({"state": state[i], "actions": actions[i]}) for i in range(len(state))]

    np.testing.assert_allclose(batched["state"], np.stack([single["state"] for single in singles]), atol=1e-9)
    np.testing.assert_allclose(batched["actions"], np.stack([single["actions"] for single in singles]), atol=1e-9)


@pytest.mark.parametrize("mode", ["frame_relative", "chunk_relative"])
@pytest.mark.parametrize("dim", [20, 29])
def test_frame_relative_batch_round_trips_through_inference_context(dim, mode):
    rng = np.random.default_rng(15)
    state = _random_g1(rng, (3, 2))[..., :dim]
    actions = _random_g1(rng, (3, 4))[..., :dim]
    transform = frame_relative.XtacUmiFrameRelativePoses(action_representation=mode)
    relative = transform({"state": state, "actions": actions})["actions"]

    robot_from_pico = _random_rigid(rng)
    inference = transform({"state": _transform_poses(robot_from_pico, state)})
    padded = np.concatenate((relative, np.zeros((3, 4, 32 - dim))), axis=-1)
    outputs = frame_relative.XtacUmiFrameAbsolutePoses(action_representation=mode)(
        {"actions": padded, _transforms.INFERENCE_CONTEXT_KEY: inference[_transforms.INFERENCE_CONTEXT_KEY]}
    )

    assert _transforms.INFERENCE_CONTEXT_KEY not in outputs
    assert outputs["actions"].shape == (3, 4, dim)
    np.testing.assert_allclose(outputs["actions"], _transform_poses(robot_from_pico, actions), atol=1e-6)


def test_frame_relative_batch_stashes_every_current_frame():
    rng = np.random.default_rng(16)
    state = _random_g1(rng, (3, 2))
    inference = frame_relative.XtacUmiFrameRelativePoses()({"state": state})

    stashed = inference[_transforms.INFERENCE_CONTEXT_KEY]["absolute_state"]
    assert stashed.shape == (3, 29)
    np.testing.assert_array_equal(stashed, state[:, 1])


# ---- episode-start anchor ---------------------------------------------------


def test_episode_start_anchor_state_is_pose_since_the_first_frame():
    rng = np.random.default_rng(11)
    start = _random_g1(rng, ())
    current = _random_g1(rng, ())
    transform = frame_relative.XtacUmiFrameRelativePoses(state_anchor="episode_start")
    out = transform({"state": np.stack((start, current))})

    for pose in frame_relative._pose_slices(29):
        np.testing.assert_allclose(
            out["state"][pose], frame_relative._relative_pose9(start[pose], current[pose]), atol=1e-9
        )
    np.testing.assert_array_equal(out["state"][[9, 19]], current[[9, 19]])


def test_episode_start_anchor_is_identity_at_the_first_frame():
    rng = np.random.default_rng(12)
    first = _random_g1(rng, ())
    out = frame_relative.XtacUmiFrameRelativePoses(state_anchor="episode_start")({"state": np.stack((first, first))})
    for pose in frame_relative._pose_slices(29):
        np.testing.assert_allclose(out["state"][pose], _IDENTITY9, atol=1e-9)


def test_episode_start_anchor_grows_with_progress_and_cancels_the_world_frame():
    """Unlike the per-frame form, the state distinguishes where in the episode we are."""
    rng = np.random.default_rng(13)
    start = _random_g1(rng, ())
    later = start.copy()
    later[1] += 0.25  # left hand 25 cm along world +z

    per_frame = frame_relative.XtacUmiFrameRelativePoses()({"state": np.stack((start, start))})
    from_start = frame_relative.XtacUmiFrameRelativePoses(state_anchor="episode_start")(
        {"state": np.stack((start, later))}
    )
    # Per-frame motion at rest is the identity; the episode-start form carries 25 cm.
    assert np.linalg.norm(per_frame["state"][:3]) < 1e-9
    assert np.linalg.norm(from_start["state"][:3]) > 0.2

    world = _random_rigid(rng)
    moved = frame_relative.XtacUmiFrameRelativePoses(state_anchor="episode_start")(
        {"state": np.stack((_transform_poses(world, start), _transform_poses(world, later)))}
    )
    np.testing.assert_allclose(moved["state"], from_start["state"], atol=1e-9)


@pytest.mark.parametrize(("mode", "expected_prefix"), [("frame_relative", [1.0, 3.0]), ("chunk_relative", [1.0, 4.0])])
def test_infer_reencodes_rtc_prefix_and_restores_absolute_actions(tmp_path, monkeypatch, mode, expected_prefix):
    """Echo an RTC prefix through the full policy, including model padding."""
    import torch

    from openpi.policies import policy

    class EchoPrefix(torch.nn.Module):
        def sample_actions(self, device, observation, prev_chunk_left_over):
            np.testing.assert_allclose(observation.state[0, 0], 2.0)
            np.testing.assert_allclose(prev_chunk_left_over[0, :, 0], expected_prefix)
            return prev_chunk_left_over

    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: _transforms.Group())
    factory = _config.LeRobotXtacUmiFrameRelativeDataConfig(action_representation=mode)
    config = factory.create(tmp_path, _config.pi0_config.Pi0Config())
    server = policy.Policy(
        EchoPrefix(),
        is_pytorch=True,
        transforms=[*config.data_transforms.inputs, _transforms.PadStatesAndActions(32)],
        output_transforms=config.data_transforms.outputs,
    )
    state = np.zeros((2, 20), dtype=np.float32)
    state[:, [3, 7, 13, 17]] = 1
    state[:, 0] = [4, 6]
    actions = state.copy()
    actions[:, 0] = [7, 10]
    actions[:, 9] = [0.1, 0.2]
    images = {key: np.zeros((3, 4, 4), dtype=np.uint8) for key in ("left_wrist", "right_wrist")}
    result = server.infer({"state": state, "images": images}, prev_chunk_left_over=actions)
    np.testing.assert_allclose(result["actions"], actions)
    assert _transforms.INFERENCE_CONTEXT_KEY not in result


@pytest.mark.parametrize("state_anchor", ["previous_frame", "episode_start"])
@pytest.mark.parametrize("mode", ["frame_relative", "chunk_relative"])
def test_frame_relative_pipeline_and_norm_stats_match(tmp_path, monkeypatch, state_anchor, mode):
    """Training transforms and the parquet norm-stats path agree on a 29D G1 episode."""
    import pathlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from scripts import compute_norm_stats

    monkeypatch.setattr(_config.ModelTransformFactory, "__call__", lambda self, model: _transforms.Group())
    config = _config.LeRobotXtacUmiFrameRelativeDataConfig(
        repo_id="fake_g1", use_head_pose=True, state_anchor=state_anchor, action_representation=mode
    ).create(tmp_path, _config.pi0_config.Pi0Config(pi05=True))

    rng = np.random.default_rng(7)
    lengths, horizon = (6, 4), 3
    frames = _random_g1(rng, (sum(lengths),)).astype(np.float32)
    episode = np.repeat(np.arange(len(lengths)), lengths)
    frame_index = np.concatenate([np.arange(n) for n in lengths])
    # action[t] is the pose at t + 1 (the last frame repeats itself), as in G1 recordings.
    actions = frames.copy()
    for start, n in zip(np.cumsum((0, *lengths[:-1])), lengths, strict=True):
        actions[start : start + n - 1] = frames[start + 1 : start + n]

    root = pathlib.Path(tmp_path) / "ds"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text('{"fps": 30}')
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": episode,
                "frame_index": frame_index,
                "observation.state": list(frames),
                "action": list(actions),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )

    loader, _ = compute_norm_stats.create_parquet_dataloader(config, horizon, batch_size=1000, dataset_root=root)
    (batch,) = list(loader)
    assert batch["state"].shape == (sum(lengths), 29)
    assert batch["actions"].shape == (sum(lengths), horizon, 29)

    pipeline = _transforms.compose(config.data_transforms.inputs)
    for i in range(sum(lengths)):
        start = int(np.flatnonzero(episode == episode[i])[0])
        end = start + lengths[episode[i]]
        anchor = frames[start] if state_anchor == "episode_start" else frames[max(i - 1, start)]
        sample = _example()
        sample["state"] = np.stack((anchor, frames[i]))
        sample["actions"] = actions[np.minimum(np.arange(i, i + horizon), end - 1)]
        trained = pipeline(sample)
        np.testing.assert_allclose(batch["state"][i], trained["state"], atol=1e-5)
        np.testing.assert_allclose(batch["actions"][i], trained["actions"], atol=1e-5)
    # Each episode's first frame has identity motion.
    for start in (0, lengths[0]):
        for pose in frame_relative._pose_slices(29):
            np.testing.assert_allclose(batch["state"][start, pose], _IDENTITY9, atol=1e-5)


# ---- chunk-relative actions -------------------------------------------------


def _chunk_encoder(**kwargs) -> frame_relative.XtacUmiFrameRelativePoses:
    return frame_relative.XtacUmiFrameRelativePoses(action_representation="chunk_relative", **kwargs)


def _chunk_decoder() -> frame_relative.XtacUmiFrameAbsolutePoses:
    return frame_relative.XtacUmiFrameAbsolutePoses(action_representation="chunk_relative")


def test_action_representation_defaults_to_frame_relative():
    assert frame_relative.XtacUmiFrameRelativePoses().action_representation == "frame_relative"
    assert frame_relative.XtacUmiFrameAbsolutePoses().action_representation == "frame_relative"


@pytest.mark.parametrize(
    "transform_cls", [frame_relative.XtacUmiFrameRelativePoses, frame_relative.XtacUmiFrameAbsolutePoses]
)
def test_action_representation_rejects_unknown_values(transform_cls):
    """The Literal annotation is not enforced at runtime, so an unknown value must fail."""
    with pytest.raises(ValueError, match="action_representation must be"):
        transform_cls(action_representation="absolute")


def test_chunk_relative_reads_rotation_from_the_current_observation():
    """A later step still measures from T_t: 3 cm along the fingertips, then a 90 deg yaw."""
    current = np.zeros(20)
    current[frame_relative.LEFT_TCP] = [0.5, 0.2, 0.3, 0, 1, 0, -1, 0, 0]  # fingertips along world +y
    current[frame_relative.RIGHT_TCP] = [0.5, -0.2, 0.3, 0, 1, 0, -1, 0, 0]
    current[[9, 19]] = [0.8, 0.6]
    actions = np.stack([current.copy(), current.copy(), current.copy()])
    actions[1, 1] += 0.03  # left: 3 cm along world +y = along its own fingertips
    actions[1, 11] += 0.10  # right: 10 cm along world +y
    actions[2, 13:19] = [-1, 0, 0, 0, -1, 0]  # right: yawed 90 deg left
    actions[:, [9, 19]] = [0.4, 0.3]

    out = _chunk_encoder()({"state": np.stack((current, current)), "actions": actions})["actions"]

    np.testing.assert_allclose(out[0, frame_relative.LEFT_TCP], _IDENTITY9, atol=1e-9)
    np.testing.assert_allclose(out[1, frame_relative.LEFT_TCP], [0.03, 0, 0, 1, 0, 0, 0, 1, 0], atol=1e-9)
    np.testing.assert_allclose(out[1, 10:13], [0.10, 0, 0], atol=1e-9)
    # Step 2 returns to the original position with a 90 degree yaw.
    np.testing.assert_allclose(out[2, frame_relative.RIGHT_TCP], [0, 0, 0, 0, 1, 0, -1, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(out[:, [9, 19]], np.tile([0.4, 0.3], (3, 1)))


@pytest.mark.parametrize("dim", [20, 29])
def test_chunk_relative_every_step_measures_from_the_current_state(dim):
    """inv(T_t) @ A_k for every k, hands and head alike."""
    rng = np.random.default_rng(21)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (5,))[..., :dim]

    out = _chunk_encoder()({"state": state, "actions": actions})["actions"]

    current = np.broadcast_to(state[1], actions.shape)  # the same T_t for every step
    for pose in frame_relative._pose_slices(dim):
        np.testing.assert_allclose(
            out[:, pose], frame_relative._relative_pose9(current[:, pose], actions[:, pose]), atol=1e-9
        )
    np.testing.assert_array_equal(out[:, [9, 19]], actions[:, [9, 19]])


@pytest.mark.parametrize("dim", [20, 29])
def test_chunk_relative_matches_the_chain_only_on_the_first_step(dim):
    rng = np.random.default_rng(26)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (4,))[..., :dim]

    chained = frame_relative.XtacUmiFrameRelativePoses()({"state": state, "actions": actions})["actions"]
    chunked = _chunk_encoder()({"state": state, "actions": actions})["actions"]

    np.testing.assert_allclose(chunked[0], chained[0], atol=1e-9)
    assert not np.allclose(chunked[1:], chained[1:], atol=1e-6)


@pytest.mark.parametrize("dim", [20, 29])
def test_chunk_relative_encoding_ignores_earlier_steps(dim):
    """Moving an earlier action leaves the later deltas exactly as they were."""
    rng = np.random.default_rng(22)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (5,))[..., :dim]
    transform = _chunk_encoder()

    original = transform({"state": state, "actions": actions})["actions"]
    moved = actions.copy()
    moved[0] = _random_g1(rng, ())[:dim]
    perturbed = transform({"state": state, "actions": moved})["actions"]

    np.testing.assert_allclose(perturbed[1:], original[1:], atol=1e-9)


@pytest.mark.parametrize("dim", [20, 29])
def test_chunk_relative_decoding_ignores_earlier_steps(dim):
    """T_t @ dT_k per step: one delta cannot move another step's absolute pose."""
    rng = np.random.default_rng(23)
    state = _random_g1(rng, (2,))[..., :dim]
    actions = _random_g1(rng, (4,))[..., :dim]
    encode = _chunk_encoder()
    context = encode({"state": state})[_transforms.INFERENCE_CONTEXT_KEY]
    delta = encode({"state": state, "actions": actions})["actions"]

    decode = _chunk_decoder()
    original = decode({"actions": delta.copy(), _transforms.INFERENCE_CONTEXT_KEY: context})["actions"]
    moved = delta.copy()
    moved[1] = _random_g1(rng, ())[:dim]
    perturbed = decode({"actions": moved, _transforms.INFERENCE_CONTEXT_KEY: context})["actions"]

    np.testing.assert_allclose(original, actions, atol=1e-9)
    np.testing.assert_allclose(perturbed[[0, 2, 3]], original[[0, 2, 3]], atol=1e-9)


@pytest.mark.parametrize("state_anchor", ["previous_frame", "episode_start"])
def test_chunk_relative_leaves_the_state_encoding_alone(state_anchor):
    """action_representation picks the actions only; state_anchor still owns the state."""
    rng = np.random.default_rng(25)
    state = _random_g1(rng, (2,))
    actions = _random_g1(rng, (3,))

    chained = frame_relative.XtacUmiFrameRelativePoses(state_anchor=state_anchor)({"state": state, "actions": actions})
    chunked = _chunk_encoder(state_anchor=state_anchor)({"state": state, "actions": actions})

    np.testing.assert_allclose(chunked["state"], chained["state"], atol=1e-12)
