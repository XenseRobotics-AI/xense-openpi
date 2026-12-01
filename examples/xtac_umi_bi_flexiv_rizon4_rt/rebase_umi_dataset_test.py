"""Tests for the offline UMI -> Flexiv re-basing.

Every training label goes through ``rebase_poses``, so pin the teleop semantics:
the anchor lands on home, world-frame motion is preserved, and rotation deltas are
applied in the world frame (left-multiplied), independent of the gripper axes.
"""

import json

import numpy as np
import pandas as pd
import pytest

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    return rotation


def _transform(rotation: np.ndarray, translation) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def _pose9(matrix: np.ndarray) -> np.ndarray:
    return gripper_frame.matrix_to_pose9(matrix)


def _world_step(step: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Translate ``pose`` by the step's translation and rotate it about the world axes by its rotation."""
    return _transform(step[:3, :3] @ pose[:3, :3], pose[:3, 3] + step[:3, 3])


def test_anchor_maps_to_home():
    rng = np.random.default_rng(0)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    for yaw in (0.0, 0.4):
        out = gripper_frame.pose9_to_matrix(rebase.rebase_poses(_pose9(anchor), anchor, home, yaw))
        np.testing.assert_allclose(out, home, atol=1e-9)


def test_world_frame_motion_is_preserved():
    """Hand translates by d and rotates by Q about the world -> arm does the same about its home."""
    rng = np.random.default_rng(1)
    anchor = _transform(_random_rotation(rng), rng.standard_normal(3))
    home = _transform(_random_rotation(rng), rng.standard_normal(3))
    world_rotation, d = _random_rotation(rng), rng.standard_normal(3)
    moved = _transform(world_rotation @ anchor[:3, :3], anchor[:3, 3] + d)
    out = gripper_frame.pose9_to_matrix(rebase.rebase_poses(_pose9(moved), anchor, home, 0.0))
    np.testing.assert_allclose(out[:3, 3], home[:3, 3] + d, atol=1e-9)
    np.testing.assert_allclose(out[:3, :3], world_rotation @ home[:3, :3], atol=1e-9)


def test_yaw_maps_operator_forward_to_arm_x():
    """With the operator facing +y (yaw 90 deg), a hand step along +y becomes +x on the arm."""
    anchor, home = np.eye(4), _transform(np.eye(3), [0.7, 0.2, 0.1])
    moved = _transform(np.eye(3), [0.0, 0.1, 0.0])
    out = rebase.rebase_poses(_pose9(moved), anchor, home, np.pi / 2)
    np.testing.assert_allclose(out[:3], [0.8, 0.2, 0.1], atol=1e-9)


def test_max_frame_steps_catches_relocalization():
    track = np.stack([_pose9(_transform(np.eye(3), [0.001 * t, 0, 0])) for t in range(5)])
    track[3:, 0] += 0.4
    step_m, step_deg = rebase.max_frame_steps(track)
    assert step_m > 0.39
    assert step_deg < 1e-6


def _hand(matrix: np.ndarray, grip: float) -> list:
    return [*_pose9(matrix), grip]


def _write_source(root, episodes):
    """Minimal LeRobot v3 tree; ``episodes`` contains 20D, 29D or 41D state arrays."""
    rows, meta, index = [], [], 0
    for e, states in enumerate(episodes):
        for t, state in enumerate(states):
            nxt = states[min(t + 1, len(states) - 1)]
            rows.append(
                {
                    "observation.state": state.astype(np.float32),
                    "action": nxt.astype(np.float32),
                    "timestamp": np.float32(t / 30),
                    "frame_index": t,
                    "episode_index": e,
                    "index": index,
                    "task_index": 0,
                }
            )
            index += 1
        episode_meta = {"episode_index": e, "length": len(states), "dataset_from_index": index - len(states)}
        for key in ("observation.state", "action"):
            episode_meta.update({f"stats/{key}/{stat}": value for stat, value in rebase._stats(states).items()})
        episode_meta["stats/head/min"] = [0.0, 0.0, 0.0]
        meta.append(episode_meta)
    (root / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / "data/chunk-000/file-000.parquet")
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    pd.DataFrame(meta).to_parquet(root / "meta/episodes/chunk-000/file-000.parquet")
    pd.DataFrame({"task_index": [0]}, index=["task"]).to_parquet(root / "meta/tasks.parquet")
    dim = episodes[0].shape[-1]
    names = [f"d{i}" for i in range(dim)]
    features = {k: {"dtype": "float32", "shape": [dim], "names": names} for k in ("observation.state", "action")}
    (root / "meta/info.json").write_text(json.dumps({"features": features, "total_episodes": len(episodes)}))
    (root / "meta/stats.json").write_text(json.dumps({}))


@pytest.mark.parametrize("dim", [20, 29, 41])
def test_end_to_end_anchor_and_drop(tmp_path, dim):
    left0 = _transform(np.eye(3), [0.3, 0.15, -0.3])
    right0 = _transform(np.eye(3), [0.3, -0.15, -0.3])
    origin_shift = np.array([-0.17, 0.24, 0.36])  # the Pico origin differs between episodes

    def episode(shift, wiggle, jump=False):
        states = []
        for t in range(6):
            offset = shift + np.array([0.01 * t + wiggle, 0, 0])
            if jump and t >= 3:
                offset = offset + np.array([0.4, 0, 0])
            states.append(
                _hand(_transform(np.eye(3), left0[:3, 3] + offset), 1.0)
                + _hand(_transform(np.eye(3), right0[:3, 3] + offset), 0.5)
            )
        states = np.array(states)
        if dim >= 29:
            head = np.tile(_pose9(np.eye(4)), (len(states), 1))
            states = np.concatenate([states, head], axis=-1)
        if dim == 41:
            velocities = np.tile(np.arange(12, dtype=np.float32), (len(states), 1))
            states = np.concatenate([states, velocities], axis=-1)
        return states

    zero = np.zeros(3)
    src = tmp_path / "Xense/src"
    _write_source(
        src,
        [
            episode(zero, -0.01),
            episode(zero, 0.01),
            episode(zero, 0.0, jump=True),
            episode(origin_shift, -0.01),
            episode(origin_shift, 0.01),
        ],
    )
    left_home = (0.7, 0.185, 0.15, 1.0, 0.0, 0.0, 0.0)
    right_home = (0.7, -0.185, 0.15, 1.0, 0.0, 0.0, 0.0)
    rebase.main(
        rebase.Args(
            src_repo_id="Xense/src",
            dst_repo_id="Xense/dst",
            left_home=left_home,
            right_home=right_home,
            lerobot_home=tmp_path,
        )
    )

    dst = tmp_path / "Xense/dst"
    provenance = json.loads((dst / "meta/rebase.json").read_text())
    assert list(provenance["dropped_episodes"]) == ["2"]
    assert provenance["anchor"] == "episode first frame"
    # Keyed by the source episode index; the dropped episode has no anchor.
    assert list(provenance["episodes"]) == ["0", "1", "3", "4"]
    assert provenance["episode_renumbering"] == {"0": 0, "1": 1, "3": 2, "4": 3}

    out = pd.read_parquet(dst / "data/chunk-000/file-000.parquet")
    assert sorted(out["episode_index"].unique()) == [0, 1, 2, 3]
    np.testing.assert_array_equal(out["index"], np.arange(len(out)))
    states = np.stack(out["observation.state"].to_numpy())
    actions = np.stack(out["action"].to_numpy())
    assert states.shape == (24, 20)
    assert actions.shape == (24, 20)
    frames = out["frame_index"].to_numpy()
    # Every episode starts exactly at the homes, whatever its own start or origin was...
    np.testing.assert_allclose(states[frames == 0][:, :3], np.tile(left_home[:3], (4, 1)), atol=1e-6)
    np.testing.assert_allclose(states[frames == 0][:, 10:13], np.tile(right_home[:3], (4, 1)), atol=1e-6)
    # ...and keeps its motion from there: 1 cm along +x per frame.
    np.testing.assert_allclose(states[frames == 5][:, 0], np.full(4, left_home[0] + 0.05), atol=1e-6)
    np.testing.assert_allclose(states[:, [9, 19]], np.tile([1.0, 0.5], (len(states), 1)))

    info = json.loads((dst / "meta/info.json").read_text())
    assert info["features"]["observation.state"]["shape"] == [20]
    assert info["features"]["action"]["shape"] == [20]
    assert len(info["features"]["observation.state"]["names"]) == 20
    assert len(info["features"]["action"]["names"]) == 20
    assert info["total_episodes"] == 4
    episodes = pd.read_parquet(dst / "meta/episodes/chunk-000/file-000.parquet")
    np.testing.assert_array_equal(episodes["dataset_from_index"], [0, 6, 12, 18])
    global_stats = json.loads((dst / "meta/stats.json").read_text())
    for key in ("observation.state", "action"):
        for _, episode_meta in episodes.iterrows():
            group = out[out["episode_index"] == episode_meta["episode_index"]]
            values = np.stack(group[key].to_numpy()).astype(np.float64)
            for stat in ("min", "max", "mean", "std"):
                expected = getattr(values, stat)(axis=0)
                np.testing.assert_allclose(episode_meta[f"stats/{key}/{stat}"], expected, atol=1e-7)
            np.testing.assert_array_equal(episode_meta[f"stats/{key}/count"], [len(values)])
            for q in (0.01, 0.1, 0.5, 0.9, 0.99):
                np.testing.assert_allclose(
                    episode_meta[f"stats/{key}/q{int(q * 100):02d}"], np.quantile(values, q, axis=0), atol=1e-7
                )
        values = np.stack(out[key].to_numpy()).astype(np.float64)
        np.testing.assert_allclose(global_stats[key]["mean"], values.mean(axis=0))
        np.testing.assert_allclose(global_stats[key]["q99"], np.quantile(values, 0.99, axis=0))
    assert "stats/head/min" in episodes


def test_invalid_source_preserves_destination(tmp_path):
    """A source that cannot be re-based must not cost the dataset already at the destination."""
    _write_source(tmp_path / "Xense/src", [np.zeros((2, 14))])
    dst = tmp_path / "Xense/dst"
    dst.mkdir()
    sentinel = dst / "existing.txt"
    sentinel.write_text("keep existing dataset")
    with pytest.raises(SystemExit, match="Expected 20D, 29D or 41D"):
        rebase.main(
            rebase.Args(
                src_repo_id="Xense/src",
                dst_repo_id="Xense/dst",
                left_home=(0.7, 0.2, 0.1, 1.0, 0.0, 0.0, 0.0),
                right_home=(0.7, -0.2, 0.1, 1.0, 0.0, 0.0, 0.0),
                lerobot_home=tmp_path,
                overwrite=True,
            )
        )
    assert sentinel.read_text() == "keep existing dataset"


@pytest.mark.parametrize("yaw_from_head", [True, False])
def test_headset_yaw_is_removed_per_episode(tmp_path, yaw_from_head):
    """Each episode uses its own first-frame headset yaw: operator-forward becomes +x on the arm."""

    def episode(head_yaw):
        forward = rebase.rot_z(head_yaw) @ np.array([0.05, 0.0, 0.0])
        head = _pose9(_transform(rebase.rot_z(head_yaw), np.zeros(3)))
        states = []
        for t in range(2):
            hand = _transform(np.eye(3), forward * t)
            states.append([*_hand(hand, 1.0), *_hand(hand, 0.5), *head])
        return np.array(states)

    _write_source(tmp_path / "Xense/src", [episode(0.0), episode(np.pi / 2)])
    home = (0.7, 0.2, 0.1, 1.0, 0.0, 0.0, 0.0)
    rebase.main(
        rebase.Args(
            src_repo_id="Xense/src",
            dst_repo_id="Xense/dst",
            left_home=home,
            right_home=home,
            lerobot_home=tmp_path,
            yaw_from_head=yaw_from_head,
        )
    )

    dst = tmp_path / "Xense/dst"
    out = pd.read_parquet(dst / "data/chunk-000/file-000.parquet")
    last = np.stack(out["observation.state"].to_numpy())[out["frame_index"].to_numpy() == 1]
    second_episode_step = [0.05, 0.0, 0.0] if yaw_from_head else [0.0, 0.05, 0.0]
    np.testing.assert_allclose(last[:, :3] - home[:3], [[0.05, 0.0, 0.0], second_episode_step], atol=1e-6)
    yaws = [e["yaw_deg"] for e in json.loads((dst / "meta/rebase.json").read_text())["episodes"].values()]
    np.testing.assert_allclose(yaws, [0.0, 90.0] if yaw_from_head else [0.0, 0.0], atol=1e-4)


def test_every_episode_starts_at_home_and_keeps_its_motion(tmp_path):
    """Each episode's first frame lands on the homes; its motion from there is kept as is."""
    rng = np.random.default_rng(3)

    def episode(left_start, right_start, turn):
        states = []
        for t in range(5):
            step = _transform(rebase.rot_z(turn * t), [0.02 * t, -0.01 * t, 0.005 * t])
            states.append(_hand(_world_step(step, left_start), 1.0) + _hand(_world_step(step, right_start), 0.5))
        return np.array(states)

    starts = [
        (
            _transform(_random_rotation(rng), rng.standard_normal(3)),
            _transform(_random_rotation(rng), rng.standard_normal(3)),
        )
        for _ in range(3)
    ]
    src = tmp_path / "Xense/src"
    _write_source(src, [episode(left, right, 0.1 * (i + 1)) for i, (left, right) in enumerate(starts)])
    left_home = (0.7, 0.185, 0.15, 0.5, 0.5, 0.5, 0.5)
    right_home = (0.7, -0.185, 0.15, 1.0, 0.0, 0.0, 0.0)
    rebase.main(
        rebase.Args(
            src_repo_id="Xense/src",
            dst_repo_id="Xense/dst",
            left_home=left_home,
            right_home=right_home,
            lerobot_home=tmp_path,
            yaw_from_head=False,
            max_step_m=1.0,
            max_step_deg=180.0,
        )
    )

    dst = tmp_path / "Xense/dst"
    provenance = json.loads((dst / "meta/rebase.json").read_text())
    assert list(provenance["episodes"]) == ["0", "1", "2"]
    out = pd.read_parquet(dst / "data/chunk-000/file-000.parquet")
    states = np.stack(out["observation.state"].to_numpy()).astype(np.float64)
    frames, episodes = out["frame_index"].to_numpy(), out["episode_index"].to_numpy()
    for tcp, home in ((rebase.LEFT_TCP, left_home), (rebase.RIGHT_TCP, right_home)):
        home_matrix = rebase.home_to_matrix(home)
        poses = gripper_frame.pose9_to_matrix(states[:, tcp])
        np.testing.assert_allclose(poses[frames == 0], np.tile(home_matrix, (3, 1, 1)), atol=1e-6)
        for e in range(3):
            for t in range(5):
                step = _transform(rebase.rot_z(0.1 * (e + 1) * t), [0.02 * t, -0.01 * t, 0.005 * t])
                got = poses[(episodes == e) & (frames == t)][0]
                np.testing.assert_allclose(got, _world_step(step, home_matrix), atol=1e-6)
