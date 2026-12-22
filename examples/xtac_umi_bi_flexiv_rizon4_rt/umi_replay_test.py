"""Offline tests for rebase and chunk-relative replay with measured and planned anchors."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rebase
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_trajectory
from examples.xtac_umi_bi_flexiv_rizon4_rt import umi_replay

LEFT, RIGHT = rebase.LEFT_TCP, rebase.RIGHT_TCP


def _rot(axis: str, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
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


def _umi_start(world_yaw_deg: float = 0.0, right_extra_yaw_deg: float = 0.0) -> np.ndarray:
    """Hands toed in and pitched 20 deg down, in a Pico world turned by ``world_yaw_deg``."""
    left = _rot("z", world_yaw_deg - 40) @ _rot("y", 20)
    right = _rot("z", world_yaw_deg + 40 + right_extra_yaw_deg) @ _rot("y", 20)
    return _vector(_pose9(left, [0.3, 0.2, -0.4]), _pose9(right, [0.3, -0.2, -0.4]))


def _home() -> np.ndarray:
    """Arms holding the same physical pose as `_umi_start(0)`, in the Flexiv TCP convention."""
    left = _rot("z", -40) @ _rot("y", 20) @ gripper_frame.UMI_AXES_IN_FLEXIV.T
    right = _rot("z", 40) @ _rot("y", 20) @ gripper_frame.UMI_AXES_IN_FLEXIV.T
    return _vector(_pose9(left, [1.0, 0.0, -0.2]), _pose9(right, [1.1, 0.0, -0.2]))


def _episode(states: np.ndarray, fps: float = 30.0) -> umi_replay.Episode:
    """action[t] = state[t+1], as the rig records."""
    return umi_replay.Episode(states=states[:-1], actions=states[1:], fps=fps)


def _moved(start: np.ndarray, offset, world_rotation: np.ndarray, steps: int) -> np.ndarray:
    """Both hands translate by ``offset`` and turn by ``world_rotation`` over ``steps`` frames."""
    frames = [start]
    rotvec = Rotation.from_matrix(world_rotation).as_rotvec()
    for k in range(1, steps + 1):
        fraction = k / steps
        delta = Rotation.from_rotvec(rotvec * fraction).as_matrix()
        sides = []
        for tcp in (LEFT, RIGHT):
            matrix = gripper_frame.pose9_to_matrix(start[tcp])
            sides.append(_pose9(delta @ matrix[:3, :3], matrix[:3, 3] + np.asarray(offset) * fraction))
        frames.append(_vector(sides[0], sides[1], grippers=(0.5 + 0.4 * fraction, 0.5 - 0.4 * fraction)))
    return np.stack(frames)


class _FakeArms:
    """A bench that reports exactly the last target it was sent.

    ``offset`` is added to the state read at the moment ``offset_after_sends`` targets
    have gone out, and ``turn`` rotates one TCP of that same read by that many degrees
    about world z, which is how a chunk boundary sees an arm that is not where the plan
    left it; every later read reports the last target again. ``on_send`` runs after each
    target, for stopping or jamming mid-run.
    """

    def __init__(self, home: np.ndarray, *, offset=None, offset_after_sends: int = 0, turn=None, clock=None) -> None:
        self._home = np.array(home, dtype=np.float64)
        self._last = self._home.copy()
        self._offset = None if offset is None else np.asarray(offset, dtype=np.float64)
        self._offset_after_sends = offset_after_sends
        self._turn = turn
        self._clock = clock
        self.rt_moving = False
        self.resets = 0
        self.reads = 0
        self.reads_at: list[int] = []
        self.sent: list[np.ndarray] = []
        self.sent_at: list[float] = []
        self.on_send = None

    def reset(self) -> None:
        self.resets += 1
        self._last = self._home.copy()

    def get_observation(self) -> dict:
        self.reads += 1
        self.reads_at.append(len(self.sent))
        state = self._last.copy()
        if len(self.sent) == self._offset_after_sends:
            if self._offset is not None:
                state = state + self._offset
            if self._turn is not None:
                state = _turned(state, *self._turn)
        return {"state": state}

    def apply_action(self, action: dict) -> None:
        target = np.asarray(action["actions"], dtype=np.float64)
        self.sent.append(target)
        self._last = target
        if self._clock is not None:
            self.sent_at.append(self._clock.now)
        if self.on_send is not None:
            self.on_send(len(self.sent))


def _offset(meters: float) -> np.ndarray:
    """A pure translation of the left TCP, the kind a lagging arm reports."""
    offset = np.zeros(20)
    offset[LEFT.start] = meters
    return offset


def _turned(state: np.ndarray, tcp: slice, deg: float) -> np.ndarray:
    """The same state with one TCP turned by ``deg`` about world z, a lagging wrist."""
    turned = state.copy()
    matrix = gripper_frame.pose9_to_matrix(state[tcp])
    matrix[:3, :3] = _rot("z", deg) @ matrix[:3, :3]
    turned[tcp] = gripper_frame.matrix_to_pose9(matrix)
    return turned


class _FakeClock:
    """A clock that only moves when something sleeps on it, so pacing is exact and instant."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# --------------------------------------------------------------------- episode


def test_load_episode_trims_41d_and_validates_action_dim(tmp_path):
    states = np.arange(3 * 41, dtype=np.float32).reshape(3, 41)
    actions = states + 1000.0
    (tmp_path / "meta").mkdir()
    (tmp_path / "data/chunk-000").mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(json.dumps({"fps": 30, "total_episodes": 1}))
    frame = pd.DataFrame(
        {
            "observation.state": list(states),
            "action": list(actions),
            "frame_index": np.arange(3),
            "episode_index": np.zeros(3, dtype=np.int64),
        }
    )
    frame.to_parquet(tmp_path / "data/chunk-000/file-000.parquet")

    episode = umi_replay.load_episode(tmp_path, 0)
    np.testing.assert_array_equal(episode.states, states[:, :20])
    np.testing.assert_array_equal(episode.actions, actions[:, :20])
    assert episode.fps == 30.0

    frame["action"] = list(actions[:, :20])
    frame.to_parquet(tmp_path / "data/chunk-000/file-000.parquet")
    with pytest.raises(ValueError, match="State/action dims differ"):
        umi_replay.load_episode(tmp_path, 0)


# ------------------------------------------------------------------ pure plan


@pytest.mark.parametrize("world_yaw_deg", [0.0, 35.0, -170.0])
def test_yaw_recovers_pico_world_heading(world_yaw_deg):
    estimate = umi_replay.estimate_yaw(_umi_start(world_yaw_deg), _home())
    # Pico-world -> arm yaw undoes the world's own turn.
    for value in (estimate.left, estimate.right, estimate.mean):
        assert np.degrees(umi_replay._wrap(value + np.radians(world_yaw_deg))) == pytest.approx(0.0, abs=1e-6)
    assert estimate.spread == pytest.approx(0.0, abs=1e-9)
    assert estimate.max_elevation_deg == pytest.approx(20.0)


def test_yaw_mean_splits_disagreement_across_the_wrap():
    estimate = umi_replay.estimate_yaw(_umi_start(175.0, right_extra_yaw_deg=10.0), _home())
    assert np.degrees(estimate.spread) == pytest.approx(10.0)
    # left = -175, right = +175 (i.e. -185): the mean is -180, not 0.
    assert abs(np.degrees(estimate.mean)) == pytest.approx(180.0)


@pytest.mark.parametrize("world_yaw_deg", [0.0, 60.0])
def test_plan_preserves_motion_in_the_arm_frame(world_yaw_deg):
    world = _rot("z", world_yaw_deg)
    # Physical motion (arm axes): 10 cm forward, 5 cm up, 30 deg about the vertical.
    offset, turn = np.array([0.10, 0.0, 0.05]), _rot("z", 30)
    start = _umi_start(world_yaw_deg)
    states = _moved(start, world @ offset, turn, steps=10)
    home = _home()

    yaw = umi_replay.estimate_yaw(start, home).mean
    plan = umi_replay.build_plan(_episode(states), home, yaw)

    assert plan.shape == (10, 20)
    for tcp in (LEFT, RIGHT):
        home_matrix = gripper_frame.pose9_to_matrix(home[tcp])
        last = gripper_frame.pose9_to_matrix(plan[-1, tcp])
        np.testing.assert_allclose(last[:3, 3], home_matrix[:3, 3] + offset, atol=1e-9)
        np.testing.assert_allclose(last[:3, :3], turn @ home_matrix[:3, :3], atol=1e-9)
    # Grippers pass through.
    np.testing.assert_allclose(plan[:, [9, 19]], states[1:, [9, 19]])


def test_first_target_is_one_source_step_from_home():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    home = _home()
    plan = umi_replay.build_plan(_episode(states), home, 0.0)
    np.testing.assert_allclose(plan[0, LEFT][:3] - home[LEFT][:3], [0.01, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(plan[0, LEFT][3:], home[LEFT][3:], atol=1e-9)


def test_speed_scale_stretches_time_and_keeps_the_path():
    states = _moved(_umi_start(), [0.10, 0.0, 0.05], _rot("z", 30), steps=10)
    home = _home()
    episode = _episode(states)
    full = umi_replay.build_plan(episode, home, 0.0)
    slow = umi_replay.build_plan(episode, home, 0.0, speed_scale=0.25)

    assert len(slow) == 40
    np.testing.assert_allclose(slow[3::4], full, atol=1e-9)
    # Halfway between two source frames: half the step, and still a valid rotation.
    np.testing.assert_allclose(slow[1, LEFT][:3] - home[LEFT][:3], [0.005, 0.0, 0.0025], atol=1e-9)
    rotation = gripper_frame.pose9_to_matrix(slow[1, LEFT])[:3, :3]
    np.testing.assert_allclose(rotation, _rot("z", 1.5) @ gripper_frame.pose9_to_matrix(home[LEFT])[:3, :3], atol=1e-9)


def test_speed_scale_always_ends_on_the_last_frame():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    episode = _episode(states)
    full = umi_replay.build_plan(episode, _home(), 0.0)
    slow = umi_replay.build_plan(episode, _home(), 0.0, speed_scale=0.3)
    np.testing.assert_allclose(slow[-1], full[-1], atol=1e-9)


# ------------------------------------------------- constructor checks, no robot


@pytest.mark.parametrize("speed_scale", [0.0, -1.0, 1.5])
def test_speed_scale_out_of_range_is_rejected(speed_scale):
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="speed_scale"):
        umi_replay.UmiReplay(_episode(states), speed_scale=speed_scale)


def test_tracker_relocalization_is_rejected_before_the_robot_is_touched():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    states[5:, LEFT.start] += 0.5
    with pytest.raises(ValueError, match="relocalization"):
        umi_replay.UmiReplay(_episode(states))


@pytest.mark.parametrize("fps", [0.0, -30.0, float("nan")])
def test_a_bad_recording_rate_is_rejected(fps):
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="fps"):
        umi_replay.UmiReplay(_episode(states, fps=fps))


def test_a_degenerate_pose_is_rejected():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    states[3, LEFT.start + 3 : LEFT.start + 6] = 0.0
    with pytest.raises(ValueError, match="invalid left TCP pose"):
        umi_replay.UmiReplay(_episode(states))


def test_chunk_relative_refuses_a_given_yaw():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="no yaw to give"):
        umi_replay.UmiReplay(_episode(states), replay_mode="chunk_relative", yaw_deg=15.0)


def test_an_unknown_mode_and_a_bad_horizon_are_rejected():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="replay_mode"):
        umi_replay.UmiReplay(_episode(states), replay_mode="open_loop")
    with pytest.raises(ValueError, match="action_horizon"):
        umi_replay.UmiReplay(_episode(states), action_horizon=0)


# ------------------------------------------------------- rebase, on a fake bench


def test_rebase_sends_the_plan_and_resets_around_it():
    states = _moved(_umi_start(), [0.10, 0.0, 0.05], _rot("z", 30), steps=10)
    replay = umi_replay.UmiReplay(_episode(states))
    arms = _FakeArms(_home())

    replay.run(arms, dry_run=False)

    assert arms.resets == 2
    np.testing.assert_allclose(np.stack(arms.sent), replay.plan, atol=1e-6)
    np.testing.assert_allclose(arms.sent[-1][LEFT][:3] - _home()[LEFT][:3], [0.10, 0.0, 0.05], atol=1e-6)
    assert replay.stop_reason is None
    # A bench that follows every target exactly has no tracking error.
    assert "mean 0.0 mm" in replay.tracking_summary()


def test_rebase_rejects_an_inconsistent_start_unless_the_yaw_is_given():
    states = _moved(_umi_start(right_extra_yaw_deg=40.0), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    arms = _FakeArms(_home())
    with pytest.raises(ValueError, match="disagree"):
        umi_replay.UmiReplay(_episode(states)).run(arms, dry_run=False)
    assert arms.sent == []

    umi_replay.UmiReplay(_episode(states), yaw_deg=0.0).run(_FakeArms(_home()), dry_run=False)


def test_rebase_rejects_vertical_fingertips_unless_the_yaw_is_given():
    start = _umi_start()
    start[LEFT] = _pose9(_rot("y", 80), [0.3, 0.2, -0.4])
    states = _moved(start, [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="too steep"):
        umi_replay.UmiReplay(_episode(states)).run(_FakeArms(_home()), dry_run=False)
    umi_replay.UmiReplay(_episode(states), yaw_deg=0.0).run(_FakeArms(_home()), dry_run=False)


def test_rebase_rejects_targets_too_far_from_home():
    states = _moved(_umi_start(), [0.80, 0.0, 0.0], np.eye(3), steps=40)
    arms = _FakeArms(_home())
    with pytest.raises(ValueError, match="from home"):
        umi_replay.UmiReplay(_episode(states)).run(arms, dry_run=False)
    assert arms.sent == []


def test_a_dry_run_builds_the_plan_and_sends_nothing():
    states = _moved(_umi_start(), [0.10, 0.0, 0.05], _rot("z", 30), steps=10)
    replay = umi_replay.UmiReplay(_episode(states))
    arms = _FakeArms(_home())

    replay.run(arms, dry_run=True)

    assert arms.sent == []
    assert arms.resets == 2
    assert replay.plan.shape == (10, 20)


# ------------------------------------------------- chunk_relative, on a fake bench


def _chunk_episode(steps: int = 120, fps: float = 300.0) -> umi_replay.Episode:
    # A fast fake bench keeps the pacing sleeps out of the test run; the rate itself is
    # exercised by the constructor checks.
    return _episode(_moved(_umi_start(), [0.10, 0.0, 0.05], _rot("z", 30), steps=steps), fps=fps)


def test_a_chunk_is_reanchored_on_the_measured_tcp():
    episode = _chunk_episode()
    preview = umi_replay.UmiReplay(episode, replay_mode="chunk_relative")
    preview.run(_FakeArms(_home()), dry_run=True)

    arms = _FakeArms(_home(), offset=_offset(0.005), offset_after_sends=50)
    replay = umi_replay.UmiReplay(episode, replay_mode="chunk_relative")
    replay.run(arms, dry_run=False)

    # The second chunk starts 5 mm from where the first one left the arm, so the whole
    # chunk is translated by exactly that much; the first chunk is untouched.
    sent = np.stack(arms.sent)
    np.testing.assert_allclose(sent[:50], preview.plan[:50], atol=1e-6)
    np.testing.assert_allclose(sent[50:] - preview.plan[50:], np.tile(_offset(0.005), (len(sent) - 50, 1)), atol=1e-6)
    # Gripper openings are never part of the correction.
    np.testing.assert_allclose(sent[:, [9, 19]], preview.plan[:, [9, 19]], atol=1e-6)
    # The chunk is exactly the recorded motion decoded onto what the arms reported, with
    # the interpolation starting from that same measured pose.
    measured = sent[49] + _offset(0.005)
    start = measured.copy()
    for dim in (9, 19):
        start[dim] = episode.states[50][dim]
    expected = replay_trajectory.resample(
        np.concatenate(
            (
                start[None],
                replay_trajectory.decode_chunk(
                    start, replay_trajectory.encode_chunk(episode.states[50], episode.actions[50:100])
                ),
            ),
            axis=0,
        ),
        1.0,
    )
    np.testing.assert_allclose(sent[50:100], expected, atol=1e-6)
    assert replay.stop_reason is None


def test_the_tail_chunk_is_not_padded(tmp_path):
    arms = _FakeArms(_home())
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)
    replay.run(arms, dry_run=False)

    assert len(arms.sent) == 120
    saved = _save(replay, tmp_path, "tail.npz")
    np.testing.assert_array_equal(saved["segment_starts"], [0, 50, 100])
    # 50 + 50 + 20 recorded actions, one target each at full speed.
    assert len(saved["sent"]) == 120


def test_slowing_down_stretches_every_chunk():
    arms = _FakeArms(_home())
    replay = umi_replay.UmiReplay(
        _chunk_episode(120), replay_mode="chunk_relative", action_horizon=50, speed_scale=0.25
    )
    replay.run(arms, dry_run=False)

    # 50/50/20 recorded actions at quarter speed: 200 + 200 + 80 control steps.
    assert len(arms.sent) == 480
    full = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)
    full.run(_FakeArms(_home()), dry_run=True)
    np.testing.assert_allclose(np.stack(arms.sent)[3::4], full.plan, atol=1e-6)


def test_the_preview_chains_the_planned_endpoints():
    episode = _chunk_episode(120)
    preview = umi_replay.UmiReplay(episode, replay_mode="chunk_relative", action_horizon=50)
    preview.run(_FakeArms(_home()), dry_run=True)

    # A bench that follows every target lands on the planned endpoints, so the real run
    # and the preview agree step for step.
    arms = _FakeArms(_home())
    umi_replay.UmiReplay(episode, replay_mode="chunk_relative", action_horizon=50).run(arms, dry_run=False)
    # The bench reports the float32 target it was sent, so compare at float32 precision.
    np.testing.assert_allclose(np.stack(arms.sent), preview.plan, atol=1e-6)


def test_a_chunk_too_far_from_the_last_target_stops_the_run():
    arms = _FakeArms(_home(), offset=_offset(0.020), offset_after_sends=50)
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)

    with pytest.raises(ValueError, match="stopping instead of re-anchoring"):
        replay.run(arms, dry_run=False)

    assert len(arms.sent) == 50
    # A guard leaves the arms where they are: no extra reset, the caller disconnects.
    assert arms.resets == 1
    assert "20.0 mm" in (replay.stop_reason or "")


def test_reanchored_chunk_must_stay_within_original_reach(monkeypatch, tmp_path):
    monkeypatch.setattr(umi_replay, "time", _FakeClock())
    states = _moved(_umi_start(), [0.1, 0.0, 0.0], np.eye(3), steps=100)
    arms = _FakeArms(_home(), offset=_offset(0.005), offset_after_sends=50)
    replay = umi_replay.UmiReplay(_episode(states), replay_mode="chunk_relative", max_displacement_m=0.102)
    with pytest.raises(ValueError, match="from home"):
        replay.run(arms, dry_run=False)

    assert len(arms.sent) == 50
    assert arms.resets == 1
    with _save(replay, tmp_path, "stopped.npz") as saved:
        assert "from home" in str(saved["stop_reason"])
        np.testing.assert_array_equal(saved["sent"], arms.sent)


def test_a_requested_stop_ends_the_run_and_resets():
    arms = _FakeArms(_home())
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)
    arms.on_send = lambda count: replay.request_stop() if count == 30 else None

    replay.run(arms, dry_run=False)

    assert len(arms.sent) == 30
    assert arms.resets == 2
    assert replay.stop_reason == "stop requested"


def test_a_busy_rt_thread_aborts_the_run():
    arms = _FakeArms(_home())
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)
    arms.on_send = lambda count: setattr(arms, "rt_moving", True) if count == 30 else None

    with pytest.raises(RuntimeError, match="rt_moving"):
        replay.run(arms, dry_run=False)

    assert len(arms.sent) == 30
    assert arms.resets == 1
    assert "rt_moving" in (replay.stop_reason or "")


def test_a_stop_requested_during_connect_never_touches_the_arms():
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative")
    # The CLI installs its stop handlers before it connects the robot.
    replay.request_stop()
    arms = _FakeArms(_home())

    replay.run(arms, dry_run=False)

    assert (arms.resets, arms.reads, arms.sent) == (0, 0, [])
    assert replay.stop_reason == "stop requested"


@pytest.mark.parametrize("anchor_mode", ["measured", "planned"])
def test_the_first_two_commands_are_one_period_apart(monkeypatch, anchor_mode):
    clock = _FakeClock()
    monkeypatch.setattr(umi_replay, "time", clock)
    arms = _FakeArms(_home(), clock=clock)
    replay = umi_replay.UmiReplay(_chunk_episode(120, fps=30.0), replay_mode="chunk_relative", anchor_mode=anchor_mode)

    replay.run(arms, dry_run=False)

    assert len(arms.sent) == 120
    assert arms.sent_at[1] - arms.sent_at[0] == pytest.approx(1 / 30.0)
    # The rate holds for the whole run: an overrun is dropped, never caught up.
    np.testing.assert_allclose(np.diff(arms.sent_at), 1 / 30.0, atol=1e-9)


def test_a_chunk_first_step_is_checked_on_the_raw_frames_before_connecting():
    episode = _chunk_episode(120)
    # A hand pose the recording never reached: the chunk at 50 would start half a metre
    # from its own first action, which a quarter-speed replay would interpolate down.
    # states and actions are views of one array here, so copy before moving the state
    # alone; the action chain must stay clean for this to be a chunk-start anomaly.
    states = episode.states.copy()
    states[50] = states[50] + _offset(0.5)
    moved = umi_replay.Episode(states=states, actions=episode.actions, fps=episode.fps)

    with pytest.raises(ValueError, match="first action of the chunk at 50"):
        umi_replay.UmiReplay(moved, replay_mode="chunk_relative", speed_scale=0.25)


def test_quarter_speed_reanchors_after_two_hundred_steps(tmp_path):
    episode = _chunk_episode(120)
    reference = umi_replay.UmiReplay(episode, replay_mode="chunk_relative", action_horizon=50, speed_scale=0.25)
    reference.run(_FakeArms(_home()), dry_run=True)

    arms = _FakeArms(_home(), offset=_offset(0.005), offset_after_sends=200)
    replay = umi_replay.UmiReplay(episode, replay_mode="chunk_relative", action_horizon=50, speed_scale=0.25)
    replay.run(arms, dry_run=False)

    sent = np.stack(arms.sent)
    assert len(sent) == 480
    # The second chunk is decoded from what the arms report after 200 control steps.
    assert 200 in arms.reads_at
    saved = _save(replay, tmp_path, "quarter.npz")
    np.testing.assert_array_equal(saved["segment_starts"], [0, 50, 100])
    np.testing.assert_allclose(saved["segment_anchors"][1] - saved["segment_previous"][1], _offset(0.005), atol=1e-6)
    np.testing.assert_allclose(sent[:200], reference.plan[:200], atol=1e-6)
    np.testing.assert_allclose(sent[200:] - reference.plan[200:], np.tile(_offset(0.005), (280, 1)), atol=1e-6)
    # Total displacement from home: the recorded motion plus the 5 mm the re-anchor added.
    np.testing.assert_allclose(
        sent[-1][LEFT][:3] - _home()[LEFT][:3],
        reference.plan[-1][LEFT][:3] - _home()[LEFT][:3] + _offset(0.005)[LEFT][:3],
        atol=1e-6,
    )


def test_the_saved_trajectory_keeps_the_planned_and_the_measured_side(tmp_path):
    arms = _FakeArms(_home(), offset=_offset(0.005), offset_after_sends=50)
    replay = umi_replay.UmiReplay(_chunk_episode(120), replay_mode="chunk_relative", action_horizon=50)
    replay.run(arms, dry_run=False)

    saved = _save(replay, tmp_path, "run.npz")
    assert saved["plan"].shape == (120, 20)
    assert saved["sent"].shape == (120, 20)
    assert saved["states"].shape == (120, 20)
    assert saved["times"].shape == (120,)
    np.testing.assert_allclose(saved["home"], _home())
    assert saved["replay_mode"] == "chunk_relative"
    assert saved["anchor_mode"] == "measured"
    assert saved["action_horizon"] == 50
    np.testing.assert_array_equal(saved["segment_starts"], [0, 50, 100])
    assert saved["segment_anchors"].shape == (3, 20)
    assert saved["segment_previous"].shape == (3, 20)
    np.testing.assert_allclose(saved["segment_anchors"][1] - saved["segment_previous"][1], _offset(0.005), atol=1e-6)


# ------------------------------------------------------- anchor_mode, same bench


def test_an_unknown_anchor_mode_and_planned_on_rebase_are_rejected():
    states = _moved(_umi_start(), [0.10, 0.0, 0.0], np.eye(3), steps=10)
    with pytest.raises(ValueError, match="anchor_mode"):
        umi_replay.UmiReplay(_episode(states), anchor_mode="preview")
    # rebase is the default mode and has no chunk anchor to preview.
    with pytest.raises(ValueError, match="planned anchoring"):
        umi_replay.UmiReplay(_episode(states), anchor_mode="planned")


@pytest.mark.parametrize(
    ("speed", "boundary", "segment", "total"),
    [(1.0, 50, 1, 120), (0.75, 67, 1, 161), (0.75, 134, 2, 161), (0.25, 400, 2, 480)],
)
def test_planned_preserves_targets_despite_boundary_errors(monkeypatch, tmp_path, speed, boundary, segment, total):
    monkeypatch.setattr(umi_replay, "time", _FakeClock())
    arms = _FakeArms(_home(), offset=_offset(0.005), turn=(LEFT, 3.0), offset_after_sends=boundary)
    replay = umi_replay.UmiReplay(
        _chunk_episode(120), replay_mode="chunk_relative", anchor_mode="planned", action_horizon=50, speed_scale=speed
    )
    replay.run(arms, dry_run=False)

    # Even at 0.75x, where 50/50/20 source actions give 67/67/27 steps, no extra boundary step is sent.
    assert len(arms.sent) == total
    np.testing.assert_array_equal(np.stack(arms.sent), replay.plan.astype(np.float32))
    saved = _save(replay, tmp_path, "planned.npz")
    assert saved["anchor_mode"] == "planned"
    np.testing.assert_array_equal(saved["segment_starts"], [0, 50, 100])
    np.testing.assert_array_equal(saved["segment_previous"][segment], saved["sent"][boundary - 1])
    np.testing.assert_array_equal(saved["segment_anchors"][segment], saved["states"][boundary])
    poses = np.stack((saved["segment_previous"][segment, LEFT], saved["segment_anchors"][segment, LEFT]))
    assert rebase.max_frame_steps(poses) == pytest.approx((0.005, 3.0), abs=1e-6)


@pytest.mark.parametrize("deviation", [{"offset": _offset(0.020)}, {"turn": (LEFT, 10.0)}])
def test_planned_stops_when_the_measured_start_is_over_the_limit(deviation):
    arms = _FakeArms(_home(), offset_after_sends=50, **deviation)
    replay = umi_replay.UmiReplay(
        _chunk_episode(120), replay_mode="chunk_relative", action_horizon=50, anchor_mode="planned"
    )

    with pytest.raises(ValueError, match=r"action 50 .*stopping replay"):
        replay.run(arms, dry_run=False)

    assert len(arms.sent) == 50
    assert arms.resets == 1
    np.testing.assert_array_equal(np.stack(arms.sent), replay.plan.astype(np.float32)[:50])


def test_a_requested_stop_in_planned_leaves_a_prefix_of_the_plan():
    arms = _FakeArms(_home())
    replay = umi_replay.UmiReplay(
        _chunk_episode(120), replay_mode="chunk_relative", action_horizon=50, anchor_mode="planned"
    )
    arms.on_send = lambda count: replay.request_stop() if count == 30 else None

    replay.run(arms, dry_run=False)

    assert len(arms.sent) == 30
    assert arms.resets == 2
    assert replay.stop_reason == "stop requested"
    np.testing.assert_array_equal(np.stack(arms.sent), replay.plan.astype(np.float32)[:30])


def _save(replay: umi_replay.UmiReplay, directory, name: str):
    replay.save_trajectory(directory / name)
    return np.load(directory / name)
