"""No-hardware coverage for the replay CLI, driving the real umi_replay.UmiReplay.

Only the boundaries are faked: the dataset path, the recipe decode and the bench.
"""

import signal
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("lerobot", reason="robot client deps not installed")

import examples.run_config as _run_config
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay
from examples.xtac_umi_bi_flexiv_rizon4_rt import umi_replay

# UMI axes in the Flexiv TCP frame: the same physical hand pose, in the driver's axes.
_UMI_IN_FLEXIV = gripper_frame.UMI_AXES_IN_FLEXIV.T
_UMI_AT = (np.array([0.3, 0.2, -0.4]), np.array([0.3, -0.2, -0.4]))
_ARM_AT = (np.array([1.0, 0.0, -0.2]), np.array([1.1, 0.0, -0.2]))
_CHUNK = {"replay_mode": "chunk_relative"}


def _vector(rotation, at, drift=0.0):
    """A 20D per-side-grouped vector: both hands share one rotation and drift in x."""
    poses = [np.concatenate((p + np.array([drift, 0.0, 0.0]), rotation[:, 0], rotation[:, 1])) for p in at]
    return np.concatenate((poses[0], [0.5], poses[1], [0.5]))


def _episode(fps=30.0):
    """Six legal frames: both hands drift 1 mm a frame, action[t] is state[t + 1]."""
    track = np.stack([_vector(np.eye(3), _UMI_AT, 0.001 * k) for k in range(7)])
    return umi_replay.Episode(states=track[:-1], actions=track[1:], fps=fps)


class _Bench:
    """The device boundary: reports the last target it was sent, like the arms do."""

    def __init__(self, harness):
        self.harness, self.rt_moving, self.resets, self.disconnects, self.sent = harness, False, 0, 0, []
        self._state = _vector(_UMI_IN_FLEXIV, _ARM_AT)
        harness.events.append("connect")
        harness.bench = self

    def reset(self):
        self.resets += 1
        self._state = _vector(_UMI_IN_FLEXIV, _ARM_AT)

    def get_observation(self):
        return {"state": self._state.copy()}

    def apply_action(self, action):
        self._state = np.asarray(action["actions"], dtype=np.float64)
        self.sent.append(self._state)
        if self.harness.send_error is not None:
            raise self.harness.send_error
        if self.harness.on_send is not None:
            self.harness.on_send(len(self.sent))

    def disconnect(self):
        self.disconnects += 1
        if self.harness.disconnect_error is not None:
            raise self.harness.disconnect_error


@pytest.fixture
def harness(monkeypatch, tmp_path):
    """The CLI wired to fakes at its boundaries only: no dataset, no recipe, no robot."""
    events: list[str] = []
    dataset_dir = tmp_path / "dataset"
    (dataset_dir / "meta").mkdir(parents=True)
    state = SimpleNamespace(events=events, on_send=None, send_error=None, disconnect_error=None)
    state.dataset_dir, state.episode, state.bench = dataset_dir, _episode(), None
    state.robot_config = SimpleNamespace(left_robot_sn="Rizon4-063774", right_robot_sn="Rizon4R-062090", gripper=None)
    umi, recipe = replay._umi_replay, replay._recipe
    monkeypatch.setattr(umi, "resolve_dataset_dir", lambda *a, **k: (events.append("resolve"), dataset_dir)[1])
    monkeypatch.setattr(umi, "load_episode", lambda *a, **k: (events.append("load"), state.episode)[1])
    monkeypatch.setattr(recipe, "resolve_recipe_path", lambda name: tmp_path / f"{name}.yaml")
    monkeypatch.setattr(recipe, "load_robot_config", lambda *a, **k: state.robot_config)
    monkeypatch.setattr(replay, "XtacUmiBiFlexivRizon4RTEnvironment", lambda *a, **k: _Bench(state))
    return state


def _args(**overrides):
    """A minimal launch: forward-04, episode 0, no trajectory file."""
    return replay.Args(**{"robot_recipe": "forward-04", "repo_id": "Xense/demo", "trajectory_dir": None, **overrides})


def _saved(directory):
    (path,) = directory.glob("*.npz")
    return np.load(path)


def test_rebase_loads_and_prechecks_before_connecting_on_any_arm_pair(harness, tmp_path):
    harness.robot_config.left_robot_sn, harness.robot_config.right_robot_sn = "Rizon4-111111", "Rizon4R-222222"
    replay.main(_args())
    assert harness.events == ["resolve", "load", "connect"]
    assert (list(tmp_path.glob("*.npz")), harness.bench.disconnects) == ([], 1)


@pytest.mark.parametrize(
    ("prepare", "overrides", "error", "message"),
    [
        (lambda h: None, {"robot_recipe": None}, SystemExit, "No bench"),
        (lambda h: None, {"repo_id": None}, SystemExit, "No episode"),
        (lambda h: None, {"replay_mode": "chunks"}, SystemExit, "replay-mode"),
        (lambda h: None, {"action_horizon": 0}, SystemExit, "action-horizon"),
        (lambda h: setattr(h, "episode", _episode(fps=0.0)), {}, ValueError, "fps"),
        (lambda h: (h.dataset_dir / "meta" / "rebase.json").write_text("{}"), _CHUNK, SystemExit, "rebase.json"),
        (lambda h: setattr(h.robot_config, "left_robot_sn", "Rizon4R-062090"), _CHUNK, SystemExit, "forward-04"),
        (lambda h: setattr(h.robot_config, "right_robot_sn", None), _CHUNK, SystemExit, "forward-04"),
        (lambda h: None, {**_CHUNK, "yaw_deg": 10.0}, ValueError, "no yaw"),
        (lambda h: None, {"anchor_mode": "preview"}, SystemExit, "anchor-mode"),
        (lambda h: None, {"anchor_mode": "planned"}, SystemExit, "planned needs"),
    ],
)
def test_a_refused_episode_or_flag_never_connects_the_robot(harness, prepare, overrides, error, message):
    prepare(harness)
    with pytest.raises(error, match=message):
        replay.main(_args(**overrides))
    assert harness.bench is None


def test_unusable_flags_are_refused_before_anything_is_loaded(harness):
    with pytest.raises(SystemExit, match="No bench"):
        replay.main(_args(robot_recipe=None))
    assert harness.events == []


@pytest.mark.parametrize(
    ("overrides", "mode", "planned", "sent", "segments"),
    [
        ({}, "rebase", 6, 0, []),
        ({"dry_run": False, "speed_scale": 0.5}, "rebase", 12, 12, []),
        ({**_CHUNK, "action_horizon": 2, "dry_run": False}, "chunk_relative", 6, 6, [0, 2, 4]),
    ],
)
def test_a_run_sends_exactly_what_its_plan_holds(harness, tmp_path, overrides, mode, planned, sent, segments):
    replay.main(_args(trajectory_dir=tmp_path, **overrides))
    saved = _saved(tmp_path)
    assert (saved["replay_mode"], len(saved["plan"])) == (mode, planned)
    assert saved["speed_scale"] == overrides.get("speed_scale", 1.0)
    assert saved["action_horizon"] == overrides.get("action_horizon", 50)
    assert (len(saved["sent"]), len(harness.bench.sent)) == (sent, sent)
    assert (saved["segment_starts"].tolist(), harness.bench.resets) == (segments, 2)
    assert harness.bench.disconnects == 1


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_stop_signal_ends_the_run_and_the_handlers_are_restored(harness, tmp_path, signum):
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    harness.on_send = lambda count: signal.raise_signal(signum)
    replay.main(_args(dry_run=False, trajectory_dir=tmp_path))
    assert (len(harness.bench.sent), _saved(tmp_path)["stop_reason"]) == (1, "stop requested")
    assert {number: signal.getsignal(number) for number in before} == before


def test_a_failing_run_still_disconnects_saves_and_restores_the_handlers(harness, tmp_path):
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    harness.send_error = RuntimeError("driver fault")
    with pytest.raises(RuntimeError, match="driver fault"):
        replay.main(_args(dry_run=False, trajectory_dir=tmp_path))
    assert (harness.bench.disconnects, len(_saved(tmp_path)["plan"])) == (1, 6)
    assert {number: signal.getsignal(number) for number in before} == before


def test_a_failing_disconnect_does_not_skip_the_save(harness, tmp_path, monkeypatch):
    """The client environment's logger has warn, not warning; cleanup must survive both."""
    warnings: list[str] = []
    monkeypatch.setattr(replay, "logger", SimpleNamespace(info=lambda *a, **k: None, warn=warnings.append))
    harness.disconnect_error = RuntimeError("cable pulled")
    replay.main(_args(trajectory_dir=tmp_path))
    assert (any("disconnecting" in warning for warning in warnings), len(_saved(tmp_path)["plan"])) == (True, 6)


def test_the_chunk_relative_preset_matches_the_reviewed_settings():
    args = _run_config.load_defaults(replay.Args, replay.RUNS_DIR, ["--args.run", "replay-chunk-relative"])
    assert (args.run, args.robot_recipe, args.replay_mode) == ("replay-chunk-relative", "forward-04", "chunk_relative")
    assert (args.dry_run, args.speed_scale, args.action_horizon, args.anchor_mode) == (True, 0.25, 50, "measured")


def test_a_flag_wins_over_the_preset():
    argv = ["--args.run", "replay-chunk-relative", "--args.anchor-mode", "planned"]
    args = _run_config.cli(replay.main, replay.Args, replay.RUNS_DIR, argv)
    assert (args.replay_mode, args.anchor_mode, args.action_horizon) == ("chunk_relative", "planned", 50)


@pytest.mark.parametrize(
    ("overrides", "mode", "anchor"),
    [
        ({}, "rebase", ""),
        ({**_CHUNK, "dry_run": False}, "chunk_relative", "measured"),
        ({**_CHUNK, "dry_run": False, "anchor_mode": "planned"}, "chunk_relative", "planned"),
    ],
)
def test_the_anchor_mode_reaches_the_saved_trajectory(harness, tmp_path, overrides, mode, anchor):
    replay.main(_args(trajectory_dir=tmp_path, **overrides))
    saved = _saved(tmp_path)
    assert (saved["replay_mode"], saved["anchor_mode"].item()) == (mode, anchor)
