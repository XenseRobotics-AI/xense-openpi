"""No-hardware coverage for the XTac-UMI client: server handshake, wiring, run files."""

from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.xtac_umi_bi_flexiv_rizon4_rt import main


class _EnvironmentConstructionError(Exception):
    """Stop the wiring test at the environment constructor."""


# What a current server advertises for a frame-relative checkpoint.
_SERVER_METADATA = {
    "action_space": "xtac_umi",
    "xtac_umi_policy": "frame_relative",
    "state_anchor": "episode_start",
    "use_head_pose": False,
    "xtac_umi_use_head_camera": False,
    "action_horizon": 50,
}


@pytest.fixture
def wiring(monkeypatch):
    server = mock.Mock()
    client = mock.Mock(return_value=server)
    monkeypatch.setattr(main._websocket_client_policy, "WebsocketClientPolicy", client)
    adapter = mock.Mock()
    monkeypatch.setattr(main, "XtacUmiPolicyAdapter", adapter)
    environment = mock.Mock(side_effect=_EnvironmentConstructionError)
    monkeypatch.setattr(main, "XtacUmiBiFlexivRizon4RTEnvironment", environment)
    return server, adapter, environment


@pytest.fixture
def stack(wiring, monkeypatch):
    """The whole client wiring, mocked down to the brokers and the runtime."""
    server, adapter, environment = wiring
    environment.side_effect = None
    environment.return_value = mock.Mock()
    parts = {
        "server": server,
        "adapter": adapter,
        "environment": environment,
        "chunk": mock.Mock(name="ActionChunkBroker"),
        "rtc": mock.Mock(name="RTCActionChunkBroker"),
        "paced": mock.Mock(name="PacedBroker"),
        "runtime": mock.Mock(name="Runtime"),
        "decoupled": mock.Mock(name="DecoupledRuntime"),
        "agent": mock.Mock(name="PolicyAgent"),
    }
    monkeypatch.setattr(main.action_chunk_broker, "ActionChunkBroker", parts["chunk"])
    monkeypatch.setattr(main.rtc_action_chunk_broker, "RTCActionChunkBroker", parts["rtc"])
    monkeypatch.setattr(main._paced_broker, "PacedBroker", parts["paced"])
    monkeypatch.setattr(main._runtime, "Runtime", parts["runtime"])
    monkeypatch.setattr(main._decoupled_runtime, "DecoupledRuntime", parts["decoupled"])
    monkeypatch.setattr(main._policy_agent, "PolicyAgent", parts["agent"])
    return SimpleNamespace(**parts)


@pytest.mark.parametrize(
    ("client_mode", "metadata", "message"),
    [
        (True, {"xtac_umi_use_head_camera": False}, r"serve YAML.*client.*disagree"),
        (False, {"xtac_umi_use_head_camera": True}, r"serve YAML.*client.*disagree"),
        (True, {}, r"Restart serve with a matching training YAML"),
        (True, {"xtac_umi_use_head_camera": "true"}, r"Restart serve with a matching training YAML"),
    ],
)
def test_head_camera_handshake_rejects_before_building_environment(wiring, client_mode, metadata, message):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = metadata

    with pytest.raises(SystemExit, match=message):
        main.main(main.Args(robot_recipe="forward-04", use_head_camera=client_mode))

    adapter.assert_not_called()
    environment.assert_not_called()


def test_matching_head_camera_mode_reaches_adapter_and_environment(wiring):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {"xtac_umi_use_head_camera": True}

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04", use_head_camera=True))

    adapter.assert_called_once_with(server, prompt=None, use_head_camera=True, convert_tcp_axes=False)
    assert environment.call_args.kwargs["use_head_camera"] is True


def test_old_server_warns_and_keeps_default_wrist_only_mode(wiring, monkeypatch):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {}
    logger = mock.Mock()
    monkeypatch.setattr(main, "logger", logger)

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    warnings = [call.args[0] for call in logger.warning.call_args_list]
    assert any("Cannot verify use_head_camera" in warning for warning in warnings)
    adapter.assert_called_once_with(server, prompt=None, use_head_camera=False, convert_tcp_axes=False)
    assert environment.call_args.kwargs["use_head_camera"] is False


@pytest.mark.parametrize(
    ("kwargs", "metadata", "message"),
    [
        (
            {"frame_relative_poses": True},
            {**_SERVER_METADATA, "xtac_umi_policy": "rebased"},
            r"frame_relative_poses=True",
        ),
        ({"frame_relative_poses": False}, _SERVER_METADATA, r"frame_relative_poses=False"),
        (
            {"state_anchor": "previous_frame"},
            _SERVER_METADATA,
            r"state_anchor='previous_frame'.*state_anchor='episode_start'",
        ),
        (
            {"state_anchor": "episode_start"},
            {**_SERVER_METADATA, "xtac_umi_policy": "rebased"},
            "needs a frame-relative checkpoint",
        ),
        ({}, {**_SERVER_METADATA, "use_head_pose": True}, "29D"),
        ({}, {**_SERVER_METADATA, "use_head_pose": "yes"}, "non-boolean use_head_pose"),
        ({}, {**_SERVER_METADATA, "action_space": "bi_flexiv"}, r"action_space='bi_flexiv'"),
        ({}, {**_SERVER_METADATA, "xtac_umi_policy": "delta"}, r"xtac_umi_policy='delta'"),
        ({}, {**_SERVER_METADATA, "state_anchor": "first_frame"}, r"state_anchor='first_frame'"),
        ({"action_horizon": 80}, _SERVER_METADATA, "action-horizon 80"),
        ({}, {**_SERVER_METADATA, "action_horizon": 0}, "positive integer action_horizon"),
        ({}, {**_SERVER_METADATA, "action_horizon": True}, "positive integer action_horizon"),
        ({"rtc_enabled": True, "execution_horizon": 80}, _SERVER_METADATA, "execution-horizon 80"),
    ],
)
def test_server_mismatch_is_refused_before_the_robot_is_built(wiring, kwargs, metadata, message):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = metadata

    with pytest.raises(SystemExit, match=message):
        main.main(main.Args(robot_recipe="forward-04", **kwargs))

    adapter.assert_not_called()
    environment.assert_not_called()


def test_metadata_decides_two_frames_and_the_anchor(wiring):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = dict(_SERVER_METADATA)

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    kwargs = environment.call_args.kwargs
    assert kwargs["send_previous_state"] is True
    assert kwargs["state_anchor"] == "episode_start"
    assert kwargs["use_head_camera"] is False
    adapter.assert_called_once_with(server, prompt=None, use_head_camera=False, convert_tcp_axes=True)


def test_metadata_decides_one_frame_for_a_rebased_server(wiring):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {
        **_SERVER_METADATA,
        "xtac_umi_policy": "rebased",
        "state_anchor": "previous_frame",
    }

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    assert environment.call_args.kwargs["send_previous_state"] is False
    adapter.assert_called_once_with(server, prompt=None, use_head_camera=False, convert_tcp_axes=False)


def test_other_bench_keeps_two_frames_without_forward_04_axis_mapping(wiring):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = dict(_SERVER_METADATA)

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-05"))

    assert environment.call_args.kwargs["send_previous_state"] is True
    assert adapter.call_args.kwargs["convert_tcp_axes"] is False


def test_pinned_flags_still_drive_a_server_that_advertises_nothing(wiring):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {}

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04", frame_relative_poses=True, state_anchor="episode_start"))

    kwargs = environment.call_args.kwargs
    assert kwargs["send_previous_state"] is True
    assert kwargs["state_anchor"] == "episode_start"
    assert adapter.call_args.kwargs["convert_tcp_axes"] is True


def test_server_that_advertises_nothing_defaults_to_one_frame(wiring, monkeypatch):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {}
    logger = mock.Mock()
    monkeypatch.setattr(main, "logger", logger)

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    assert environment.call_args.kwargs["send_previous_state"] is False
    assert adapter.call_args.kwargs["convert_tcp_axes"] is False
    warnings = [call.args[0] for call in logger.warning.call_args_list]
    for key in ("action_space", "use_head_pose", "xtac_umi_policy", "action_horizon"):
        assert any(key in warning for warning in warnings), key


def test_old_server_survives_the_real_logger(wiring):
    """The client environment's spdlog logger has warn(), not warning()."""
    server, _, environment = wiring
    server.get_server_metadata.return_value = {}

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    assert environment.call_args.kwargs["send_previous_state"] is False


def test_warn_falls_back_to_the_method_the_logger_has(monkeypatch):
    class _OnlyWarn:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def warn(self, message: str) -> None:
            self.messages.append(message)

    logger = _OnlyWarn()
    monkeypatch.setattr(main, "logger", logger)

    main._warn("hello")

    assert logger.messages == ["hello"]


def test_chunk_length_follows_the_server_unless_pinned(stack):
    stack.server.get_server_metadata.return_value = dict(_SERVER_METADATA)
    main.main(main.Args(robot_recipe="forward-04"))
    assert stack.chunk.call_args.kwargs["action_horizon"] == 50
    stack.runtime.assert_called_once()
    stack.agent.assert_called_once_with(policy=stack.chunk.return_value)
    stack.paced.assert_not_called()
    stack.decoupled.assert_not_called()

    stack.chunk.reset_mock()
    stack.server.get_server_metadata.return_value = {**_SERVER_METADATA, "action_horizon": 20}
    main.main(main.Args(robot_recipe="forward-04"))
    assert stack.chunk.call_args.kwargs["action_horizon"] == 20

    stack.chunk.reset_mock()
    main.main(main.Args(robot_recipe="forward-04", action_horizon=10))
    assert stack.chunk.call_args.kwargs["action_horizon"] == 10


def test_action_hz_switches_to_the_paced_decoupled_stack(stack):
    stack.server.get_server_metadata.return_value = dict(_SERVER_METADATA)

    main.main(main.Args(robot_recipe="forward-04", action_hz=60.0, paced_queue_size=80))

    stack.paced.assert_called_once_with(inner=stack.chunk.return_value, queue_size=80, target_hz=60.0)
    kwargs = stack.decoupled.call_args.kwargs
    assert kwargs["obs_hz"] == 30.0
    assert kwargs["action_hz"] == 60.0
    stack.runtime.assert_not_called()


def test_rtc_frequency_follows_the_rate_the_broker_is_popped_at(stack):
    stack.server.get_server_metadata.return_value = dict(_SERVER_METADATA)

    main.main(main.Args(robot_recipe="forward-04", rtc_enabled=True))
    assert stack.rtc.call_args.kwargs["frequency_hz"] == 30.0
    assert stack.rtc.call_args.kwargs["execution_horizon"] == 50

    stack.rtc.reset_mock()
    main.main(main.Args(robot_recipe="forward-04", rtc_enabled=True, action_hz=60.0))
    assert stack.rtc.call_args.kwargs["frequency_hz"] == 60.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"action_hz": -1.0}, "must be >= 0"),
        ({"action_hz": float("nan")}, "must be >= 0"),
        ({"paced_queue_size": 0}, "paced-queue-size must be >= 1"),
        ({"state_anchor": "episode_start", "frame_relative_poses": False}, "needs a frame-relative checkpoint"),
        ({"state_anchor": "first_frame"}, "must be one of"),
        ({"action_horizon": 0}, "action-horizon must be >= 1"),
        ({"execution_horizon": 0}, "execution-horizon must be >= 1"),
    ],
)
def test_check_args_refuses_flags_that_cannot_run(kwargs, message):
    with pytest.raises(SystemExit, match=message):
        main.check_args(main.Args(**kwargs))


def test_check_args_accepts_the_defaults_and_the_decoupled_mode():
    main.check_args(main.Args())
    main.check_args(main.Args(action_hz=60.0, frame_relative_poses=True, state_anchor="episode_start"))


@pytest.mark.parametrize(
    ("run", "use_head", "server_settings"),
    [
        ("frame-relative", False, {"action_horizon": 20}),
        ("fwd04-chunk-relative", False, {"action_representation": "chunk_relative"}),
        ("fwd04-chunk-relative-head", True, {"action_representation": "chunk_relative"}),
    ],
)
def test_frame_relative_run_file_loads_and_matches_the_server(stack, run, use_head, server_settings):
    args = main._run_config.load_defaults(main.Args, main.RUNS_DIR, ["--args.run", run])
    main.check_args(args)
    assert args.robot_recipe == "forward-04"
    assert args.dry_run is True
    assert args.rtc_enabled is False
    assert args.frame_relative_poses is True
    assert args.state_anchor == "episode_start"
    assert args.action_horizon == 20

    stack.server.get_server_metadata.return_value = {
        **_SERVER_METADATA,
        **server_settings,
        "xtac_umi_use_head_camera": use_head,
    }
    main.main(args)

    kwargs = stack.environment.call_args.kwargs
    assert kwargs["send_previous_state"] is True
    assert kwargs["state_anchor"] == "episode_start"
    assert kwargs["use_head_camera"] is use_head
    assert stack.adapter.call_args.kwargs["use_head_camera"] is use_head
    assert stack.adapter.call_args.kwargs["convert_tcp_axes"] is True
    assert stack.chunk.call_args.kwargs["action_horizon"] == 20


def test_frame_relative_run_file_has_no_gripper_conversion_key():
    raw = yaml.safe_load((main.RUNS_DIR / "frame-relative.yaml").read_text())

    assert "align_gripper_frames" not in raw
    assert main.Args(**raw).frame_relative_poses is True


def test_cli_pins_the_frame_mode_with_an_explicit_value():
    args = main._run_config.cli(
        main.main,
        main.Args,
        main.RUNS_DIR,
        ["--args.frame-relative-poses", "True", "--args.state-anchor", "episode_start"],
    )

    assert args.frame_relative_poses is True
    assert args.state_anchor == "episode_start"
    assert main._run_config.cli(main.main, main.Args, main.RUNS_DIR, []).frame_relative_poses is None


def test_run_yaml_presets_head_camera_and_cli_overrides_it(tmp_path):
    run = tmp_path / "head.yaml"
    run.write_text("use_head_camera: true\n")
    argv = ["--args.run", str(run)]

    assert main._run_config.cli(main.main, main.Args, main.RUNS_DIR, argv).use_head_camera is True
    overridden = main._run_config.cli(main.main, main.Args, main.RUNS_DIR, [*argv, "--args.no-use-head-camera"])
    assert overridden.use_head_camera is False
    assert main._run_config.cli(main.main, main.Args, main.RUNS_DIR, ["--args.use-head-camera"]).use_head_camera is True
