from unittest import mock

import pytest

pytest.importorskip("lerobot", reason="robot client deps not installed")

from examples.xtac_umi_bi_flexiv_rizon4_rt import main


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


class _EnvironmentConstructionError(Exception):
    """Stop the wiring test at the environment constructor."""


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

    adapter.assert_called_once_with(server, prompt=None, use_head_camera=True)
    assert environment.call_args.kwargs["use_head_camera"] is True


def test_old_server_warns_and_keeps_default_wrist_only_mode(wiring, monkeypatch):
    server, adapter, environment = wiring
    server.get_server_metadata.return_value = {}
    logger = mock.Mock()
    monkeypatch.setattr(main, "logger", logger)

    with pytest.raises(_EnvironmentConstructionError):
        main.main(main.Args(robot_recipe="forward-04"))

    assert "Cannot verify use_head_camera" in logger.warning.call_args.args[0]
    adapter.assert_called_once_with(server, prompt=None, use_head_camera=False)
    assert environment.call_args.kwargs["use_head_camera"] is False


def test_run_yaml_presets_head_camera_and_cli_overrides_it(tmp_path):
    run = tmp_path / "head.yaml"
    run.write_text("use_head_camera: true\n")
    argv = ["--args.run", str(run)]

    assert main._run_config.cli(main.main, main.Args, main.RUNS_DIR, argv).use_head_camera is True
    overridden = main._run_config.cli(main.main, main.Args, main.RUNS_DIR, [*argv, "--args.no-use-head-camera"])
    assert overridden.use_head_camera is False
    assert main._run_config.cli(main.main, main.Args, main.RUNS_DIR, ["--args.use-head-camera"]).use_head_camera is True
