from unittest.mock import Mock

import pytest

from examples import run_config
from examples.bi_rebot_b601_memory import main


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({}, "missing the memory"),
        ({"memory": None}, "missing the memory"),
        ({"memory": {"hist_horizon": 3}}, "hist_interval"),
        ({"memory": {"hist_horizon": 3, "hist_interval": 10}}, "hist_interval"),
        ({"memory": {"hist_horizon": 0, "hist_interval": 5}}, "hist_horizon"),
    ],
)
def test_startup_rejects_incompatible_metadata_before_robot_connect(monkeypatch, metadata, error):
    ws = Mock()
    ws.get_server_metadata.return_value = metadata
    environment = Mock()
    monkeypatch.setattr(main.websocket_client_policy, "WebsocketClientPolicy", Mock(return_value=ws))
    monkeypatch.setattr(main, "BiRebotB601RTEnvironment", environment)

    with pytest.raises(ValueError, match=error):
        main.main(main.Args(robot_recipe="dm-taccap00-09"))

    environment.assert_not_called()
    ws._ws.close.assert_called_once_with()


@pytest.mark.parametrize("hist_horizon", [1, 3])
def test_accepts_matching_memory_metadata(hist_horizon):
    main.validate_server_memory(
        {"memory": {"format": "streampi-v1", "hist_horizon": hist_horizon, "hist_interval": 5}}, replan_steps=5
    )


def test_cup_ball_run_config_and_dry_run_override():
    args = run_config.cli(main.main, main.Args, main.RUNS_DIR, ["--args.run", "cup-ball-tracking", "--args.dry-run"])
    assert args.robot_recipe == "dm-taccap00-09"
    assert args.task == "Track the swapped cups and lift the one with the ball underneath."
    assert args.runtime_hz == 30.0
    assert args.replan_steps == 5
    assert args.action_horizon == 50
    assert args.num_episodes == 1
    assert args.dry_run
