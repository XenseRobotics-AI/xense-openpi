#!/usr/bin/env python
"""Run an XTac-UMI-trained OpenPI checkpoint on a BiFlexiv Rizon4 RT robot.

Pipeline::

    env (20D XTac-UMI-ordered obs) -> broker (Flexiv-frame action queue)
        -> XtacUmiPolicyAdapter -> WebsocketClientPolicy -> XTac-UMI policy server

On forward-04 the adapter converts between Flexiv and mirrored-v1 TCP axes
for frame-relative checkpoints. The server computes relative motion and
chains predictions. Rebased checkpoints use Flexiv axes throughout.

What the server expects is read from its metadata, not guessed: ``xtac_umi_policy`` says
whether the checkpoint consumes one 20D frame (``rebased``) or an anchor frame plus the
current one (``frame_relative``, state ``[2, 20]``), and ``state_anchor`` which anchor it
was trained with. A flag or run file that pins the other value is refused while only the
websocket is connected; a server that advertises none of these keys still runs, on the
client's own flags, with a warning.

--args.robot-recipe picks the bench, reusing ``examples/bi_flexiv_rizon4_rt/recipes/``
(``forward-04`` is the taccap-gripper bench). Both wrist cameras are used by default;
pass --args.use-head-camera for a checkpoint trained and served with head input.

This is a reduced variant of examples/bi_flexiv_rizon4_rt/main.py: no recording, no
Pico4 intervention. It runs the synchronous Runtime by default and the pace-decoupled
one (obs thread + action thread) with ``--args.action-hz > 0``, with optional RTC
action chunking in either.

--args.run picks a run YAML from runs/, which presets any of the flags below (including
the recipe), so a full launch is one line instead of ten. Flags still override the file.
See runs/README.md.

Example::

    # Dry run on the forward-04 bench; Ctrl+C ends it. The robot still connects, and
    # the episode reset can move it.
    python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main \\
        --args.robot-recipe forward-04 --args.host 192.168.204.87 --args.port 8000 \\
        --args.runtime-hz 30 --args.dry-run

    # A run file — everything preset
    python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main --args.run dry-run
"""

from collections.abc import Mapping
from dataclasses import dataclass
import math
import pathlib
import signal
import sys
from typing import Literal, override

from lerobot.utils.robot_utils import get_logger
import numpy as np
from xense_client import action_chunk_broker
from xense_client import paced_broker as _paced_broker
from xense_client import rtc_action_chunk_broker
from xense_client import websocket_client_policy as _websocket_client_policy
from xense_client.runtime import decoupled_runtime as _decoupled_runtime
from xense_client.runtime import environment as _environment
from xense_client.runtime import runtime as _runtime
from xense_client.runtime.agents import policy_agent as _policy_agent

import examples.bi_flexiv_rizon4_rt.recipe as _recipe
import examples.run_config as _run_config
from examples.xtac_umi_bi_flexiv_rizon4_rt.env import STATE_ANCHORS
from examples.xtac_umi_bi_flexiv_rizon4_rt.env import XtacUmiBiFlexivRizon4RTEnvironment
from examples.xtac_umi_bi_flexiv_rizon4_rt.policy_adapter import XtacUmiPolicyAdapter
from examples.xtac_umi_bi_flexiv_rizon4_rt.real_env import STATE_KEYS

logger = get_logger("XtacUmiBiFlexivRizon4RTMain")


def _warn(message: str) -> None:
    """Warn through whichever method this logger exposes.

    ``get_logger`` hands back an spdlog ``SinkLogger`` in the client environment (``warn``,
    no ``warning``); a stdlib logger is the other way round. The paths that warn are
    exactly the ones that must keep going.
    """
    emit = getattr(logger, "warning", None) or logger.warn
    emit(message)


# Run YAMLs shipped with this example; --args.run resolves bare names here.
RUNS_DIR = pathlib.Path(__file__).parent / "runs"

# The frequency XTac-UMI data is recorded at. Drifting from it hurts both the
# policy's input distribution and RTC's delay estimation, which reads frequency_hz.
_TRAINING_HZ = 30.0

# The two frame modes a server can advertise in xtac_umi_policy.
_POLICIES = ("rebased", "frame_relative")
# Steps taken from a chunk when neither the flags nor the server say otherwise.
_DEFAULT_HORIZON = 50


class DryRunEnvironmentWrapper(_environment.Environment):
    """Intercepts policy actions and prints them without executing on the robot.

    The adapter has already converted targets to the robot's TCP convention.
    """

    def __init__(self, wrapped: XtacUmiBiFlexivRizon4RTEnvironment) -> None:
        self._wrapped_env = wrapped
        self._step = 0

    @override
    def reset(self) -> None:
        self._step = 0
        self._wrapped_env.reset()

    @override
    def is_episode_complete(self) -> bool:
        return self._wrapped_env.is_episode_complete()

    @override
    def get_observation(self) -> dict:
        return self._wrapped_env.get_observation()

    @override
    def apply_action(self, action: dict) -> None:
        self._step += 1
        values = np.asarray(action["actions"])
        logger.info(f"DRY RUN step {self._step}: action not executed")
        for index, (name, value) in enumerate(zip(STATE_KEYS, values, strict=True)):
            logger.info(f"  [{index:02d}] {name:<19s} {value:+0.6f}")
        rtc_metrics = action.get("rtc_metrics")
        if rtc_metrics is not None:
            logger.info(f"RTC metrics: {rtc_metrics}")

    def disconnect(self) -> None:
        self._wrapped_env.disconnect()


@dataclass
class Args:
    """Arguments for XTac-UMI inference on BiFlexiv Rizon4 RT.

    Any of these can be preset in a run YAML under runs/ and selected with
    --args.run; flags still win over the file. See examples/run_config.py.
    """

    # Which run YAML to take the settings below from. A name resolves against
    # examples/xtac_umi_bi_flexiv_rizon4_rt/runs/; a path loads any YAML.
    run: str | None = None

    # Bench recipe: a name under examples/bi_flexiv_rizon4_rt/recipes/ (forward-04
    # is the taccap-gripper bench) or a path to any recipe YAML.
    robot_recipe: str | None = None

    # Policy server
    host: str = "localhost"
    port: int = 8000
    # Task prompt. None = fall back to the checkpoint's default_prompt (see the
    # training config's data config).
    prompt: str | None = None

    # Robot run tuning (applied on top of the recipe)
    go_to_start: bool = True
    stiffness_ratio: float = 0.2
    inner_control_hz: int = 1000
    interpolate_cmds: bool = True
    log_level: str = "INFO"

    # Image inputs and rendering
    render_height: int = 224
    render_width: int = 224
    use_head_camera: bool = False

    # Frame mode assertions, checked against the server before the robot is connected.
    # None = send what the server's xtac_umi_policy / state_anchor ask for; an explicit
    # value that disagrees with the metadata stops the run.
    frame_relative_poses: bool | None = None
    state_anchor: Literal["previous_frame", "episode_start"] | None = None

    # Runtime settings
    runtime_hz: float = _TRAINING_HZ
    num_episodes: int = 1

    # Dry run mode: connect and read, but never send an action to the arms.
    dry_run: bool = False

    # Pace-decoupled runtime: the action thread pops at action_hz, independently of the
    # obs loop (pinned to camera FPS). 0 = the synchronous Runtime (legacy). Above the
    # recording rate it plays the same chunks faster (60 Hz = 30 Hz data at 2x) without
    # adding resolution.
    action_hz: float = 0.0
    # Producer/consumer buffer depth. >= action_hz x worst-case inference stall.
    paced_queue_size: int = 50

    # Steps taken from each chunk before replanning. None = the server's action_horizon
    # (the length of the chunk its model emits); fewer replans earlier, which matters for
    # chained frame-relative actions.
    action_horizon: int | None = None

    # RTC config
    rtc_enabled: bool = False
    action_queue_size_to_get_new_actions: int = 30
    execution_horizon: int | None = None
    blend_steps: int = 0
    default_delay: int = 4


def check_args(args: Args) -> None:
    """Refuse flag combinations that cannot run, before anything is connected."""
    if args.state_anchor is not None and args.state_anchor not in STATE_ANCHORS:
        raise SystemExit(f"--args.state-anchor must be one of {', '.join(STATE_ANCHORS)}, got {args.state_anchor!r}")
    if args.frame_relative_poses is False and args.state_anchor is not None:
        raise SystemExit("--args.state-anchor needs a frame-relative checkpoint, but frame_relative_poses is False.")
    if not math.isfinite(args.action_hz) or args.action_hz < 0:
        raise SystemExit(f"--args.action-hz must be >= 0 (0 = synchronous runtime), got {args.action_hz}")
    if args.paced_queue_size < 1:
        raise SystemExit(f"--args.paced-queue-size must be >= 1, got {args.paced_queue_size}")
    for name, value in (("action-horizon", args.action_horizon), ("execution-horizon", args.execution_horizon)):
        if value is not None and value < 1:
            raise SystemExit(f"--args.{name} must be >= 1, got {value}")


def _check_server_head_camera(metadata: Mapping[str, object], *, use_head_camera: bool) -> None:
    server_use_head_camera = metadata.get("xtac_umi_use_head_camera")
    if isinstance(server_use_head_camera, bool):
        if server_use_head_camera != use_head_camera:
            raise SystemExit(
                f"The serve YAML (use_head_camera={server_use_head_camera}) and client "
                f"(use_head_camera={use_head_camera}) disagree. Use the same setting on both."
            )
    elif use_head_camera:
        raise SystemExit(
            "The server did not advertise a boolean xtac_umi_use_head_camera setting. "
            "Restart serve with a matching training YAML and a server version that advertises the setting."
        )
    else:
        _warn("Cannot verify use_head_camera because the server did not advertise a boolean setting.")


def _check_action_space(metadata: Mapping[str, object]) -> None:
    """Refuse a server whose 20D layout is not the one this entry point builds."""
    action_space = metadata.get("action_space")
    if action_space is None:
        _warn("Server did not advertise action_space; assuming the XTac-UMI 20D layout this client builds.")
    elif action_space != "xtac_umi":
        raise SystemExit(
            f"Server advertises action_space={action_space!r}, but this client builds and executes the XTac-UMI "
            "20D layout [left_tcp, left_gripper, right_tcp, right_gripper]. Nothing downstream validates what a "
            "dim means, so the mismatch would drive the arms with gripper openings. Use the entry point that "
            "matches the checkpoint."
        )


def _check_head_pose(metadata: Mapping[str, object]) -> None:
    """Refuse a checkpoint that needs a headset pose this robot cannot report."""
    use_head_pose = metadata.get("use_head_pose")
    if use_head_pose is None:
        _warn("Server did not advertise use_head_pose; assuming a hand-only 20D checkpoint.")
    elif not isinstance(use_head_pose, bool):
        raise SystemExit(
            f"Server advertised a non-boolean use_head_pose={use_head_pose!r}; refusing to guess the state layout."
        )
    elif use_head_pose:
        raise SystemExit(
            "The server's checkpoint consumes the 29D state (use_head_pose=True): both hands plus a 9D headset "
            "pose. This robot reports the two hands only. Serve a hand-only checkpoint (use_head_pose=False)."
        )


@dataclass(frozen=True)
class ServerContract:
    """What this client will send, settled from the server metadata and the flags.

    Resolved while the websocket is the only thing connected, so a frame mode, anchor
    or layout the checkpoint does not expect stops the run before the arms are live.
    """

    frame_relative: bool
    state_anchor: str
    action_horizon: int
    execution_horizon: int


def resolve_server_contract(metadata: Mapping[str, object], args: Args) -> ServerContract:
    """Decide how many frames to send, against which anchor, and how long a chunk runs.

    Every key is optional, so a server that predates it keeps working on the client's own
    flags (or the rebased default), with a warning saying what could not be verified. A
    key that disagrees with an explicitly pinned flag is refused: the flag is an assertion
    about the checkpoint, and a wrong one feeds the model a state it never saw in training.
    """
    _check_action_space(metadata)
    _check_head_pose(metadata)

    policy = metadata.get("xtac_umi_policy")
    if policy is None:
        frame_relative = bool(args.frame_relative_poses)
        source = "pinned by the run file/flag" if args.frame_relative_poses is not None else "the rebased default"
        _warn(
            f"Server did not advertise xtac_umi_policy; sending {'two frames' if frame_relative else 'one frame'} "
            f"({source}). A frame-relative checkpoint served by such a server rejects the state it receives."
        )
    elif policy not in _POLICIES:
        raise SystemExit(
            f"Server advertises xtac_umi_policy={policy!r}; this client only knows {', '.join(_POLICIES)} and "
            "refuses to guess how many frames to send."
        )
    else:
        frame_relative = policy == "frame_relative"
        if args.frame_relative_poses is not None and args.frame_relative_poses != frame_relative:
            raise SystemExit(
                f"The run file/flag pins frame_relative_poses={args.frame_relative_poses}, but the server "
                f"advertises xtac_umi_policy={policy!r}; the client would send "
                f"{'two' if args.frame_relative_poses else 'one'} frame(s) to a "
                f"{'frame-relative' if frame_relative else 'rebased'} checkpoint. Fix the run file or serve the "
                "checkpoint it was written for."
            )

    server_anchor = metadata.get("state_anchor")
    if not frame_relative:
        if args.state_anchor is not None:
            raise SystemExit(
                f"--args.state-anchor {args.state_anchor!r} needs a frame-relative checkpoint, but the resolved "
                "policy sends a single frame. Drop the anchor or serve a frame-relative checkpoint."
            )
        if server_anchor:
            _warn(
                f"Server advertises state_anchor={server_anchor!r} next to a single-frame policy; "
                "no anchor is sent with one frame, so the key is ignored."
            )
        state_anchor = STATE_ANCHORS[0]
    elif server_anchor is None:
        state_anchor = args.state_anchor or STATE_ANCHORS[0]
        _warn(
            f"Server did not advertise state_anchor; using {state_anchor!r} "
            f"({'pinned by the run file/flag' if args.state_anchor is not None else 'the default'}). A checkpoint "
            "trained with the other anchor reads a state it was never trained on."
        )
    else:
        if server_anchor not in STATE_ANCHORS:
            raise SystemExit(
                f"Server advertises state_anchor={server_anchor!r}; expected one of {', '.join(STATE_ANCHORS)}. "
                "Refusing to guess which frame the model's state is relative to."
            )
        if args.state_anchor is not None and args.state_anchor != server_anchor:
            raise SystemExit(
                f"The run file/flag pins state_anchor={args.state_anchor!r}, but the server advertises "
                f"state_anchor={server_anchor!r}. The anchor is baked into the checkpoint's state; fix the run "
                "file or serve the checkpoint it was written for."
            )
        state_anchor = server_anchor

    server_horizon = metadata.get("action_horizon")
    if server_horizon is not None and (type(server_horizon) is not int or server_horizon < 1):
        raise SystemExit(f"Expected a positive integer action_horizon, got {server_horizon!r}.")
    fallback = server_horizon if server_horizon is not None else _DEFAULT_HORIZON
    action_horizon = args.action_horizon if args.action_horizon is not None else fallback
    execution_horizon = args.execution_horizon if args.execution_horizon is not None else fallback
    if server_horizon is None:
        _warn(
            f"Server did not advertise action_horizon; taking {_DEFAULT_HORIZON} steps per chunk "
            "unless the run file/flag says otherwise."
        )
    else:
        # Only the broker that is actually used can run past the end of a chunk:
        # ActionChunkBroker indexes the chunk by step and would fail mid-run.
        if args.rtc_enabled:
            name, value = "execution-horizon", execution_horizon
        else:
            name, value = "action-horizon", action_horizon
        if value > server_horizon:
            raise SystemExit(
                f"--args.{name} {value} asks for more steps than the server's checkpoint produces "
                f"(action_horizon={server_horizon}), so the chunk would run out mid-execution. Use "
                f"{server_horizon} or fewer."
            )
        logger.info(f"Server chunk length: {server_horizon}; executing {value} step(s) per chunk")

    contract = ServerContract(
        frame_relative=frame_relative,
        state_anchor=state_anchor,
        action_horizon=action_horizon,
        execution_horizon=execution_horizon,
    )
    frames = f"two frames [anchor={contract.state_anchor}, current]" if contract.frame_relative else "one frame"
    logger.info(
        f"Resolved against the server: {frames}, action_horizon={contract.action_horizon}, "
        f"execution_horizon={contract.execution_horizon}"
    )
    return contract


def main(args: Args) -> None:
    logger.info(_run_config.describe(args, Args, RUNS_DIR))
    check_args(args)
    if args.robot_recipe is None:
        raise SystemExit(
            f"No bench selected. Pass --args.robot-recipe <name>. Recipes: {', '.join(_recipe.available_recipes())}."
        )
    if args.runtime_hz != _TRAINING_HZ:
        _warn(f"XTac-UMI data was recorded at {_TRAINING_HZ:g} Hz; requested {args.runtime_hz:g} Hz")

    # Decode the recipe before touching the network or the arms, so a bad key costs a
    # parse error rather than a connect timeout. use_force is pinned False: XTac-UMI
    # checkpoints consume the 20D pose/gripper space, and force would change the layout.
    recipe_path = _recipe.resolve_recipe_path(args.robot_recipe)
    robot_config = _recipe.load_robot_config(
        recipe_path,
        use_force=False,
        go_to_start=args.go_to_start,
        stiffness_ratio=args.stiffness_ratio,
        inner_control_hz=args.inner_control_hz,
        interpolate_cmds=args.interpolate_cmds,
        enable_tactile=False,
        log_level=args.log_level,
    )
    logger.info(
        f"Robot recipe: {recipe_path} "
        f"(left={robot_config.left_robot_sn}, right={robot_config.right_robot_sn}, "
        f"gripper={robot_config.gripper.type if robot_config.gripper else None})"
    )

    websocket_policy = _websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = websocket_policy.get_server_metadata()
    logger.info(f"Server metadata: {metadata}")
    # Settle everything the server says about the checkpoint here, while the websocket
    # is the only thing connected — the arms are built further down.
    _check_server_head_camera(metadata, use_head_camera=args.use_head_camera)
    contract = resolve_server_contract(metadata, args)

    # Bind the mapping to the ordered pair checked on forward-04, including custom
    # recipes for those arms. Other benches keep their existing TCP convention.
    arm_pair = (robot_config.left_robot_sn, robot_config.right_robot_sn)
    convert_tcp_axes = contract.frame_relative and arm_pair == ("Rizon4-063774", "Rizon4R-062090")
    if convert_tcp_axes:
        logger.info(
            "Using forward-04 TCP axes for both hands (UMI +X/+Y/+Z = Flexiv +Z/+X/+Y). "
            "Assumes mirrored-v1 recordings and matching TCP origins."
        )
    elif contract.frame_relative:
        _warn(f"No TCP axis mapping for {arm_pair}. Passing poses unchanged. Verify both TCP frames before execution.")

    converted_policy = XtacUmiPolicyAdapter(
        websocket_policy,
        prompt=args.prompt,
        use_head_camera=args.use_head_camera,
        convert_tcp_axes=convert_tcp_axes,
    )

    base_environment = XtacUmiBiFlexivRizon4RTEnvironment(
        robot_config,
        render_height=args.render_height,
        render_width=args.render_width,
        setup_robot=True,
        use_head_camera=args.use_head_camera,
        send_previous_state=contract.frame_relative,
        state_anchor=contract.state_anchor,
    )
    environment: _environment.Environment
    if args.dry_run:
        logger.info("DRY RUN enabled: the robot is connected/read, but policy actions are not sent")
        environment = DryRunEnvironmentWrapper(base_environment)
    else:
        environment = base_environment

    # The decoupled runtime pops from the broker at action_hz; the synchronous one at
    # runtime_hz. RTC reads frequency_hz to convert its per-step delay into seconds.
    effective_broker_hz = args.action_hz if args.action_hz > 0 else args.runtime_hz
    if args.rtc_enabled:
        broker = rtc_action_chunk_broker.RTCActionChunkBroker(
            policy=converted_policy,
            frequency_hz=effective_broker_hz,
            action_queue_size_to_get_new_actions=args.action_queue_size_to_get_new_actions,
            rtc_enabled=True,
            execution_horizon=contract.execution_horizon,
            blend_steps=args.blend_steps,
            default_delay=args.default_delay,
            dry_run=args.dry_run,
        )
    else:
        broker = action_chunk_broker.ActionChunkBroker(
            policy=converted_policy,
            action_horizon=contract.action_horizon,
        )

    decoupled_mode = args.action_hz > 0
    if decoupled_mode:
        # target_hz=action_hz throttles the producer to the consumer's rate: without it
        # an RTC broker's internal queue is drained faster than its background inference
        # refills it, which spams "Action queue exhausted" at startup.
        broker = _paced_broker.PacedBroker(
            inner=broker,
            queue_size=args.paced_queue_size,
            target_hz=args.action_hz,
        )

    runtime: _runtime.Runtime | _decoupled_runtime.DecoupledRuntime
    if decoupled_mode:
        if args.action_hz != _TRAINING_HZ:
            _warn(
                f"XTac-UMI data was recorded at {_TRAINING_HZ:g} Hz; action_hz {args.action_hz:g} plays the "
                f"same chunks at {args.action_hz / _TRAINING_HZ:.2f}x their recorded speed"
            )
        logger.info(
            f"Decoupled runtime: obs at ~{args.runtime_hz:g} Hz (camera-bound), action at {args.action_hz:g} Hz"
        )
        runtime = _decoupled_runtime.DecoupledRuntime(
            environment=environment,
            broker=broker,
            subscribers=[],
            obs_hz=args.runtime_hz,
            action_hz=args.action_hz,
            num_episodes=args.num_episodes,
        )
    else:
        runtime = _runtime.Runtime(
            environment=environment,
            agent=_policy_agent.PolicyAgent(policy=broker),
            subscribers=[],
            max_hz=args.runtime_hz,
            num_episodes=args.num_episodes,
        )

    def disconnect() -> None:
        try:
            environment.disconnect()
        except Exception as error:
            _warn(f"Error while disconnecting: {error}")

    # SIGINT: ask the runtime to wind down; the ``finally`` then runs disconnect(), which
    # homes the arms via the driver's own shutdown. Unlike bi_flexiv_rizon4_rt there is no
    # os._exit escape on a second Ctrl+C — the handler is idempotent, so repeated presses
    # just re-request the stop (forcing an exit mid-homing would leave the arms in an
    # unknown pose).
    def signal_handler(sig, frame) -> None:
        del sig, frame
        logger.info("Ctrl+C received; stopping runtime")
        if hasattr(runtime, "request_stop"):
            runtime.request_stop()
        else:
            disconnect()
            sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    try:
        runtime.run()
    finally:
        disconnect()


if __name__ == "__main__":
    main(_run_config.cli(main, Args, RUNS_DIR))
