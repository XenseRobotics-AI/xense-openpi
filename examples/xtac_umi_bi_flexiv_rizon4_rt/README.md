# XTac-UMI checkpoint on BiFlexiv Rizon4 RT

Serves a checkpoint trained on handheld XTac-UMI data (`bi_taccap_gripper`, see
the `xense-taccap-lerobot` repo) on a dual Flexiv Rizon4 RT with taccap grippers.
The client uses both wrist cameras by default. It can also stream the bench's
head camera for checkpoints trained with head input.

## Dim order

The rig and the robot use the **same 20D order** — the recording rig's, grouped
per side:

```
[left_tcp(0-8), left_gripper(9), right_tcp(10-18), right_gripper(19)]
```

`real_env.py` builds that vector directly from the driver's named keys
(`left_tcp.x`, …, `right_gripper.pos`), so no dim regrouping happens anywhere in
this example. Note this is **not** the order `examples/bi_flexiv_rizon4_rt` uses
(both TCPs first, both grippers last) — the two examples are not interchangeable.

Each 9D TCP pose is `[x, y, z, r1..r6]`, where r1-r3 / r4-r6 are the first two
columns of the rotation matrix.

## Choosing a data type

| Training YAML `data.type` | Dataset | Client state |
| --- | --- | --- |
| `LeRobotXtacUmiRebasedDataConfig` | 20D Flexiv poses from offline rebasing, optionally mixed with robot data | Current frame |
| `LeRobotXtacUmiFrameRelativeDataConfig` | Raw 20D/29D UMI or a 20D chunk-relative merge in UMI TCP axes | Anchor and current frame |

Choose one of the two data types above explicitly. For older frame-relative
YAMLs, remove the three action mode switches and set the original `state_anchor`.
Generate separate normalization statistics for each training configuration.

The environment and action queue always use absolute Flexiv TCP poses. Rebased
checkpoints use those poses directly. For frame-relative checkpoints the
WebSocket adapter expresses the poses in the recording gripper's local axes.

## What the client asks the server

The client reads the server's hello metadata and settles everything it can before
the robot is connected. Each key is optional — a server that does not advertise it
still runs, on the client's own flags, with a warning saying what could not be
verified.

| Metadata key | Expected | What the client does with it |
| --- | --- | --- |
| `action_space` | `xtac_umi` | Refuses anything else: this entry point builds the per-side-grouped 20D layout, and a different layout would drive the arms with gripper openings. |
| `xtac_umi_policy` | `rebased` / `frame_relative` | Decides whether the state is one 20D frame or two (`[2, 20]`). An unknown value is refused rather than guessed. |
| `action_representation` | `chunk_relative` when present | The server checks the encoding against the checkpoint and returns absolute targets. The client uses the same two-frame input for both relative encodings. |
| `state_anchor` | `previous_frame` / `episode_start` | Which frame the model's state is relative to. Only meaningful for `frame_relative`; ignored (with a warning) for `rebased`. |
| `use_head_pose` | `false` | Refuses `true`: that checkpoint consumes the 29D state (both hands plus a 9D headset pose) and the robot has no headset pose to report. |
| `xtac_umi_use_head_camera` | bool | Must equal the client's `use_head_camera`. |
| `action_horizon` | int | The length of the chunk the model emits. The client takes that many steps per chunk unless a flag pins fewer, and refuses to take more. |

`--args.frame-relative-poses` and `--args.state-anchor` are **assertions**, not
settings: left unset (the default) the client sends whatever the server asked for;
set explicitly — on the command line or in a run file — they must agree with the
metadata, and a disagreement stops the run while only the websocket is connected.

```bash
# pin the frame mode from the CLI (an explicit value, not a bare flag)
--args.frame-relative-poses True --args.state-anchor episode_start
```

## Frame-relative and chunk-relative checkpoints

Both use `xtac_umi_policy: frame_relative`. The client sends **two absolute
frames**, `[anchor, current]`, and receives absolute targets. The server
computes the state relative to the anchor. With the default
`data.action_representation: frame_relative`, it chains predicted motions
starting at the current pose. With `chunk_relative`, it applies every predicted
motion directly to the current pose. Gripper openings stay absolute.

The 50-step example `pi05_base_xtac_umi_g1_pick_place_chunk_relative_1221_h100`
uses `chunk_relative`. Compute fresh normalization statistics before training
and use the same config for serving. The server checks the action representation
against `assets/xtac_umi_policy.json` in the checkpoint.

The adapter converts TCP axes for the **forward-04** arm pair (left
`Rizon4-063774`, right `Rizon4R-062090`) when the server contract resolves to
frame-relative. Other arm pairs retain their original axes and log a warning.
The mapping assumes **`mirrored-v1`** recordings such as
`Xense/xtac-umi-g1-pick-place-new-261211`. On both hands
UMI +X, +Y, +Z correspond to Flexiv TCP +Z, +X, +Y. The export already includes
the left-hand rotation. With `C = [[0,1,0], [0,0,1], [1,0,0]]`, the adapter
sends `R_flexiv @ C` for both frames and any absolute RTC prefix, then applies
`R_umi @ C.T` to each returned target. World positions and gripper openings
stay unchanged. This assumes coincident TCP origins. Verify the axes and
origins before using another mounting, tool or recording convention. The
server metadata does not identify the recording's TCP convention.

The anchor follows `state_anchor`:

- `previous_frame` — the previous observation, so the state is that step's motion.
  The first observation of an episode pairs the state with itself, as training does.
- `episode_start` — the first observation after `reset()`, held for the whole
  episode, so the state says how far the arms have moved since the episode began.
  A reset always starts a new anchor.

The pair is assembled in `env.py` on **every observation**, because brokers only
call the policy every few steps (and RTC from a background thread) — the policy
side never sees consecutive frames. It is also why `runtime_hz` must stay at the
recording rate: with `previous_frame` the anchor is one observation interval old,
and `action_hz` (below) changes playback speed, not the spacing of the pair.

`runs/frame-relative.yaml` pins `frame_relative_poses: true` and
`state_anchor: episode_start`. It executes 20 steps per chunk by default.
The 1211 frame-relative training config predicts 20 actions. For the 50-step
chunk-relative model with RTC off, keep the preset to replan after 20 steps
or add `--args.action-horizon 50` to run the full chunk.

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
    --policy.config=pi05_base_xtac_umi_g1_pick_place_frame_relative_1211_h100 \
    --policy.dir=<checkpoint_dir>

python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main \
    --args.run frame-relative --args.host <policy-server-ip>
```

The dry run suppresses policy actions, but resetting the robot can still move
it to the start pose. Check both hands' first target positions and orientations
against their current poses. Dimensions 9 and 19 should be gripper openings
in [0, 1]. Small first steps alone cannot establish the local axis mapping.

## Train on raw UMI and forward-04 demonstrations

Choose one recipe. Each YAML includes the exact merge, normalization and training
commands to run from the repository root in `lerobot-xense`.

| Training recipe | Training images | forward-04 client flags |
| --- | --- | --- |
| [Wrists only](../../configs/_examples/pi05_base_xtac_umi_g1_pick_place_chunk_relative_plus_real_1222_h100.yaml) | Left and right wrists | [`--args.run fwd04-chunk-relative`](runs/fwd04-chunk-relative.yaml) |
| [Wrists and head](../../configs/_examples/pi05_base_xtac_umi_g1_pick_place_chunk_relative_plus_real_head_1222_h100.yaml) | Both wrists plus UMI `head_left` or robot `head` | [`--args.run fwd04-chunk-relative-head`](runs/fwd04-chunk-relative-head.yaml) |

1. Set `HF_LEROBOT_HOME` to the directory containing both `Xense/` datasets.
   Unset `OPENPI_LEROBOT_DATASET_ROOT` if it points to a different dataset.
   Videos are hard-linked, so keep the sources and destination on one filesystem.
2. Run the YAML's `merge_robot_dataset --chunk-relative` command directly on the
   raw recording. Check that both datasets have the same frame rate and that
   their single-task labels describe the same demonstration before using
   `--task-prompt`. Without this option, task tables must match.
3. Compute fresh normalization statistics and train with the selected config.
   Sampling follows the frame counts in `meta/merge.json`. The head recipe
   reads `observation.head_valid` and keeps the headset pose out of the state.

The merge requires `tcp_frame_convention` set to `mirrored-v1` in the UMI
`meta/info.json`. It keeps the first 20 dimensions of 20D, 29D or 41D recordings.
Verify the forward-04 arm pair and coincident TCP origins described above.
The merger converts the robot state and action orientations with the same
`R_flexiv @ C` as the client. It preserves the recorded target timestamps.
Each episode keeps its world frame. Training computes motion from the first
state and expresses all 50 targets relative to the current observation.

Serve with the **same** training config and its checkpoint. With `config` set
as in the selected YAML and `checkpoint` pointing to the saved step, run

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
    --policy.config="$config" --policy.dir="$checkpoint"
```

On the robot host, set `server` to the policy server address and choose the
matching client preset. Both replan after 20 steps at 30 Hz with RTC off.
**Reset can move the arms even in dry run.**

```bash
# Wrists only
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main --args.run fwd04-chunk-relative --args.host "$server"

# Wrists and head
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main --args.run fwd04-chunk-relative-head --args.host "$server"
```

## Re-based checkpoints

`rebase_umi_dataset.py` composes each handheld episode onto the arms' start TCPs,
the offline equivalent of teleoperating the arms with the hands. Its output state
and actions are Flexiv base-frame poses in the Flexiv TCP convention, so the
client converts nothing.

```bash
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.rebase_umi_dataset \\
    --src-repo-id Xense/<recording> --dst-repo-id Xense/<recording>-fwd04 \\
    --left-home  x y z qw qx qy qz \\
    --right-home x y z qw qx qy qz
```

The homes are the Flexiv `tcp_pose` of each arm at the recipe's start joints. Keep
`go_to_start` on so an episode begins where the training data does.

A raw recording cannot be trained as re-based data: its poses are relative to the
headset at record start, not to the robot. `LeRobotXtacUmiRebasedDataConfig` accepts
only the 20D re-based layout and rejects raw 29D and 41D recordings. Re-base them
first to drop the head pose and TCP velocities and convert the hand poses into the
robot frame — or keep the recording in its own frame and train on motion with
`LeRobotXtacUmiFrameRelativeDataConfig`.

## Start the policy server

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \\
    --policy.config=pi05_base_xtac_umi_g1_pick_place_fwd04_1120_h100 \\
    --policy.dir=/path/to/checkpoint
```

This command uses a rebased checkpoint. For either type, the server checks
`assets/xtac_umi_policy.json` against the selected YAML before loading weights.
For legacy checkpoints without this file, the server warns and relies on the
selected configuration. With head input off, `base_0_rgb` is black and masked out.

Match `data.use_head_camera` in the training YAML, the configuration selected by
`--policy.config` at serve time, and the client setting. Use the original training
YAML to serve the checkpoint. The server checks the recorded training setting in
`assets/xtac_umi_head_camera.json` when the checkpoint contains that file. For
older checkpoints without it, the server logs a warning and uses the serve YAML.

## Run the client

Activate the `lerobot-xense` conda environment, then:

```bash
# A run file presets the flags (see runs/README.md)
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main --args.run dry-run --args.host 192.168.142.220

# ...or spell it out
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main \\
    --args.robot-recipe forward-04 \\
    --args.host 192.168.142.220 \\
    --args.port 8000 \\
    --args.runtime-hz 30 \\
    --args.rtc-enabled \\
    --args.dry-run
```

`--args.robot-recipe` reuses `examples/bi_flexiv_rizon4_rt/recipes/` so benches
are defined once for the repo; `forward-04` is the taccap-gripper bench. A path
to any recipe YAML works too. The client disables `use_force` and
`gripper.enable_tactile` for the 20D pose/gripper layout.

For a checkpoint trained and served with head input enabled, add
`--args.use-head-camera` to the client command above or set
`use_head_camera: true` in the client run YAML. The robot recipe must declare
`robot.cameras.head`. The client compares its setting with the server metadata
before constructing the robot environment. If the server omits the setting,
the default wrist-only client logs a warning and continues. Head-enabled clients
require a server that advertises the setting.

Dry-run suppresses policy actions, but the robot still connects and the episode
reset can move it to the configured start pose. Add `--args.no-go-to-start` when
the connection itself must not perform that move.

### Pace-decoupled runtime

`--args.action-hz` switches the action thread on (`0`, the default, keeps the
synchronous runtime). Observations keep running at `runtime_hz`, bound by the
cameras; actions are popped from the broker at `action_hz` through a
`PacedBroker` queue of `--args.paced-queue-size` steps. RTC's `frequency_hz`
follows the rate the broker is really popped at, so its delay estimate stays in
steps of the real consumption rate.

`action_hz` above 30 plays the **same chunks faster** rather than finer: N steps
take N/`action_hz` seconds, so 60 Hz runs the 30 Hz demonstrations at twice their
speed. For chained frame-relative actions a shorter, faster chunk also drifts
less, because every step multiplies onto the previous one.

```bash
--args.action-hz 45    # 1.5x the recorded speed
```

## Train and serve the UMI-only head-camera example

With the source recording in the local LeRobot cache, run the rebase command in the
[training YAML](../../configs/_examples/pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100.yaml).
Training uses both wrists and `observation.images.head_left` from the UMI recording.

```bash
python scripts/compute_norm_stats.py \\
    --config-name pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100 --skip-hub-sync
python scripts/train.py pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100 --exp-name=umi-head
```

Serve the trained checkpoint with the same YAML.

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \\
    --policy.config=pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100 \\
    --policy.dir=checkpoints/pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100/umi-head/59999
```

In the `lerobot-xense` environment, start the [client preset](runs/fwd04-rebased-head.yaml).
It uses the forward-04 RealSense as the head input and defaults to dry-run.

```bash
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.main \\
    --args.run fwd04-rebased-head --args.host 192.168.142.220
```

## Replay a recorded episode

Use `replay.py` with an original handheld LeRobot episode. Both modes run without
a model or policy server. **Dry runs still connect and move the arms to the start
pose.** They send no replay targets. Check the reported motion and the physical
setup before adding `--args.no-dry-run`.

```bash
# Preview chunk-relative motion with planned anchors on forward-04
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.replay \
    --args.run replay-chunk-relative --args.anchor-mode planned \
    --args.repo-id Xense/xtac-umi-g1-pick-place-new-261211 --args.episode 0

# Preview the same recording with the original rebase mapping
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.replay \
    --args.run replay \
    --args.repo-id Xense/xtac-umi-g1-pick-place-new-261211 --args.episode 0
```

[Rebase](runs/replay.yaml) is the default. It aligns the full recording with
the arms' start TCPs using one world yaw, estimated from the two fingertip
headings or set with `--args.yaw-deg`.

[Chunk relative](runs/replay-chunk-relative.yaml) requires **mirrored-v1** hand
axes, coincident TCP origins and the ordered forward-04 arm pair described above.
Verify the recording and mounting. The CLI checks the arm serial numbers and
rejects datasets marked with `meta/rebase.json`. The absence of that file cannot
confirm the axis convention. Omit `--args.yaw-deg` in this mode.

For each hand, all actions in a chunk use the same recorded reference
`inv(state[s]) @ action[s+k]`. Replay uses the same axis conversion as
`policy_adapter.py`. Gripper openings remain absolute.

For `chunk_relative`, choose the anchor with `--args.anchor-mode` or the
`anchor_mode` setting in the run YAML.

- `measured` (default) uses the actual TCP poses at the start of each chunk.
  Position and orientation errors at a boundary can shift subsequent targets.
- `planned` uses the reset TCP poses for the first chunk and the previous
  planned endpoint for each subsequent chunk. Replay sends the previewed
  targets without repeating a boundary target or waiting for the arms to
  settle. Tracking errors do not change future targets.

Both settings preview the same motion from a given reset pose. At each chunk
start, replay stops if either measured TCP differs from the last command
(initially the reset pose) by more than 10 mm or 5° by default
(`--args.max-reanchor-m` and `--args.max-reanchor-deg`). Displacement limits
always refer to the initial reset pose. The CLI rejects `planned` with `rebase`.

- `--args.action-horizon 50` counts recorded actions. At quarter speed, a full
  chunk produces 200 control steps at the recording rate. The final chunk uses
  only the remaining actions.
- Ctrl+C or SIGTERM requests a stop. Reset and disconnect can move the arms.
- The default `replay_logs/` archive records the preview (`plan`), dispatched
  targets (`sent`), observations before each command (`states`) and
  `anchor_mode` (empty for `rebase`). In both anchor modes, `segment_anchors`
  contains the measured TCP states at chunk starts.
