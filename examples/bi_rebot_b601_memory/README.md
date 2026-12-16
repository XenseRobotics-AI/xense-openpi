# BiRebot B601 sliding window and target memory

Run all commands from the repository root. Both configs use the cup-ball dataset and require
`replan_steps == hist_interval == 5`.

| Config | Model | Role |
| --- | --- | --- |
| `pi05_sliding_bi_rebot_cup_ball_tracking_1028_h100` | `hist_horizon: 3`, no memory module | serves the existing sliding-window weights |
| `pi05_memory_bi_rebot_cup_ball_tracking_1028_h100` | `hist_horizon: 3`, `memory_history: 36` | long-term memory, fine-tuned from those weights |

## Serve the sliding-window checkpoint

The sliding config can serve checkpoint 59999 without retraining. The old directory name
identifies the checkpoint on disk. The old periodic reset algorithm has been removed.

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config=pi05_sliding_bi_rebot_cup_ball_tracking_1028_h100 \
  --policy.dir=checkpoints/pi05_stream3_bi_rebot_cup_ball_tracking_1028_h100/59999
```

Serving loads normalization stats from `<policy.dir>/assets/Xense/Cup_Ball_Tracking_1028`, so
you can skip `compute_norm_stats.py`. Both presets reserve 128 tokens per prompt. The
recorded task with its 20D state used at most 101. Check token length before changing the task.

## Fine-tune the long-term memory model from those weights

```bash
python scripts/train.py pi05_memory_bi_rebot_cup_ball_tracking_1028_h100 --exp-name=cup_memory_01
```

The config initializes from `checkpoints/pi05_stream3_bi_rebot_cup_ball_tracking_1028_h100/59999/params`
and reads norm stats from `.../59999/assets`. That checkpoint has no memory module, so the
memory weights start fresh. The rest of the model starts from 59999.
`batch_size` must be divisible by the device count, so override `--fsdp-devices` and
`--batch-size` on a machine with fewer than 8 devices.

Start the new run without `--resume`. To resume an interrupted memory run, add `--resume`
with its original `--exp-name`. This restores the training step and optimizer state from
`checkpoints/<config_name>/<exp_name>/<step>`. The data loader starts fresh.

`python scripts/compute_norm_stats.py --config-name <config>` writes to
`assets/<config_name>/<repo_id>`. It is only needed for a config that has no
`data.assets.assets_dir`, such as training the sliding config from base weights. The memory
config reads the 59999 assets directly.

For a completed 40,000-step run, serve the fine-tuned checkpoint with

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
  --policy.config=pi05_memory_bi_rebot_cup_ball_tracking_1028_h100 \
  --policy.dir=checkpoints/pi05_memory_bi_rebot_cup_ball_tracking_1028_h100/cup_memory_01/39999
```

The server rejects checkpoint 59999 with the memory config because it lacks `target_memory`
parameters. It also rejects a memory-trained checkpoint with the sliding config.

## Client

```bash
python -m examples.bi_rebot_b601_memory.main --args.run cup-ball-tracking --args.host <server>
```

The preset uses the `dm-taccap00-09` robot recipe and targets a 30 Hz control loop. The client
executes the first five actions of each chunk, then observes again and requests a new chunk.
Before connecting to the robot it checks that the server advertises `sliding-v2`, a positive
`hist_horizon`, a `hist_interval` equal to `replan_steps`, and a non-negative `memory_history`.

## Memory protocol

- One client per server. A memory policy carries episode state, so a second connection is closed
  with code 1013 (`TRY_AGAIN_LATER`) before it touches the policy, and the client does not retry.
  The slot is released on every exit path of the previous connection.
- `step` counts inference requests, one per requested chunk, and must increase by exactly one.
  The server rejects a non-integer or negative step, a repeated step, and a gap.
- The first request of an episode must be `step=0` or carry `reset_memory=True`. A new connection
  also drops the cached memory, so a reconnect cannot continue the previous episode.
- The memory is rebuilt only at `step=0` or an explicit reset. It is not cleared on a fixed
  schedule, and it is not cleared at multiples of `hist_horizon`.
- Warmup sends one `step=0` request with `reset_memory=True` and discards the response. The real
  first step resets again and uses its own chunk.
- Each runtime episode calls the broker's reset, which restarts the step counter at zero.

## Window and memory frames

With `hist_horizon: 3` the window contains the current observation and the previous two, one
replan apart. The image encoder runs once per request. The language model processes three
window start points in a batch to reproduce a full replay of the latest three observations.
This keeps cache size fixed but increases the steady-state cost of each request.

With `memory_history: 36`, training uses 36 extra head-camera frames sampled one replan
apart before the window. Only the memory module receives these earlier visual features.
The client never sends those frames. Online, the server extends its cached window and folds the
current head frame into the memory on every request, for as long as the episode runs.

## Dry run and latency gate

```bash
python -m examples.bi_rebot_b601_memory.main --args.run cup-ball-tracking --args.host <server> --args.dry-run --args.max-episode-steps 100
```

Dry run connects to the robot and still requests chunks from the policy server, so the full memory
path runs. Each proposed command is validated (finite 20D action, non-degenerate rotation columns,
gripper clamp) and logged as `DRY RUN action: ...` instead of being sent to the robot. Startup and
exit resets can still move the robot. Use `--args.no-go-to-start` and `--args.reset-on-exit False`
to disable those moves. Ctrl+C stops the run and cleans up the connections. A second Ctrl+C forces
exit.

Measure p95 inference latency once the server is warm. The runtime timing log prints
`get_action` for every step, but only steps that request a new chunk reach the server, so sample
those steps to include the WebSocket round trip. The server logs its own inference time, and the
response carries `policy_timing.infer_ms` (model time, measured after the actions are copied back
to the host) and `server_timing.infer_ms`. The broker returns only the action, so those fields do
not reach the client log.

Deploy with the five-action window only if p95 latency measured this way is below **150 ms**.
Also check the actual time between replans. The client waits for each new chunk synchronously,
so a slow request can delay the next action even when the p95 check passes. Compare early
and late requests in the same episode, including observation capture and action execution.
If you change the interval, retrain with the matching `hist_interval` before changing
`--args.replan-steps`.
