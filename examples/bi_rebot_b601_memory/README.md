# BiRebot B601 StreamPI memory inference

Start the policy server with the trained B601 memory checkpoint. From the repository root on the robot client, run the cup-ball tracking preset.

```bash
python -m examples.bi_rebot_b601_memory.main --args.run cup-ball-tracking --args.host <server>
```

The preset uses the `dm-taccap00-09` robot recipe and targets a 30 Hz control loop. The client executes the first five actions of each chunk, then observes again and requests a new chunk. The deployment contract is `replan_steps == hist_interval == 5`. The client checks the server's `memory` metadata before connecting to the robot.

Use one client per policy server because the server keeps a single memory cache. `step` counts inference requests and must restart at zero every episode. The broker sends `reset_memory=True` on the first request. The server also resets memory at each multiple of `hist_horizon`.

## Dry run and latency gate

```bash
python -m examples.bi_rebot_b601_memory.main --args.run cup-ball-tracking --args.host <server> --args.dry-run --args.max-episode-steps 100
```

Dry-run connects to the robot, validates and logs proposed commands, and skips sending policy actions. Startup and exit resets can still move the robot. Use `--args.no-go-to-start` and `--args.reset-on-exit False` to disable those moves. Ctrl+C stops the run and cleans up the connections. A second Ctrl+C forces exit.

Measure p95 inference latency once the server is warm. Sample `get_action` in the runtime timing logs on steps that request a new chunk to include the WebSocket round trip. Deploy with the five-action window only if p95 infer latency is below **150 ms**. Otherwise retrain with `hist_interval: 10` and run with `--args.replan-steps 10` so deployment still matches training.
