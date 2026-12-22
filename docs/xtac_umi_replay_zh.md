# Xense XTac-UMI 数据回放

[UMI 位姿重定向到机器人](xtac_umi_retarget_zh.md)

本文介绍如何使用 Xense 的 [XTac-UMI 双臂示例][example] 预览和回放一条原始 LeRobot episode。直接回放读取双手 TCP 与夹爪开度，无需先转换数据、训练模型或启动策略服务器。输入字段和坐标约定见[原始数据说明](xtac_umi_retarget_zh.md#1-读懂原始数据)。

> **先做第 1 节的纯离线预览。** 第 2 节的 `replay.py` 即使默认开启 `dry_run`，也会连接机器人、复位，并可能在断开时回到 home。`--args.no-go-to-start` 只影响连接过程，无法取消 `UmiReplay.run()` 调用的复位。

源码示例基于 Xense 的 [0176cd4][commit]。`45cbf84` 支持整段 [rebase][run] 和使用实测锚点的 [chunk_relative][chunkrun]，计划锚点需要 `0176cd4`。运行前请对照源码链接确认所用版本。

## 1. 先在无硬件环境预览一条轨迹

以下示例使用 `0176cd4` 的原始回放器，把机器人替换成只返回固定起点的对象。它不会导入机器人驱动或发送动作。需要 Python 3.12、Xense 版 LeRobot 的 `get_logger`、spdlog、NumPy、SciPy、pandas、PyArrow 和 tyro。用 `DATASET` 指向直接包含 `meta/` 和 `data/` 的原始目录。

本次工作区已准备好源码快照、环境路径和两组数据的数值部分。在**原仓库根目录**可用以下命令进入该环境，后续代码块在同一 shell 执行。

```bash
source umi_offline_0176cd4/env.sh
export DATASET="$D/data/Xense"
cd "$D/code"
```

其他机器可在 `0176cd4` 仓库根目录激活匹配的环境，设置 `P=python` 和 `export DATASET=/实际路径/xtac-umi-g1-pick-place-new-261211`。以下选择实测跟踪置信度全为 1 的 episode 4。

```bash
"$P" - <<'PY'
import json
import os
from pathlib import Path
import numpy as np
from examples.xtac_umi_bi_flexiv_rizon4_rt import gripper_frame as gf
from examples.xtac_umi_bi_flexiv_rizon4_rt import rebase_umi_dataset as rb
from examples.xtac_umi_bi_flexiv_rizon4_rt import umi_replay as ur

root = Path(os.environ["DATASET"])
info = json.loads((root / "meta/info.json").read_text())
assert info.get("tcp_frame_convention") == "mirrored-v1"
assert not (root / "meta/rebase.json").exists()
episode = ur.load_episode(root, 4)
np.testing.assert_allclose(episode.actions[:-1], episode.states[1:], atol=1e-5)
homes = [
    (1.0911461115, 0.0225778054, -0.2173879445,
     0.1771182418, -0.3903220892, 0.7184417844, -0.5478312969),
    (1.0911401510, -0.0226341113, -0.2174329311,
     0.1767985225, 0.3901600540, 0.7184878588, 0.5479896069),
]
home = np.concatenate([np.r_[gf.matrix_to_pose9(rb.home_to_matrix(h)), 1.] for h in homes])

class Offline:
    def reset(self):
        pass

    def get_observation(self):
        return {"state": home.copy()}

    def apply_action(self, action):
        raise RuntimeError("Offline preview cannot dispatch commands")

for mode, anchor in [("rebase", "measured"), ("chunk_relative", "planned")]:
    replay = ur.UmiReplay(episode, replay_mode=mode, anchor_mode=anchor,
                          action_horizon=50, speed_scale=0.25)
    replay.run(Offline(), dry_run=True)
    assert np.isfinite(replay.plan).all()
    print(mode, replay.plan.shape, "seconds", len(replay.plan) / episode.fps)
    replay.save_trajectory(Path("replay_logs") / f"offline_ep4_{mode}.npz")
PY
```

该样本有 861 个动作，30 Hz，四分之一速时应输出两份 `(3444, 20)` 的计划，每份 114.8 秒。预览中的 `sent` 和 `states` 为空。这里 `rebase` 使用构造函数默认的 `measured` 参数占位，整段只取一次起点。

## 2. 在 forward-04 回放原始 episode

以下步骤使用真实机器人。离线预览结束后，请在控制机上另开终端，避免沿用模拟环境的依赖路径。

### 2.1 检查环境和工位

在装有真实驱动的控制机上，从仓库根目录启动。下列导入检查不调用机器人。若 `get_logger` 导入失败，检查是否误用了上游 LeRobot。若缺少 `flexiv_rt`，先在控制机配置匹配的 Flexiv 驱动。

```bash
conda activate lerobot-xense
export PYTHONPATH="$PWD/packages/xense-client/src:$PWD/src:${PYTHONPATH:-}"
python -c 'import flexiv_rt, xense_client; from lerobot.utils.robot_utils import get_logger'
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.replay --help
```

检查 [forward-04.yaml][recipe] 中的左右序列号、关节起点、夹爪型号和相机。确认两手方向、开合和起点与录制一致，清空复位和回放路径，现场有人可随时急停。优先检查 `observation.tracker_confidence`，回放加载器不主动过滤低置信度帧。

### 2.2 每次选择一条预览命令

以下命令会使机械臂复位。两个预设都默认 `dry_run: true`、`go_to_start: true`、`speed_scale: 0.25`。使用 `--args.repo-id` 时程序读取本地 `$HF_LEROBOT_HOME/<repo_id>`，未设置该变量时根目录是 `~/.cache/huggingface/lerobot`。不会自动下载。也可以把 `--args.repo-id "$REPO"` 整体换成 `--args.dataset-root "$DATASET"`。

```bash
MODULE=examples.xtac_umi_bi_flexiv_rizon4_rt.replay
REPO=Xense/xtac-umi-g1-pick-place-new-261211
```

**整段 rebase**，适合先检查录制起点与工位的朝向是否一致。

```bash
python -m "$MODULE" --args.run replay --args.repo-id "$REPO" --args.episode 4
```

**按实测锚点分段**，省略 `--args.anchor-mode` 也能在本地 `45cbf84` 使用。

```bash
python -m "$MODULE" --args.run replay-chunk-relative \
  --args.repo-id "$REPO" --args.episode 4 --args.action-horizon 50
```

**按计划锚点分段**，需要 `0176cd4`。适合比较预览与下发轨迹。

```bash
python -m "$MODULE" --args.run replay-chunk-relative \
  --args.anchor-mode planned --args.repo-id "$REPO" --args.episode 4 \
  --args.action-horizon 50 --args.speed-scale 0.25
```

### 2.3 核对计划后执行

检查日志中两臂的起点、偏移范围、最大位移、峰值线速度和角速度、夹爪开合时机。检查工作空间、双臂互碰和环境障碍物。通过以下程序阈值不能证明无碰撞或实际可达。

| 默认检查 | 触发条件 | 优先排查 |
|---|---|---|
| 录制跳变 | 任一手单步超过 0.1 m 或 30° | 跟踪丢失、重定位、单位与帧序 |
| 自动 yaw | 两手估计相差超过 15°，或指尖仰角绝对值超过 60° | 初始抓姿、轴向、工位朝向。手填 yaw 会跳过此检查 |
| 起点位移 | 任一目标离该臂首次复位位置超过 0.6 m | 初始工作空间和整条轨迹范围 |
| 分段边界 | 实测与上一目标相差超过 10 mm 或 5°，首段与复位值比较 | 跟踪滞后、工具偏置、速度和安装。两种锚点模式都检查 |

**执行真机动作**需要在已核对的同一条预览命令末尾加 `--args.no-dry-run`，保留相同数据、工位和速度。程序会重新复位并生成计划，不会从上一次的 NPZ 读取目标。不要靠放宽阈值来处理不明原因的拒绝。Ctrl+C 或 SIGTERM 请求停止，正常完成和收到停止请求后都可能再次复位，软件停止不能替代硬件急停。

[resample()][codec] 对平移和开度做线性插值，对旋转做 SLERP。速度 0.25 时，50 个原动作变成 200 个控制步，控制步仍按数据集 fps 调度。最后一段只使用剩余动作。

### 2.4 从源码和日志查问题

```text
replay.py main
  ├─ load_episode → UmiReplay 初始化 → 校验原始数据
  ├─ 解析 recipe → 检查手臂配对 → 建立真实环境
  └─ UmiReplay.run → reset → 读 home → 生成完整预览
       ├─ rebase          → build_plan → _run_open_loop
       ├─ chunk_relative  → encode_chunk → decode_chunk → _run_chunked
       └─ _send → env.apply_action → real_env.send_action → robot.send_action
```

[real_env.py][driver] 把 20D 向量按字段名打包，仅夹爪裁剪到 [0,1]。默认日志保存到 `replay_logs/episode<编号>_<时间>.npz`。[save_trajectory()][save] 记录 `plan`、`sent`、`states`、`times`、`home`、`segment_starts`、`segment_anchors` 和 `stop_reason`。

- 用 `sent[k]` 与 `plan[k]` 比较下发是否偏离预览。实测锚点模式允许两者不同。
- `states[k]` 是发送前读取的状态。用 `states[k+1]` 和 `sent[k]` 估计一步跟踪误差，最后一条命令没有下一帧反馈。该值包含伺服滞后。
- `segment_starts` 是录制动作下标。即使按计划锚点回放，`segment_anchors` 记录的仍是分段开始时的实测状态。
- 断开后检查是否存在日志。若在计划生成前失败，程序可能没有 NPZ，需查看终端报错。

## 3. 本次真实录制的离线结果

使用 `0176cd4`、上面的 forward-04 示例起点、50 帧分段、四分之一速和默认检查。模拟环境每次返回上次发出的目标，跳过实际等待。输入来自原始 Parquet，未下载视频。表中计数为通过回放检查并走完全部模拟控制步的 episode 数。离线转换列按[整套数据转换示例](xtac_umi_retarget_zh.md#219-离线转换整套数据)禁用了头显 yaw。

| 数据集 | 总数 | 离线转换 | 自动 yaw 回放 | 分段 measured | 分段 planned |
|---|---:|---:|---:|---:|---:|
| [Xense 拾放][pick] | 100 | 100 | 100 | 100 | 100 |
| [m1necgA 翻转][flip] | 307 | 307 | 18 | 187 | 187 |

翻转任务的自动 yaw 模式有 233 条因双手方向不一致被拒绝，另有 56 条超过 0.6 m 位移限制。两种分段模式各有 120 条超出位移限制。拾放数据中有 28 条录制出现跟踪置信度 0，仍能走完模拟流程。这也是选择 episode 4 做示例的原因。

工作区的 `umi_offline_0176cd4/results/{Xense,m1necgA}_sim.csv` 保存逐条状态。`bench.py` 是本次离线验证脚本，未包含在 Xense 原始代码中。结果只覆盖数据与程序逻辑，未验证实际跟踪、碰撞、抓取成功率或 Gento 逆解。

## 4. 换到 Gento 时的接口边界

Xense 示例的输出是双 Flexiv 的绝对 TCP 和开度。Gento 的 [ROS 2 客户端][gento] 接收 21D 关节与夹爪动作。移植时可以复用数据读取、相对运动编码和插值。需要另行标定两侧工具到法兰的完整变换、确定 Gento 世界系与起点、求躯干和双臂逆解，再检查关节连续性、速度、加速度、碰撞和正解误差。不要直接套用 forward-04 的 C 或把 20D 向量发给 Gento。

[example]: https://github.com/XenseRobotics-AI/xense-openpi/tree/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt
[commit]: https://github.com/XenseRobotics-AI/xense-openpi/commit/0176cd4cb4387df40f33ddddd42221f37e946d1c
[pick]: https://huggingface.co/datasets/Xense/xtac-umi-g1-pick-place-new-261211/tree/b3ea471a9596dc35af5d5751696d9a4202866cb1
[flip]: https://huggingface.co/datasets/m1necgA/xtac-umi-g1-flip-261214/tree/26b6bfaa930b5507d88323be50240da3ced2f9b5
[gento]: https://github.com/HengdongTech/xense-openpi-tactile-tianji/blob/8c287ece1992e6e7da8dd536b0282dbd0984103c/examples/gento/main.py#L422-L504
[run]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/runs/replay.yaml
[chunkrun]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/runs/replay-chunk-relative.yaml
[codec]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/replay_trajectory.py#L43-L112
[driver]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/real_env.py#L150-L201
[save]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L374-L406
[recipe]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/bi_flexiv_rizon4_rt/recipes/forward-04.yaml
