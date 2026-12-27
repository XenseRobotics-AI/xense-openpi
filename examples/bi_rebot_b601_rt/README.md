# BiRebot B601 RT 推理（含 RTC）

平台 09 的键帽组装和积木分拣都使用 `LeRobotBiRebotB601DataConfig`。
启动前核对任务、服务端训练配置和客户端预设。两套预设使用不同的控制增益和双臂串口配置。

## 键帽组装（Assemble_Keycaps_1209）

GPU 机器加载 1226 训练配置，`--policy.dir` 指向含 `params/` 和 `assets/` 的步数目录。
下例使用本地下载的 50000 步目录。若直接使用训练输出，请在配置名与步数之间加上实验名目录。

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_base_bi_rebot_09_assemble_keycaps_rtc_1226_h100 \
  --policy.dir=checkpoints/pi05_base_bi_rebot_09_assemble_keycaps_rtc_1226_h100/50000
```

上位机在仓库根目录使用安装了 `lerobot-xense`、Rebot 原生 SDK 和本仓库
`xense-client` 的环境。以下客户端命令会连接硬件并执行动作。将 `SERVER_IP` 替换为 GPU 机器地址。

```bash
python -m examples.bi_rebot_b601_rt.main \
  --args.run assemble-keycaps-rtc --args.host SERVER_IP
```

预设省略 `task`，由服务端提供与训练数据一致的组装指令。请勿套用分拣预设或
`bi_rebot_b601_memory` 入口。键帽专用的 `dm-taccap00-09-keycaps` 配方沿用采集时的
MIT 增益和固定 USB 路径（左臂端口 1.2，右臂端口 1.1）。变更接线后先核实左右臂。

**离线检查**可运行 `python -m examples.bi_rebot_b601_rt.main --args.run assemble-keycaps-rtc --help`。
`--args.dry-run` 仍会连接硬件，可能复位双臂、打开夹爪和退出回零。

## 积木分拣（bi_rebot_09_pick_and_place_1023）

在 GPU 机器启动分拣 checkpoint。

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_base_bi_rebot_09_pick_and_place_rtc_1023_h100 \
  --policy.dir=/path/to/checkpoint
```

上位机的分拣预设会向服务端发送积木颜色匹配指令。

```bash
python -m examples.bi_rebot_b601_rt.main \
  --args.run pick-and-place-rtc --args.host <server-ip>
```

## 其他启动选项

分拣配方可用 dry-run 检查相机、状态和模型输出。它仍会连接机器人，执行 recipe
中的启动复位、夹爪初始化和退出回零，**只禁止下发模型动作**：

```bash
python -m examples.bi_rebot_b601_rt.main \
  --args.run dry-run --args.host <server-ip>
```

所有参数支持 `--help`；优先级为默认值 < run YAML < CLI。普通 chunk 推理：

```bash
python -m examples.bi_rebot_b601_rt.main \
  --args.robot-recipe dm-taccap00-09 --args.host <server-ip> \
  --args.action-horizon 50
```

也可直接加载 lerobot 的采集/遥操作 recipe，读取其中的 `robot:` 块。
相对 URDF 路径按 recipe 所在目录及其祖先目录解析，支持从 openpi 目录启动：

```bash
python -m examples.bi_rebot_b601_rt.main \
  --args.robot-recipe /path/to/lerobot-xense/recipes/record/bi_rebot_b601_rt/dm-taccap00-09.yaml \
  --args.rtc-enabled --args.host <server-ip>
```

## 数据和硬件约定

- 20 维顺序：左 TCP `[0:9]`、左夹爪 `[9]`、右 TCP `[10:19]`、右夹爪 `[19]`。
  两臂 TCP 各自在自己的基座坐标系中，旋转为矩阵前两列。
- 驱动的 `head`、`left_left_wrist`、`right_right_wrist` 分别映射到 policy 的
  `head`、`left_wrist`、`right_wrist`。腕部双前缀来自双臂驱动，匹配实际数据。
  相机名称变化时用 `--args.head-camera`、`--args.left-wrist-camera`、
  `--args.right-wrist-camera` 指定；缺少任何一路会报错。
- 模型输出是绝对 TCP 目标。客户端不再做 delta 转换；外置夹爪限制在 `[0, 1]`。
  两臂动作的有限性和旋转有效性均在发送左臂之前检查。
- 默认不采集触觉。`--args.task` 可覆盖 checkpoint 的默认任务文本。
- 两套配方通过 `motor_family: dm` + `taccap_follower` 选择 SDK 内置的
  `DM_TacCap00/urdf/rebot_b601_dm_taccap_v1_gripper.urdf` 及对应 offset 文件。
  仅分拣配方 `dm-taccap00-09` 按右臂先插、左臂后插对应 `auto:first` / `auto:second`。
  迁移到其他平台时应替换 recipe，保持模型、TCP、夹爪和相机与训练数据相符。

## RTC 和执行节奏

`--args.rtc-enabled` 启用异步取动作、延迟估计、剩余动作前缀引导及队列合并。
客户端向服务端发送 **绝对 20 维动作前缀**；服务端使用当前状态及 Rebot
DataConfig 的 `[9 TCP, 1 gripper, 9 TCP, 1 gripper]` mask 做 delta 编码和归一化。
服务端需要本仓库支持 RTC 的代码及上面的 RTC 训练配置。

默认 `runtime_hz: 30` 与采集频率一致，底层 Rebot 控制器自行做 100 Hz 插值。
队列剩余 20 步时请求下个 chunk，初始延迟 4 步，延迟余量 2 步，默认不开线性混合。
预热和队列耗尽时不冻结动作前缀。正常推理最多冻结 9 步，与训练采样范围一致。
推理期间实际消耗的步数达到冻结长度时，切换处的第一步就可能来自新预测，动作连续性无法保证。
dry-run 会打印 RTC 延迟、队列长度等指标。

可用 `--args.action-hz 30` 解耦观测与动作线程，保持动作消费频率独立于图像读取。
此时 RTC 延迟估计使用 `action_hz`；额外的 paced 队列默认仅 1 步，减少前缀之外
的缓存延迟。提高 `action_hz` 会加快执行训练轨迹，不会自动对动作做时间插值。

启动只执行一次初始复位，后续 episode 使用驱动的 `rt_moving` 等待真实复位完成；
超时/故障直接传播。`--args.no-go-to-start` 关闭启动和 episode 复位；
`--args.reset-on-exit False` 关闭断开时回零。Ctrl+C 停止执行并清理连接，
第二次 Ctrl+C 强制退出。dry-run 和测试均不能代替真机验证。
