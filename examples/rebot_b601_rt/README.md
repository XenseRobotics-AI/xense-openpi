# Rebot B601 RT 单臂推理（含 RTC）

对应 `lerobot.robots.rebot_b601_rt` 单臂驱动。整体沿用
`examples/bi_rebot_b601_rt` 的 WebSocket policy、RTC、Runtime 和 recipe 机制，
但状态/动作从双臂 20 维改为单臂 10 维。

## 启动

在 GPU 机器启动单臂 10D checkpoint。其数据配置必须使用单臂 Rebot 的
`[9 TCP, 1 gripper]` 布局，RTC 差分掩码为 `make_bool_mask(9, -1)`；不要直接使用
双臂 20D 配置。

```bash
python scripts/serve_policy.py policy:checkpoint \
  --policy.config=<single-arm-rebot-config> \
  --policy.dir=/path/to/checkpoint
```

机器人端在 xense-openpi 根目录运行，使用安装了当前 `lerobot-xense`、Rebot
原生 SDK 和本仓库 `xense-client` 的环境（与采集数据的环境一致）：

```bash
python -m examples.rebot_b601_rt.main \
  --args.run pick-and-place-rtc --args.host <server-ip>
```

检查相机、状态和模型输出时可使用 dry-run。它仍会连接机器人，执行 recipe
中的启动复位、夹爪初始化和退出回零，**只禁止下发模型动作**：

```bash
python -m examples.rebot_b601_rt.main \
  --args.run dry-run --args.host <server-ip>
```

所有参数支持 `--help`；优先级为默认值 < run YAML < CLI。普通 chunk 推理：

```bash
python -m examples.rebot_b601_rt.main \
  --args.robot-recipe dm-taccap00-09 --args.host <server-ip> \
  --args.action-horizon 50
```

也可直接加载 lerobot 的单臂采集/遥操作 recipe，读取其中的 `robot:` 块。
相对 URDF 路径按 recipe 所在目录及其祖先目录解析：

```bash
python -m examples.rebot_b601_rt.main \
  --args.robot-recipe /path/to/lerobot-xense/recipes/record/rebot_b601_rt/dm-taccap00-09.yaml \
  --args.rtc-enabled --args.host <server-ip>
```

## 数据和硬件约定

- 10 维顺序为 TCP `[0:9]`、夹爪 `[9]`，即
  `[tcp.x, tcp.y, tcp.z, tcp.r1-r6, gripper.pos]`。这与双臂布局中任意一臂的
  10 维语义一致；单臂驱动的键名不带 `left_` / `right_` 前缀。
- TCP 位于该臂基座坐标系，旋转为矩阵前两列。模型输出是绝对 TCP 目标，
  客户端不做 delta 转换；外置夹爪限制在 `[0, 1]`，原生第七轴保持弧度语义。
- 模型图像键为 `head` 和 `right_wrist`，对应单臂右臂数据。驱动自动发现的
  默认腕部相机键为 `right_wrist`；相机名称变化时用
  `--args.head-camera`、`--args.right-wrist-camera` 指定，缺少任何一路会报错。
- 默认不采集触觉。`--args.task` 可覆盖 checkpoint 的默认任务文本。
- `recipes/dm-taccap00-09.yaml` 使用平台 09 的单臂右臂采集配置，通过
  `motor_family: dm` + `taccap_follower` 选择 SDK 内置 URDF 和 offset 文件。
  迁移到其他平台时应替换 recipe，保持模型、TCP、夹爪和相机与训练数据相符。

## RTC 和执行节奏

`--args.rtc-enabled` 启用异步取动作、延迟估计、剩余动作前缀引导及队列合并。
客户端向服务端发送**绝对 10 维动作前缀**；服务端使用当前状态和单臂
`[9 TCP, 1 gripper]` mask 做 delta 编码和归一化。

默认 `runtime_hz: 30` 与采集频率一致，底层 Rebot 控制器自行做 100 Hz 插值。
队列剩余 20 步时请求下个 chunk，初始延迟 4 步，延迟余量 2 步，默认不开线性混合。

可用 `--args.action-hz 30` 解耦观测与动作线程，保持动作消费频率独立于图像读取。
提高 `action_hz` 会加快执行训练轨迹，不会自动对动作做时间插值。

启动只执行一次初始复位，后续 episode 使用驱动的 `rt_moving` 等待真实复位完成。
`--args.no-go-to-start` 关闭启动和 episode 复位；`--args.reset-on-exit False`
关闭断开时回零。Ctrl+C 停止执行并清理连接，第二次 Ctrl+C 强制退出。
dry-run 和测试均不能代替真机验证。
