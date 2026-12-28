# 天机双臂 + Wuji 双手部署

从 xense-openpi 仓库根目录运行 `python -m examples.bi_tianji_wuji.main`。
`--args.run stamp-card` 选择盖章任务并开启 RTC，`--args.robot-recipe block-sort` 选择积木任务并使用同步推理。
两者的手指字段顺序不同。程序在连接设备前核对已知训练配置和 `action_layout`，
并检查服务器返回的配置名是否与 `expected_config` 一致。

## 上位机环境

在 `lerobot-xense` 环境运行离线测试。真机需要带有 `tianji_arm_wuji`、`wuji_retargeting`
和硬件 SDK 的 LeRobot 分支，且 `TianjiArmWujiConfig` 须支持盖章 recipe 的 `wuji_control_mode`。
不要用 openpi 的完整依赖覆盖上位机的 LeRobot 分支。
客户端仅需本仓库的 `xense_client`、NumPy、Pillow、msgpack、websockets、tyro、PyYAML；
recipe 解码还使用硬件环境中的 draccus。无需在上位机加载模型或安装训练依赖。

盖章 recipe 已用 `lerobot-xensehand` 的 `fix/tianji-wuji-record` 分支
（`bf6c1f1`）和对应的 Hand 2 URDF 做过离线配置与映射测试。
如需安装，在该驱动仓库根目录和已创建的硬件环境中运行以下命令。
先确认当前驱动版本适用于工位，安装时需要访问驱动的 SDK 子模块。

```bash
conda activate lerobot-xensehand
bash ./setup_env.sh --install tianji wuji
bash ./setup_env.sh --verify tianji wuji
```

在同一环境里安装客户端依赖。天机命令行入口会优先使用本仓库的
`packages/xense-client/src`，无需替换共享环境中其他项目安装的 `xense_client`。

```bash
conda activate lerobot-xensehand
cd ~/xense-openpi  # 按上位机的实际路径调整
python -m pip install 'tyro>=0.9.5' PyYAML 'websockets>=14' msgpack pillow
python -c 'import lerobot; print(lerobot.__file__)'
python -m examples.bi_tianji_wuji.main --help
```

检查 `lerobot.__file__` 指向上位机实际使用的硬件分支。
RTC 启动日志中的 `RTC broker` 应指向本仓库的 `rtc_action_chunk_broker.py`。
程序会在连接服务器和设备前检查 `fail_fast` 参数。单独运行测试或导入模块时，
可用 `PYTHONPATH="$PWD/packages/xense-client/src:$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pytest -q examples/bi_tianji_wuji`。
配置文件解码和 `--help` 不连接硬件。

## 盖章任务（1228）

在 GPU 服务器的仓库根目录启动策略服务。使用与 checkpoint 配套的
`configs/_examples/pi05_base_bi_tianji_wuji_stamp_card_1228_h200.yaml`。
盖章 RTC 要求训练和服务端的生效配置都启用 `model.enable_training_time_rtc: true`。
同名的 `configs/` 文件优先于 `configs/_examples/`。启动服务时核对日志中的
`Using training_time_rtc_sample_actions`。下面以本地 `checkpoints/49999` 为例，
其他机器请把 `CKPT` 改为实际含 `params/` 和 `assets/` 的步数目录。权重和归一化文件需单独部署。

```bash
CKPT=checkpoints/49999
test -d "$CKPT/params" && test -f "$CKPT/assets/Xense/tianji_wuji_stamp_card_20261225/norm_stats.json" && \
  uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config=pi05_base_bi_tianji_wuji_stamp_card_1228_h200 \
    --policy.dir="$CKPT"
```

上位机使用相同版本的客户端和 `runs/stamp-card.yaml`。默认服务器为
`192.168.50.87:8000`，可通过 `--args.host` 和 `--args.port` 覆盖。
通用的 `--args.run dry-run` 使用积木配置。盖章任务请先用 `stamp-card-dry-run` 检查。
它保留相同的模型、动作布局及 RTC 参数，每次请求允许 60 秒，给首次 JIT 编译留出时间。
试跑 100 步后检查 `logs/bi_tianji_wuji_stamp_card_dry_run.log`，确认出现多次
`RTC chunk`、动作形状为 `(50, 58)`，且预热后的 `frozen_steps` 大于零。
保持策略服务运行，再启动正式推理。

```bash
# 查看生效参数，不连接设备
python -m examples.bi_tianji_wuji.main --args.run stamp-card --help

# 验证上位机驱动、相机配置与双手关节限位，不连接设备
python - <<'PY'
from examples.bi_tianji_wuji.recipe import load_robot_config
from examples.bi_tianji_wuji.safety import load_finger_limits

load_robot_config("stamp-card")
print(len(load_finger_limits()), "joint limits")
PY

# 连接真实设备并保持位置，运行 RTC 预热和跨块推理，不复位、不下发模型动作
python -m examples.bi_tianji_wuji.main --args.run stamp-card-dry-run

# 同步推理对照，仍会连接设备并保持位置
python -m examples.bi_tianji_wuji.main --args.run stamp-card-dry-run \
  --args.no-rtc-enabled --args.max-episode-steps 50
```

正常运行默认先复位双臂和双手。
盖章工位使用双手端口 50001、TCP Z 偏移 −80 mm 和三路 RGB 相机。
双腕相机手动曝光 20000 μs，增益 128。部署限速保留 0.5 m/s 和 1.0 rad/s，
低于采集时的 1.0 m/s 和 3.14 rad/s。动作按数据集的 30 Hz 执行。

正常执行前请确认工位安全。默认每次运行一个 episode，可用 `--args.max-episode-steps` 限制总步数。
加上 `--args.continuous` 后会忽略步数上限，持续执行到手动中断。每个动作块仍会检查双手 40 个关节的限位。

```bash
# 正常执行盖章，开始前复位
python -m examples.bi_tianji_wuji.main --args.run stamp-card

# 持续盖章推理，启动时复位一次，按 Ctrl+C 结束
python -m examples.bi_tianji_wuji.main --args.run stamp-card --args.continuous
```

`action_layout: stamp-card` 同时控制发送给模型的 state 顺序、返回动作到具名关节的映射
和关节限位检查。已知模型名与字段布局不匹配时，程序在导入硬件驱动前拒绝启动；
不能只覆盖 `expected_config` 而沿用积木字段顺序。
盖章 recipe 显式固定采集驱动的双臂坐标变换和 Home 关节角，避免驱动默认值更新后漂移。
盖章日志单独写入 `logs/bi_tianji_wuji_stamp_card.log`。

字段顺序采用零起始索引：左 TCP 为 0–8，右 TCP 为 9–17，左手为 18–37，右手为 38–57。
TCP xyz 单位为米；r1–r3、r4–r6 分别为旋转矩阵的第一、第二列；手指角度单位为弧度。
每只手的 SDK 节点顺序为 1–4（thumb）、6–9（index）、11–14（middle）、
16–19（ring）、21–24（pinky）。客户端使用具名字段，反馈帧按节点 ID 重排。

离线核对的边界：

- `driver_mapping_test.py` 使用真实驱动转换代码和模拟传输，禁止连接设备；覆盖全部
  58 维输入以及双臂原生目标、双手 SDK 命令的映射。
- server metadata 的模型名和路径不能证明服务器实际训练数据的字段顺序、归一化文件
  或 delta 配置正确，仍需核对服务器训练配置及 checkpoint assets。
- 当前驱动的工作空间、双臂距离检查默认关闭。字段一致及关节角限位通过不代表防碰撞通过；
  开启空间约束前需核实其坐标系和工位边界，不能直接用数据包围盒替代安全工作空间。
- 当前驱动的复位完成表示插值轨迹结束，位置/速度误差检查仅作为诊断，并不阻止后续推理。
  `dry-run` 仍使能位置保持，不能作为不触发设备控制的离线测试。

## 积木任务

运行旧积木 checkpoint 时，请先将训练时使用的
`pi05_base_bi_tianji_wuji_block_sort_0925_h100.yaml` 放入 GPU 服务器仓库的 `configs/` 目录。
旧版示例可从提交 `fd7774f` 的 `configs/_examples/` 目录获取。

### 启动推理服务器

在 GPU 服务器上运行，替换 checkpoint 路径：

```bash
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_base_bi_tianji_wuji_block_sort_0925_h100 \
  --policy.dir=/path/to/checkpoints/pi05_base_bi_tianji_wuji_block_sort_0925_h100/<exp>/<step>
```

checkpoint 需包含 `params/` 及 `assets/Xense/TW-block-sort-0918/norm_stats.json`。
`serve_policy.py` 会把 `config` 和 `checkpoint_dir` 写进 server metadata；
上位机在连接机器人之前检查其中的训练配置名，不符则拒绝运行，并把 metadata 写入日志。

### 工位与启动

`recipes/block-sort.yaml` 的 IP、相机序列号及 TCP 来自现有采集 recipe。
首次使用先核对实际工位。双臂世界坐标变换和 Home 关节角默认继承
`TianjiArmWujiConfig`；若采集时覆盖过这些值，部署 recipe 必须写入相同值。
部署模板使用驱动默认速度上限 0.5 m/s、1.0 rad/s，低于采集 recipe 的
1.5 m/s、3.14 rad/s；真机确认跟随效果后按需要调整。
也可用 `--args.robot-recipe /path/to/record.yaml` 读取原采集文件的 `robot:` 部分。
加载器关闭深度、连接时回 Home、断开时手指回零；嵌套 `wuji:` 不支持，使用扁平 `wuji_*` 字段。

```bash
# 真实状态/图像输入，推理并记日志，不下发 policy 动作或复位命令
python -m examples.bi_tianji_wuji.main --args.run dry-run --args.host SERVER_IP

# 短程执行，开始前双臂及双手复位；每次只执行预测前 10 步
python -m examples.bi_tianji_wuji.main --args.robot-recipe block-sort --args.host SERVER_IP \
  --args.action-horizon 10 --args.max-episode-steps 30

# 正常执行
python -m examples.bi_tianji_wuji.main --args.robot-recipe block-sort --args.host SERVER_IP
```

dry-run 仍连接并使能驱动：Wuji 底层会发送当前位置保持命令，因此不等同于断电或只读连接。
它不会发送 policy 动作、启动复位、退出回 Home 或手指回零。
正常执行默认在每个 episode 开始前复位，等待双臂和双手完成；
使用 `--args.no-reset-on-start` 可从当前位置开始。
正常完成、Ctrl+C 和异常退出均不自动回 Home，而是取消机械臂流式目标、断开设备。
物理急停仍使用设备急停。

## 数据与时序

- 状态和动作严格使用 58 维：左 TCP 9 + 右 TCP 9 + 左手 20 + 右手 20，
  与所选数据集的 `action` 字段名逐一对应。
  采集时 86 维 state 末尾的 28 维机械臂关节位置／速度不传给模型
  （训练侧由 `TruncateState(58)` 丢弃）。
- 与 `bi_flexiv_rizon4_rt` 一致，每步直接调用 `TianjiArmWuji.get_observation()` 读取实测 state：
  TCP 为天机关节反馈经 FK 得到的位姿，手指 40 维为 Wuji 反馈线程缓存的最新关节状态帧，
  而不是上一次发送的命令。需要 lerobot-xensehand ≥ `fa4445c`（fix(wuji): separate measured feedback
  from command state），更早的版本手指返回的是 500 Hz 插值命令。
- 盖章数据 `TW-Record-1208/stamp_card_20261208_172812` 的每只手依次为
  thumb、index、middle、ring、pinky。积木数据 `Xense/TW-block-sort-0918`
  依次为 index、middle、pinky、ring、thumb。每指四关节。
  状态读取、动作下发和关节限位均使用同一顺序，底层设备顺序由 Wuji 驱动处理。
- 图像为三路（head、left_wrist、right_wrist）uint8 RGB，等比例补边至 224×224，发送 CHW。
- 服务端完成归一化、离散状态 token 化、delta 到 absolute 的恢复及 padding 裁剪
  （`use_delta_cartesian_actions: true`，TCP 18 维与手指 40 维均相对当前 state 做 delta）；
  上位机按绝对目标执行，不做额外 delta 累加。手指目标越过 URDF 限位最多 0.05 rad 时裁回限位，
  超过该容差则拒绝整块，详见[推理限位说明](SAFETY.md)。
- 盖章默认使用 RTC。预热时保持位置，执行时每步读取观测并以 30 Hz 为目标频率取出一条动作。
  模型每块输出 50 步，`execution_horizon` 按协议传给服务端，不能改变模型的输出长度。
  队列剩余 20 步（`action_queue_size_to_get_new_actions`）时开始后台预取。
  前缀使用待执行的 58 维绝对目标，服务端按当前观测转换。预测延迟以动作步数计，
  `default_delay` 为 4，`delay_margin` 为 2，默认不混合动作（`blend_steps: 0`）。
  模型仅冻结前 `inference_delay` 步。当前训练配置设定 `model.max_delay: 10`，覆盖 0–9 步。
  客户端的 `max_inference_delay: 9` 对应训练上限 `model.max_delay - 1`，估计超过上限时会截断并记录 warning。
  若更新 checkpoint 并提高 `model.max_delay`，需同步调整客户端上限。
  实际消耗步数超过本次发送的 `inference_delay` 时，客户端丢弃该块、终止本轮并保持位置。
  第二次预热从第一块的起始位置取前缀。正常换块时不调用 `cancel()`。
  每次返回的 50×58 维动作块均检查限位和已冻结的前缀。校验失败、请求异常或队列耗尽时终止本轮。
  查看日志中的 `frozen_steps` 可确认回传前缀已通过检查。首次请求没有前缀，值为 0。
  dry-run 另记录每块的估计延迟、实际消耗步数及合并后的队列长度。
- 关闭 RTC 后，每次换块先调用天机 `cancel()` 结束流式控制，双手保持最后目标，
  再读取新观测并等待推理。`--args.action-horizon` 仅在此模式下控制每块执行的步数（1–50）。
- 正式推理请求默认超时 10 秒，盖章试跑为 60 秒。控制循环不追赶补发，不放宽驱动 0.5 秒命令 watchdog。
- `logs/bi_tianji_wuji.log` 追加记录配置、维度顺序、server metadata、
  推理耗时及每一步完整 58 维状态／动作；可用 `--args.log-file` 分开保存每次实验。

首版不包含 LeRobot 数据录制、Pico/Manus 接管或视频订阅。
