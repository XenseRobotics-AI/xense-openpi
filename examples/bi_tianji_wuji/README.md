# 天机双臂 + Wuji 双手部署（无 RTC）

入口为 `python -m examples.bi_tianji_wuji.main`，从 xense-openpi 仓库根目录运行。
默认使用积木训练配置 `pi05_base_bi_tianji_wuji_block_sort_0925_h100`
（`configs/_examples/pi05_base_bi_tianji_wuji_block_sort_0925_h100.yaml`）；
盖章任务使用 `--args.run stamp-card`，同时选择对应模型、任务指令和字段顺序。

客户端移植自 TacXense 已上真机验证的 `examples/bi_tianji_wuji`
（配置 `qwen3_5_2b_bi_tianji_wuji_block_sort_0920_a15_backbone_lr_split_h200`），
积木任务保留原有状态／动作顺序；盖章任务按其采集数据切换手指顺序。
图像预处理、执行时序与生命周期沿用原客户端。

## 上位机环境

使用 `lerobot-xensehand` conda 环境及该仓库的硬件 SDK。
不要用 openpi 的完整依赖覆盖上位机的 LeRobot 分支。
客户端仅需本仓库的 `xense_client`、NumPy、Pillow、msgpack、websockets、tyro、PyYAML；
recipe 解码还使用硬件环境中的 draccus。无需在上位机加载模型或安装训练依赖。

```bash
conda activate lerobot-xensehand
cd /home/li/hubo/xense-openpi
python -m pip install -e ./packages/xense-client --no-deps
python -m pip install 'tyro>=0.9.5' PyYAML 'websockets>=14' msgpack pillow
python -c 'import lerobot; print(lerobot.__file__)'
python -m examples.bi_tianji_wuji.main --help
```

`lerobot.__file__` 应位于 `/home/li/hubo/lerobot-xensehand`。
配置文件解码和 `--help` 不连接硬件。

## 启动推理服务器

在 GPU 服务器上运行，替换 checkpoint 路径：

```bash
uv run scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_base_bi_tianji_wuji_block_sort_0925_h100 \
  --policy.dir=/path/to/checkpoints/pi05_base_bi_tianji_wuji_block_sort_0925_h100/<exp>/<step>
```

checkpoint 需包含 `params/` 及 `assets/Xense/TW-block-sort-0918/norm_stats.json`。
`serve_policy.py` 会把 `config` 和 `checkpoint_dir` 写进 server metadata；
上位机在连接机器人之前检查其中的训练配置名，不符则拒绝运行，并把 metadata 写入日志。

## 工位与启动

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
python -m examples.bi_tianji_wuji.main --args.run block-sort --args.host SERVER_IP \
  --args.action-horizon 10 --args.max-episode-steps 30

# 正常执行
python -m examples.bi_tianji_wuji.main --args.run block-sort --args.host SERVER_IP
```

dry-run 仍连接并使能驱动：Wuji 底层会发送当前位置保持命令，因此不等同于断电或只读连接。
它不会发送 policy 动作、启动复位、退出回 Home 或手指回零。
正常执行默认在每个 episode 开始前复位，等待双臂和双手完成；
使用 `--args.no-reset-on-start` 可从当前位置开始。
正常完成、Ctrl+C 和异常退出均不自动回 Home，而是取消机械臂流式目标、断开设备。
物理急停仍使用设备急停。

## 盖章任务

在 `runs/stamp-card.yaml` 中用 `host` 和 `port` 指定推理服务器，
将 `expected_config` 设为服务端加载的模型配置名。任务指令为
`Take out the card paper and stamp it.`。指令和字段顺序已对照本机
`TW-Record-Test-1120/stamp-card_20261120_*` 的任务及特征元信息。
服务端需加载该训练配置和对应 checkpoint；本客户端配置不会切换远程模型。

`recipes/stamp-card.yaml` 来自 `lerobot-xensehand/recipes/record/tianji_wuji/grasp_demo.yaml`
的盖章工位：机器人 `192.168.50.190`、双手 `192.168.50.110:50001` /
`192.168.50.111:50001`、TCP Z 偏移 -80 mm，并保留采集时的三路相机序列号及双腕
手动曝光（20000 μs、gain 128）。执行频率按数据集设为 30 Hz；运动限速沿用部署值
0.5 m/s、1.0 rad/s，连接与断开时不自动回 Home。

```bash
# 检查实际生效的参数，不连接机器人
python -m examples.bi_tianji_wuji.main --args.run stamp-card --help

# 读取真实图像/状态并推理，不下发 policy 动作或复位（仍使能驱动保持位置）
python -m examples.bi_tianji_wuji.main --args.run stamp-card \
  --args.dry-run --args.no-reset-on-start --args.max-episode-steps 100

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

## 数据与时序

- 状态和动作严格使用 58 维：左 TCP 9 + 右 TCP 9 + 左手 20 + 右手 20，
  按 `action_layout` 与对应数据集的 `action` 字段名逐一对应。
  采集时 86 维 state 末尾的 28 维机械臂关节位置／速度不传给模型
  （训练侧由 `TruncateState(58)` 丢弃）。
- 与 `bi_flexiv_rizon4_rt` 一致，每步直接调用 `TianjiArmWuji.get_observation()` 读取实测 state：
  TCP 为天机关节反馈经 FK 得到的位姿，手指 40 维为 Wuji 反馈线程缓存的最新关节状态帧，
  而不是上一次发送的命令。需要 lerobot-xensehand ≥ `fa4445c`（fix(wuji): separate measured feedback
  from command state），更早的版本手指返回的是 500 Hz 插值命令。
- 积木每只手顺序为 index、middle、pinky、ring、thumb；盖章顺序为
  thumb、index、middle、ring、pinky。每指四关节，
  使用驱动具名字段；底层 SDK 的设备关节顺序由 Wuji 驱动处理。
- 图像为三路（head、left_wrist、right_wrist）uint8 RGB，等比例补边至 224×224，发送 CHW。
- 服务端完成归一化、离散状态 token 化、delta 到 absolute 的恢复及 padding 裁剪
  （`use_delta_cartesian_actions: true`，TCP 18 维与手指 40 维均相对当前 state 做 delta）；
  上位机直接发送返回的绝对目标，不做额外 delta 累加或手指 0–1 裁剪。
- 每次换块先调用天机 `cancel()`，让机械臂保持最后命令、结束流式控制，
  双手由自身 worker 保持最后目标，然后读取新观测并等待推理。
  请求默认超时 10 秒；超时关闭连接并结束本次运行，不尝试使用迟到响应。
  不放宽驱动 0.5 秒命令 watchdog，不在推理等待期间重发旧轨迹。
- 执行频率默认 30 Hz（与数据集 FPS 一致），每次执行 1–50 步，可用 `--args.action-horizon` 调整。
  推理期间存在停顿，没有 RTC、预取或动作块融合；观测慢时也不会追赶式突发下发。
- `logs/bi_tianji_wuji.log` 追加记录配置、维度顺序、server metadata、
  推理耗时及每一步完整 58 维状态／动作；可用 `--args.log-file` 分开保存每次实验。

首版不包含 LeRobot 数据录制、Pico/Manus 接管或视频订阅。
