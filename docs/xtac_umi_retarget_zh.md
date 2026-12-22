# Xense XTac-UMI 位姿重定向到机器人

[UMI 数据回放](xtac_umi_replay_zh.md)

本文沿 Xense 的 [XTac-UMI 双臂示例][example]，用一条拾放录制说明如何把手持夹爪的位姿转换为双 Flexiv Rizon4 RT 的绝对 TCP 目标。源码以 [0176cd4][commit] 为准。

- [整段对齐](#21-整段对齐使用-rebase)从录制首帧和机器人复位位姿出发，计算每一帧的机器人目标。
- [分段对齐](#22-分段对齐使用-chunk_relative)按段表达夹爪的局部运动，支持实测和计划锚点。
- [不同采集者的差异](#23-不同身高臂长和肩宽的操作者如何抓到同一个物体)讨论身高、体型、体重、起手姿态及物体标定。第 2.3.5 节给出跨采集者验证方法。当前离线结果只验证几何关系和程序行为。

复算下文的数值时，先打开[回放指南的离线示例](xtac_umi_replay_zh.md#1-先在无硬件环境预览一条轨迹)。其中的 Python 片段提供 `episode`、`home` 和保存的轨迹，使用模拟环境，无需连接机器人。

## 1. 读懂原始数据

本文只讨论同时记录双手 TCP、夹爪开度和头显位姿的 XTac-UMI 录制。先在 `meta/info.json` 中核对 `observation.state` 和 `action` 的字段顺序，两者都应按下表排列。

| Python 切片或下标 | 内容 | 单位和约定 |
|---|---|---|
| `0:9`、`10:19` | 左、右 TCP | 前 3 项为米，后 6 项为旋转矩阵前两列 |
| `9`、`19` | 左、右夹爪开度 | 绝对值，0 闭合，1 张开 |
| `20:` | 头显位姿 | `head.x/y/z` 和 `head.r1…r6`，离线转换可用首帧朝向校正 yaw |

[load_episode()][loader] 从本地 `meta/info.json` 读取 fps，在 `data/**/*.parquet` 中按 `episode_index` 筛选，按 `frame_index` 排序。直接回放只取每帧的 `state[:20]` 和 `action[:20]`，即双手 TCP 与夹爪开度，不使用头显位姿。

`[左 TCP, 左夹爪, 右 TCP, 右夹爪]` 是该示例的固定顺序。普通 `examples/bi_flexiv_rizon4_rt` 把两个 TCP 放在前面，不能直接交换使用。数据已记录 TCP 时，不要再叠加 tracker 到 TCP 的偏移。

[pose9_to_matrix()][pose] 把 `[x,y,z,r1,…,r6]` 转成 4×4 刚体变换。先归一化第一列，再将第二列正交化、归一化，第三列取叉积。不要把 6D 旋转当作欧拉角或按两行展开。

**时间对应关系。** 对这里的录制，`state[t]` 是当前位姿，`action[t]` 是下一帧目标。检查同一 episode 内 `action[:-1]` 与 `state[1:]` 是否一致。首帧状态用于定锚，第一条命令向 `action[0]` 前进。慢放时第一条命令位于这一步的插值路径上。若要重建实测轨迹，应读取 `observation.state`。

## 2. 如何把 UMI 位姿重定向到机器人

### 2.1 整段对齐，使用 rebase

**机器人从自己的复位姿态出发，复现 UMI 夹爪相对录制首帧的运动。** 假设录制时夹爪从桌面抬起 5 cm，机械臂就从自己的起点向上抬 5 cm。录制时头显离桌面有多高，不会直接决定机械臂的目标高度。

Xense 对每只手分别计算下面两个量。第一行决定 TCP 原点要移到哪里，第二行决定夹爪的三根轴要朝哪里。

```python
p_target = ph + Q @ (p - p0)
R_target = Q @ R @ R0.T @ Q.T @ Rh
```

#### 2.1.1 先分清世界系、工具系和起点

下面以左手为例。把世界系理解为固定在工作台旁的三根坐标轴，把工具系理解为跟着夹爪一起移动和旋转的三根轴。录制现场和机器人各有自己的世界系。两边的竖直轴都向上，水平方向可以相差一个角度。双臂共用一个 Q 的前提是两臂世界系的轴平行，原点可以不同。

| 符号 | 从哪里读 | 它回答的问题 |
|---|---|---|
| `p0, R0` | `episode.states[0, 0:9]` | 录制开始时，左夹爪在哪里、朝哪里？ |
| `p, R` | `episode.actions[k, 0:9]` | 第 k 条动作希望左夹爪到哪里、朝哪里？ |
| `ph, Rh` | `home[0:9]` | 机器人复位后，左臂 TCP 实际在哪里、朝哪里？ |
| `Q` | 两个世界系之间的水平朝向差 | 录制世界系里的一个方向，在机器人世界系中如何表示？ |

右手将切片换成 `10:19`。每条 episode 只确定一次两手各自的起点和公共 Q。后续每个目标都相对同一首帧计算，上一条命令的执行误差不会参与下一个目标的计算。直接回放的 `home` 来自复位后的观测，离线转换的 `home` 来自命令行输入的 TCP 位姿。

下面用列向量写公式。`p` 是以米为单位的三维位置，`R` 是 3×3 旋转矩阵，三列分别是夹爪局部 +X、+Y、+Z 在世界系中的方向。`R @ v` 将工具系方向 v 表达到世界系，逆向操作为 `R.T @ v`，因为正交旋转矩阵的转置等于其逆。

##### 从原始 action 取出 p 和 R

**每条动作都有自己的 p 和 R，整段回放共用一个 Q。** 以 [Xense 拾放录制][pick] 为例，在原始 Parquet 中选择 `episode_index == 4`、`frame_index == 499` 的行。读取该行的 `action`，得到已经在录制参考系中表达的绝对目标。这里的“绝对”表示相对于录制参考系的原点与坐标轴，仍要经过重定向才能交给机器人。

这条数据的 `action[499]` 对应 `state[500]`。如果已经读了 `action`，就无需再把下标加一。要复现采样时刻 499 的实际位姿，则用 `state[499]`。两者都不能直接当作相对位移。

[load_episode()][loader] 已处理按 episode 筛选和按帧排序。以下片段可接在[离线示例](xtac_umi_replay_zh.md#1-先在无硬件环境预览一条轨迹)的 `episode = ur.load_episode(root, 4)` 后面运行。

```python
k = 499
left = episode.actions[k, :9]         # 同一行 action 的前九项
right = episode.actions[k, 10:19]
T = gf.pose9_to_matrix(left)
p = T[:3, 3]                         # 等于 left[:3]，单位 m
R = T[:3, :3]                        # 左手目标旋转矩阵
np.testing.assert_allclose(left, episode.states[k + 1, :9], atol=1e-6)
```

实际读出的左手数据按每组三个数拆开如下。开度在另一个字段 `episode.actions[k, 9]` 中。

```text
left[0:3]   p = [ 0.303572,  0.181356, -0.365332]   TCP 原点，单位 m
left[3:6]   a = [ 0.463395, -0.480947, -0.744281]   工具 +X 的方向
left[6:9]   b = [-0.842935, -0.498328, -0.202804]   工具 +Y 的方向
```

[pose9_to_matrix()][pose] 用 Gram–Schmidt 正交化修正微小数值误差。先把 a 归一化，再从 b 中去掉沿 x 的投影，最后按右手定则求 z。下面展示对有效输入的计算，实际调用库函数还能检查零向量和共线输入。

```python
a, b = left[3:6], left[6:9]
x = a / np.linalg.norm(a)
y = b - np.dot(x, b) * x
y = y / np.linalg.norm(y)
z = np.cross(x, y)
R_manual = np.column_stack((x, y, z))
np.testing.assert_allclose(R_manual, R, atol=1e-12)
```

```text
      工具 +X     工具 +Y     工具 +Z
R = [  0.463395   -0.842935   -0.273358 ]
    [ -0.480947   -0.498328    0.721359 ]
    [ -0.744281   -0.202804   -0.636330 ]
```

按列读这个矩阵。例如第一列表示沿夹爪自身 +X 前进 1 cm，在录制世界系里的位移约为 `[4.634, -4.809, -7.443]` mm。用同一套解码方法处理 `episode.states[0, :9]` 即可取得 p0 和 R0。

#### 2.1.2 平移为什么先减、再旋转、最后加

1. **减掉录制起点。** `d_umi = p - p0` 表示夹爪从开录到目标时刻移动了多少。即使整条录制的世界原点偏了 1 m，只要这个偏移全程不变，做差后就会抵消。
2. **把位移方向转到机器人世界系。** `d_robot = Q @ d_umi`。Q 只绕竖直轴旋转，保持位移长度和高度变化。这里没有按臂长缩放，也不需要乘机器人初始朝向 Rh。
3. **从机器人自己的起点出发。** `p_target = ph + d_robot`。因此机器人沿经过对齐的世界方向移动。即使此时夹爪斜向下，世界系向上 5 cm 仍然是向上 5 cm。

例如，录制世界的 +X 对应机器人世界的 +Y，即 `Q = Rz(+90°)`。以下数值使用米。

```text
p0             = [0.30, 0.20, -0.40]
p              = [0.35, 0.20, -0.38]
p - p0         = [0.05, 0.00,  0.02]   沿录制 +X 移动 5 cm，向上 2 cm
Q @ (p - p0)   = [0.00, 0.05,  0.02]   沿机器人 +Y 移动 5 cm，向上 2 cm
ph             = [0.60, 0.10,  0.45]
p_target       = [0.60, 0.15,  0.47]
```

#### 2.1.3 旋转为什么是 R @ R0.T

设夹爪上画了一根箭头，它在夹爪自身坐标里始终是同一个向量 u。录制首帧从世界系看，箭头方向为 `v0 = R0 @ u`。目标时刻的方向为 `v = R @ u`。消去 u 就能得到从首帧方向到目标方向的旋转。

```text
v0 = R0 @ u
u  = R0.T @ v0
v  = R @ R0.T @ v0
```

因此 `D_umi = R @ R0.T`，它满足 `D_umi @ R0 = R`。这是用**录制世界轴**表达的转动。反过来写成 `R0.T @ R` 得到的是用**首帧工具轴**表达的转动，满足 `R0 @ (R0.T @ R) = R`。二者分别作用在左侧和右侧，通常不能互换。

例如夹爪首帧已绕世界 Z 转了 90°，此时工具 +X 正对世界 +Y。接下来若绕工具 +X 转 30°，从世界系看就是绕 +Y 转 30°。这个例子说明同一个动作，在两个坐标系里写出来的旋转轴可以不同。

#### 2.1.4 为什么 Q 和 Q.T 要成对出现，为什么最后乘 Rh

令 `v_robot` 为机器人世界系里任意一根方向向量。想让它经历 UMI 录下的转动，可以沿着公式**从右往左**看。

```text
v_robot
   ↓  Q.T                    把这根方向向量写回录制世界系
v_umi
   ↓  D_umi = R @ R0.T       在录制世界系里执行相对转动
v_umi_after
   ↓  Q                      把转完的方向写回机器人世界系
v_robot_after
```

将这三步合并，得到 `D_robot = Q @ D_umi @ Q.T`。这叫旋转的换基。若 UMI 绕世界轴 a 转了 α，机器人就绕世界轴 `Q @ a` 转同样的 α。Q 改变转轴的表达，转角保持不变。

现在把上面的向量分别换成机器人初始 TCP 的三根坐标轴。它们正好是 Rh 的三列。一次矩阵乘法就能同时更新三根轴。

```python
D_umi = R @ R0.T
D_robot = Q @ D_umi @ Q.T
R_target = D_robot @ Rh
```

这里右端的 Rh 保留了机器人自己的初始工具朝向。若漏掉 `Q.T`，即使 UMI 完全没转，公式也会得到 `Q @ Rh`，机器人凭空多转了一个 yaw。若漏掉 Rh，首帧输出就会变成单位阵，丢失复位时的真实朝向。

**接着上面的数值例子。** 令 `Q = Rz(+90°)`，录制夹爪绕录制世界 +X 转 30°。Q 把 +X 变成 +Y，所以机器人应绕机器人世界 +Y 转 30°。假设复位时机器人 TCP 的 +Z 轴朝世界 −X，下面可以直接算出旋转后的指尖方向。

```text
D_robot = Ry(+30°) = [ 0.8660   0   0.5000 ]
                     [ 0        1   0      ]
                     [-0.5000   0   0.8660 ]

复位时指尖方向   Rh[:, 2]        = [-1,       0, 0  ]
目标指尖方向     D_robot @ Rh[:, 2] = [-0.8660, 0, 0.5]
```

新方向的竖直分量为 0.5，说明指尖从水平向上抬了 30°。这描述夹爪**朝向**的变化。TCP 原点仍在前面算出的 `[0.60, 0.15, 0.47]`，绕 TCP 原点转动不会让它绕世界原点公转。

#### 2.1.5 对照 Xense 源码

[rebase_poses()][formula] 处理一批位姿。下面保留原变量名。`anchor` 是录制首帧的 4×4 变换，`home` 是机器人起始变换，`matrices` 是待转换的一批位姿。

```python
rz = rot_z(-yaw)
out[..., :3, 3] = home[:3, 3] + (matrices[..., :3, 3] - anchor[:3, 3]) @ rz.T
delta = rz @ matrices[..., :3, :3] @ anchor[:3, :3].T @ rz.T
out[..., :3, :3] = delta @ home[:3, :3]
```

代码里的 `rz` 就是 Q。位置数组每行放一个点，因此右乘 `rz.T`，对应数学公式的 `(Q @ d).T = d.T @ Q.T`。旋转那一行的 `rz.T` 来自上面推导的换基。两处转置出现的原因不同。

[rebase_vectors()][formula] 对两手分别调用上述函数，夹爪开度直接复制。例如两只夹爪开录时相距 30 cm，机器人复位后两只夹爪相距 40 cm。两只手同时向前平移 5 cm 后，机器人双爪仍相距 40 cm。双手共同搬运物体时，应先把两臂的目标变换到同一参考系，再核对 `inv(T_left) @ T_right`。不能直接相减两个不同基座坐标系下的位置。

#### 2.1.6 Q 到底怎么求


| 路径 | Q 如何得到 |
|---|---|
| [离线数据集转换][offlineyaw] | 默认取首帧头显 X 轴的水平航向 h，使用 `Q = Rz(-h)`。加上 `--no-yaw-from-head` 后，Q 为单位阵 |
| [直接回放][yaw] | 分别计算左右手首帧 UMI +X 到机械臂 TCP +Z 的水平航向差，取圆周均值 θ，使用 `Q = Rz(θ)`。手动 `--args.yaw-deg` 指定的是 θ，单位为度 |

[rebase_poses()][formula] 内部使用 `rot_z(-yaw)`，因此 [build_plan()][plan] 会传入 `-θ`，内部角度单位为弧度。调用这两层函数时避免重复取反。两种路径的默认 Q 可能不同。

##### 从两只夹爪的初始指向估计 Q

**只看某个目标的 p 和 R 无法确定 Q。** 自动回放假设录制开始时，操作者左右手的指尖朝向分别与机器人复位时左右夹爪的朝向对应。由于两边都以重力方向为竖直轴，只需估计水平面里的一个转角 θ。若操作者开录时把两只手一起偏转了同样的角度，左右估计可以很一致，但 Q 仍会带偏。需要用已知方向的动作或工位标定独立核对。

**第一步，找同一个物理方向。** 在 Xense 的这组安装下，沿夹爪指向指尖的方向，在 UMI 中是工具 +X，在 Flexiv 中是工具 +Z。于是取录制首帧 R0 的第一列和机器人初始 Rh 的第三列。这里用的是 `states[0]`，不使用正在回放的 `actions[k]`。实机的 `home` 通过 [复位后读取状态][runhome] 得到，[离线示例](xtac_umi_replay_zh.md#1-先在无硬件环境预览一条轨迹)用已知起点模拟这个读数。

**第二步，投影到水平面。** 给定方向 `[x, y, z]`，从世界 +X 轴朝 +Y 轴量得的航向角是 `atan2(y, x)`。Z 分量影响仰角，不参与水平航向计算。将机器人指尖航向减去对应 UMI 指尖航向，得到要给录制方向加多少角度。下面用左手数据计算。

```text
录制指尖 R0[:, 0] = [0.740066, -0.462128, -0.488610]
机器人   Rh[:, 2] = [0.682160, -0.648904, -0.337020]

αL = atan2(-0.462128, 0.740066) ≈ -31.982°
βL = atan2(-0.648904, 0.682160) ≈ -43.569°
θL = wrap(βL - αL)             ≈ -11.586°   用未舍入数据计算
```

**第三步，合并两只手的结果。** [estimate_yaw()][heading] 将每个角差折回到 `[-π, π)`，再取两角之间较短圆弧的中点。这样 +179° 和 −179° 的中点在 ±180° 附近。以下是 episode 4 的实算结果。

| 手 | UMI 首帧航向 α | Flexiv 复位航向 β | 需要旋转的角度 β − α |
|---|---:|---:|---:|
| 左 | −31.9823° | −43.5688° | −11.5864° |
| 右 | +59.2605° | +43.6154° | −15.6451° |

**第四步，构造矩阵。** 得到公共角 θ = −13.61575°，约 −0.23764 rad。从 +Z 往下看，录制水平向量需要顺时针旋转约 13.6°。两只手共用这个角度，各自保留独立的机器人起始朝向。

```text
    [ cos θ  -sin θ   0 ]     [  0.971896   0.235409   0 ]
Q = [ sin θ   cos θ   0 ]  ≈  [ -0.235409   0.971896   0 ]
    [   0       0     1 ]     [  0          0          1 ]
```

直接看 Q 的第一列就能检查符号。如果 UMI 沿录制 +X 移动 10 cm，机器人应沿自己的 X 移动 +9.719 cm、沿 Y 移动 −2.354 cm，高度保持不变。Q 只负责世界方向的对应关系。初始位置差由 p0 和 ph 处理，局部工具轴的定义见第 2.2 节的 C。

以下代码可接在[离线示例](xtac_umi_replay_zh.md#1-先在无硬件环境预览一条轨迹)构造 `home` 之后，用两个方向向量手算一次，再与 Xense 函数对照。

```python
def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

angles = []
for tcp in (slice(0, 9), slice(10, 19)):
    u = gf.pose9_to_matrix(episode.states[0, tcp])[:3, 0]
    f = gf.pose9_to_matrix(home[tcp])[:3, 2]
    alpha = np.arctan2(u[1], u[0])
    beta = np.arctan2(f[1], f[0])
    angles.append(wrap(beta - alpha))

theta_l, theta_r = angles
theta = wrap(theta_l + wrap(theta_r - theta_l) / 2)
Q = rb.rot_z(theta)
estimate = ur.estimate_yaw(episode.states[0], home)
np.testing.assert_allclose([theta_l, theta_r, theta],
                           [estimate.left, estimate.right, estimate.mean])
print(np.degrees(theta), Q)
```

`estimate_yaw()` 返回估计值，回放器在 [`_preview_rebase()`][yaw] 中另行检查两手分歧和指尖仰角。若已知坐标系的对齐角，可用 `--args.yaw-deg` 指定录制到机器人的有符号角度。手动输入会跳过自动航向检查。这里的角度只适用于本条录制与示例起点。

##### 为什么离线数据集转换可能算出另一个 Q

离线脚本从原始 `observation.state` 读取头显首帧朝向，取头显 +X 在水平面的航向 h，再用 `Rz(-h)` 把人开录时的前方对到机器人 +X。这条样本的头显 +X 约为 `[0.844151, 0, -0.536106]`，所以 h 约为 0，离线 Q 约为单位阵。直接回放用两手与工位的指尖朝向估出了 −13.616°。两种算法用的参考方向不同，复算时先确认调用的是哪条路径。

#### 2.1.7 用真实拾放数据复算一次

取 [Xense 拾放录制][pick]，episode 编号 4，左手第 500 条动作 `actions[499]`。机器人起点采用 forward-04 配置示例，以下目标由离线计算得到。为便于阅读，位置统一换算成毫米。

左右手估计出的 yaw 分别为 −11.586° 和 −15.645°，相差 4.059°。自动回放取中点 −13.616°。下表使用未舍入数据计算，最后保留三位小数。

| 量 | X (mm) | Y (mm) | Z (mm) |
|---|---:|---:|---:|
| 录制首帧 p0 | 276.751 | 310.753 | −417.788 |
| 录制动作 p | 303.572 | 181.356 | −365.332 |
| 录制位移 p − p0 | +26.820 | −129.397 | +52.455 |
| 旋转后的位移 Q @ (p − p0) | −4.395 | −132.074 | +52.455 |
| 示例机器人起点 ph | 1091.146 | 22.578 | −217.388 |
| 机器人目标 p_target | 1086.751 | −109.497 | −164.933 |

为什么 X 从正变负？将 `Rz(θ)` 第一行展开，有 `dx_robot = cos(θ)·dx_umi − sin(θ)·dy_umi`。代入数据，`0.971896 × 26.820 + 0.235409 × (−129.397) ≈ −4.395 mm`。向负 Y 移动的分量投影到机器人 X 轴后，抵消了原来向正 X 的位移。Z 保持 +52.455 mm。

这一帧相对首帧的转角在两个世界系里均为 43.000°，左夹爪目标开度均为 0.990116。可用 `arccos(clip((trace(D) - 1) / 2, -1, 1))` 从相对旋转 D 求出转角，结果为弧度。

[离线示例](xtac_umi_replay_zh.md#1-先在无硬件环境预览一条轨迹)使用四分之一速，每个源动作对应 4 个控制步，第一条动作终点在 `plan[3]`，第 500 条在 `plan[1999]`。在该示例的 Python 代码块末尾、结束标记 `PY` 之前添加下列代码，即可用公式独立计算这一帧并与保存的计划比对。

```python
start = gf.pose9_to_matrix(episode.states[0, :9])
goal = gf.pose9_to_matrix(episode.actions[499, :9])
reset = gf.pose9_to_matrix(home[:9])
theta = ur.estimate_yaw(episode.states[0], home).mean
Q = rb.rot_z(theta)
p_target = reset[:3, 3] + Q @ (goal[:3, 3] - start[:3, 3])
D_umi = goal[:3, :3] @ start[:3, :3].T
R_target = Q @ D_umi @ Q.T @ reset[:3, :3]

with np.load("replay_logs/offline_ep4_rebase.npz") as log:
    saved = gf.pose9_to_matrix(log["plan"][1999, :9])
np.testing.assert_allclose(saved[:3, 3], p_target, atol=1e-9, rtol=0)
np.testing.assert_allclose(saved[:3, :3], R_target, atol=1e-9, rtol=0)
print("yaw (deg)", np.degrees(theta), "target (mm)", p_target * 1000)
```

#### 2.1.8 三个快速自检

| 输入 | 应得到的结果 |
|---|---|
| 把录制首帧本身代入 | `p_target = ph` 且 `R_target = Rh`。实际回放的首条命令已经开始向 `action[0]` 移动 |
| 只平移夹爪，保持 `R = R0` | 位置按 Q 对齐，机器人朝向始终为 Rh |
| 只绕 TCP 原点转动，保持 `p = p0` | TCP 原点保持 ph，转轴按 Q 转换，转角不变 |

这些关系假定录制和机器人使用等效的工具参考点。如果录制记录的是指尖中点，而驱动控制的是法兰中心，夹爪旋转时两个点的轨迹会不同。要先用标定的法兰到工具变换统一参考点，单靠调整 yaw 无法消除这种偏差。

#### 2.1.9 离线转换整套数据

如果只想回放，直接按[回放指南](xtac_umi_replay_zh.md)操作。要生成用于训练的 20D 数据集，在本地 LeRobot 缓存中准备完整源数据，再运行以下命令。数值取自 [forward-04 训练配置][config]，只用于复现该配置。换工位时应读取实际起始关节位置对应的两侧 `tcp_pose`，顺序为 `x y z qw qx qy qz`，不能填七个关节角。

```bash
python -m examples.xtac_umi_bi_flexiv_rizon4_rt.rebase_umi_dataset \
  --src-repo-id Xense/xtac-umi-g1-pick-place-new-261211 \
  --dst-repo-id Xense/xtac-umi-g1-pick-place-new-261211-fwd04 \
  --left-home 1.0911461115 0.0225778054 -0.2173879445 \
    0.1771182418 -0.3903220892 0.7184417844 -0.5478312969 \
  --right-home 1.0911401510 -0.0226341113 -0.2174329311 \
    0.1767985225 0.3901600540 0.7184878588 0.5479896069 \
  --no-yaw-from-head
```

转换器逐条重定向 state 和 action，裁成 20D，重建统计，记录 `meta/rebase.json`。检查其中的 `dropped_episodes` 和 `episode_renumbering`。回放命令始终指向**原始**数据集，避免二次转换。分段模式会拒绝存在 `meta/rebase.json` 的目录。

### 2.2 分段对齐，使用 chunk_relative

适合需要复现夹爪局部运动的场景。每只手在每段只选一个录制参考帧。以第 2 段为例，`s=50`，第 50 至 99 个动作都相对 `state[50]` 编码。

```python
# T 和 H 都是 4×4 位姿，单手计算。C 将 UMI 工具坐标变换到 Flexiv TCP 坐标。
delta = np.linalg.inv(T_state_s) @ T_action_s_plus_k
target = H @ C @ delta @ np.linalg.inv(C)
```

[encode_chunk() 和 decode_chunk()][codec] 已实现双手版本。编码保留夹爪绝对开度，解码后得到机器人绝对位姿。每个目标都应用于同一 H，不能在段内再次逐帧累乘。分段模式不接收 `--args.yaw-deg`。

```python
from examples.xtac_umi_bi_flexiv_rizon4_rt import replay_trajectory as rt

relative = rt.encode_chunk(episode.states[s], episode.actions[s:s + 50])
targets = rt.decode_chunk(robot_anchor_20d, relative)  # [L, 20]
```

[坐标轴定义][pose] 为 UMI 的 +X、+Y、+Z 分别对应 Flexiv TCP 的 +Z、+X、+Y，左右手共用同一个矩阵，导出时已包含左手翻转。

```text
C = [0 1 0 0]
    [0 0 1 0]
    [1 0 0 0]
    [0 0 0 1]
```

这里假定两套工具 TCP 原点重合。若有偏移，必须标定含平移的工具变换，使用完整刚体逆，不能沿用纯旋转的转置。此矩阵只针对 `mirrored-v1` 与 [forward-04][recipe] 的配对，左臂 `Rizon4-063774`，右臂 `Rizon4R-062090`。[CLI 检查][checks] 核对配方序列号和重定向标记，无法证明实物安装方向、工具原点或原始数据轴约定正确。

| [锚点模式][loop] | 每段的 H | 对跟踪误差的处理 |
|---|---|---|
| `measured`，默认 | 本段开始时的实测 TCP | 后续目标跟随实际起点，段间误差可能累积 |
| `planned`，0176cd4 新增 | 首段用复位 TCP，后续用上一段计划终点 | 保持预览轨迹，实测偏差仍会触发停止 |

例如上段末端实际比目标沿世界 X 多走 5 mm，方向相同。下一段 `measured` 目标随之平移 5 mm，`planned` 目标不变。两者在预览中都沿用计划终点，因此仅凭预览看不到跟踪误差。

### 2.3 不同身高、臂长和肩宽的操作者，如何抓到同一个物体

#### 如何处理采集者的身高、体型和体重差异

**现有方案还没有通过跨采集者的抓取验证。** 如果每个人都能稳定使用带方向的定位座，先用现有 rebase 复现任务。起点因人而异时，建议用标定后的物体或工装对齐接触目标。两种方法都要检查操作者实际如何接近、接触和移动物体。

| 差异 | 现场应观察什么 | 如何处理 |
|---|---|---|
| 身高、坐姿、头显佩戴位置 | 头显与工装的相对位姿、双手离桌高度、相机能否看见抓取区 | 可以调整人的站位或座椅。用工装复核高度和朝向。移动桌面、定位座或相机后，重新测量发生变化的变换 |
| 臂长、肩宽、躯干轮廓及活动范围 | 人能否同时到达左右起点、近端和远端目标，是否需要侧身、换握或遮挡相机 | 先试走完整任务。若同一定位座迫使部分人改变动作，就允许不同起点，记录工装或物体位置，按任务阶段重定向 |
| 手型、握法、腕部习惯 | 起手时两只工具的朝向、夹爪开度、换握和接触时机 | 用带方向的定位座或标记独立核对两只工具。检查手持工具和机器人实际接触点、开度映射，必要时重新标定 |
| 采集者体重 | 轨迹本身无法区分体重、站距、设备安装或个人习惯。直接记录站距、前倾、可达范围、遮挡、跟踪中断和需要调整的次数 | 不按体重、BMI 或身高比缩放轨迹，不由体重推算夹紧力或机器人负载。如果想研究体重的独立影响，需要另行设计有知情同意的对照研究 |

采集者的体重、被抓物体的质量、工具施加的接触力是三个不同的量。若任务依赖夹持力或接触力，另用经标定的力或触觉信号与物体滑移记录验证。仅靠 TCP 和归一化开度无法验证力是否一致。

#### Xense 原来怎样处理操作者差异

**采集端明确考虑过身高。** 背包版 [开录初始位姿检查][startbox] 说明，允许范围根据实测姿势放宽，以容纳不同身高和操作习惯。[2026 年 10 月的文档变更][boundschange] 记录了头戴模式的双手 TCP 高度范围从头显下方 38–65 cm 放宽到 30–70 cm。设备检查双手是否连续约 3 帧处在允许区域内，录制开始后不再限制。这个判据以头显为参考，不能保证手离桌面的距离一致。这里依据设备文档和数据集元数据，未核查背包固件内部实现。

**离线转换器曾专门处理起手高度差。** 早期 [`98034c6` 的源码注释][sessionwhy] 记载，当时同一 Unity 会话内桌面接触高度的重复性约为 4 mm。作者指出逐条归零会抹去相对场景的真实起点差异。因此 [当时的实现][sessioncode] 为每只手计算会话内的平均起始位姿，供同一会话的所有录制共用。这里的 4 mm 是原作者对当时数据的观察，不能当作机器人回放精度。

后来背包导出改为[每条录制单独设原点][exportorigin]。[过渡版本][transition] 同时支持两种方式。随后 [`fd10221`][newanchor] 移除了共享会话锚点，原因是不同录制已不能假定共用同一参考系。这个变化发生在离线数据集转换器中。[真机直接回放初版][originalreplay] 就使用每条录制自己的首帧。

用两个版本的原始 `rebase_umi_dataset.py` 做了合成数据对照。每组两条轨迹，朝向相同，机器人起点相同，旧版判为同一会话。表中是两条输出的终点高度差的绝对值，未测真实桌面误差。

| 第二条录制相对第一条的变化 | 旧版共享会话锚点 | 新版逐条首帧锚点 |
|---|---:|---:|
| 同一坐标系，起手高 10 cm，最后触碰同一个点 | 0 cm | 10 cm |
| 同一物理运动，坐标原点变化让全程 Z 读数增加 10 cm | 10 cm | 0 cm |

由此可见，先要确认差异来自手的真实起点还是参考系重置。没有共同的桌面或物体参考时，仅凭起手高度无法区分两者。下文的定位座与物体坐标系是建议的改进方案，当前回放器没有按身高、臂长或肩宽自动校正抓取点的功能。

#### 2.3.1 为什么身高差有时消失，有时反而造成误差

先只看竖直方向。Q 绕 Z 轴旋转，改变 yaw 无法修正高度。

```text
机器人目标高度 = 机器人起始高度 + 录制目标高度 − 录制起始高度
```

假设 A、B 都要抓桌上的同一个杯子，B 的头显比 A 高 15 cm。下表刻意使用**相对于桌面**的高度来比较真实动作，机器人 TCP 从桌面上方 30 cm 出发。

| 情况 | 录制起手高度 | 录制抓取高度 | 下移距离 | 机器人目标高度 |
|---|---:|---:|---:|---:|
| A 从定位架起手 | 30 cm | 5 cm | 25 cm | 5 cm |
| B 从同一定位架起手 | 30 cm | 5 cm | 25 cm | 5 cm |
| B 按自己的舒适姿势起手 | 40 cm | 5 cm | 35 cm | −5 cm |

第二行中，B 的头显更高，两次读数在头显参考系里都会减去额外的 15 cm，相减时完全抵消。第三行中，B 的手确实多下降了 10 cm。机器人照搬这个下降量，目标就低于桌面 5 cm。这个例子说明即使没有跟踪跳变、位移也小于 0.6 m，轨迹仍可能穿过桌面。

更一般地，若两次演示使用相同的 Q 和机器人起点，把操作者 B 相对 A 的手部位置差记为 `b(t)`，则两次回放的目标位置差为

```text
两次机器人目标的差 = Q @ (b(t) - b(0))
```

- 身高或站位只让整条轨迹平移同一常量时，差为零。
- 手臂更长，开录时手更靠前，但到抓取时两人接触同一个点，起手差会以相反方向出现在机器人目标中。
- 肩宽不同，左右手的起点偏移可能相反。两手中点即使完全重合，闭合时两爪的相对位置仍可能出错。
- 腕部姿势也会改变 R0 和自动估计的 Q。若 Q 也发生变化，以上公式还要加上方向误差。沿水平方向移动 40 cm，航向偏差 10° 就会产生约 `2 × 40 × sin(5°) = 6.97 cm` 的终点偏差。两手同时偏转时，左右 yaw 分歧检查可能仍然通过。

`chunk_relative` 同样没有桌面和物体坐标。每段重新取锚点可以改变后续目标和跟踪误差的关系，无法恢复未知的接触点高度或抓取间距。

#### 2.3.2 对现有录制做了哪些验证

两份数据的状态字段没有操作者身高、体重、臂长、肩宽或可用于配对实验的操作者标签。407 条录制不能当成 407 个人，会话编号也不能替代人员编号。以下是包含所有首帧的描述性统计，混合了不同任务、会话和设备条件。每格依次列出第 10、50、90 百分位，单位 mm。

| 数据集 | 双手中点 Z，录制参考系 | 双手中点 X，录制参考系 | 两个 TCP 原点的三维距离 |
|---|---:|---:|---:|
| 拾放，100 条 | −419.7 / −408.9 / −399.2 | 302.0 / 316.9 / 340.8 | 434.1 / 439.4 / 447.6 |
| 翻转，307 条 | −613.7 / −475.3 / −408.0 | 242.2 / 289.1 / 359.5 | 319.3 / 421.6 / 568.2 |

`meta/xumi_collection_devices.json` 中有 `initial_pose_bounds` 和每条的 `initial_pose_check`。例如拾放数据的头戴模式允许 Z 在 −0.7 到 −0.3 m 之间。这个检查能发现明显异常，范围内仍有很多不同起点。Z 表示相对录制原点的高度，不能直接解释成离桌面的高度。手间距也不能直接解释成肩宽。

为了分离不同因素，取拾放 episode 4 作为基线，保持所有旋转和机器人起点不变。除第一行外，人工添加的起始偏移平滑衰减到第 500 个动作时为零，使该时刻的录制目标完全相同。调用 Xense [build_plan()][plan] 对照原始计划。

| 人工改变的输入 | 第 500 个动作的机器人目标相对基线变化 |
|---|---|
| 两手整条轨迹的 Z 均减 150 mm | 两手整段计划不变 |
| 两手只在起始时高 100 mm | 目标均低 100 mm |
| 两手只在起始时沿录制 +X 多伸 80 mm | 目标均偏移约 [−77.8, +18.8, 0] mm |
| 左手起点沿 +Y 外移 40 mm，右手沿 −Y 外移 40 mm | 两手中点不变，左右相对位置向量的变化量为 80 mm |

最后一行的 80 mm 是两个相对向量之差的模，实际间距变化还取决于原来的方向。第 500 个动作左右开度约为 0.990 和 1.000，仅作为数值比较点，没有证据表明此刻发生了接触。这些是基于真实轨迹的人工扰动实验，未做真人分组或真机接触测试。

##### 通过开录检查后，首帧仍可能不适合定锚

拾放数据 100 条全部通过开录位置检查，其中 10 条的首帧左手 `observation.tracker_confidence` 为 0。这 10 条首次出现双手数值均大于 0 的帧号在 369 至 580 之间。按 30 Hz 计算，若直接从该帧开始，就会跳过约 12.3 至 19.3 秒。数值 0 的含义需按设备版本核实，不能仅凭该值断言跟踪丢失。用同步视频确认仍在起手静止阶段后才可选取新的起点，否则隔离该条录制或重采。

##### 双手朝向一起偏，航向分歧检查仍会通过

用 Xense 回放器、模拟起点和四分之一速，给双手初始腕姿同时绕录制世界 Z 轴增加 10°，在录制时间的首秒内平滑恢复。TCP 位置全程不变，录制时间 1 秒起每个输入动作都与原录制逐项相同。从此时起，在每个录制动作对应的计划终点，分别计算两手相对原计划的位置偏差。每条录制只取其中最大的偏差。下表给出各任务内这些峰值的中位数与 P95，单位 mm。

| 任务 | 总条数 | 开录复查未通过或任一帧置信度为 0 | 原计划被拒 | 参与比较 | 中位数 | P95 |
|---|---:|---:|---:|---:|---:|---:|
| 拾放 | 100 | 28 | 0 | 72 | 45.1 | 48.7 |
| 翻转 | 307 | 2 | 287 | 18 | 86.3 | 93.3 |

筛选顺序从左到右，置信度条件仅用于本对照实验。翻转任务中被原计划检查拒绝的 287 条里，231 条首先触发双手航向分歧超过 15° 的检查，56 条首先触发相对复位点位移超过 0.6 m 的检查。只剩 18 条参与比较，不能代表整组翻转数据。

保留的 90 条中，左右航向分歧保持不变，自动估计的 Q 却偏了 −10°。若把 Q 固定为原计划值，位置恢复，首秒后姿态仍相差 10°，因为两只手各自的 R0 也变了。作为对照，将整条录制的位置和姿态一起旋转 10° 时，自动对齐后的计划保持不变。上述数值是计划对初始腕姿的敏感度，无法解释为真人体型效应或实测抓取误差。

##### 双手间距正确，两手仍能一起抓偏

给路径 B 的机器人侧物体坐标系人为增加 20 mm 高度误差。两手目标都升高了 20 mm，但两手相对位姿完全不变。两手约束需要与独立的桌面、物体或工装测量联用。只在同一套估计坐标里做正逆变换，发现不了这种系统偏差。

#### 2.3.3 新采集时，优先让操作者共享任务起点

**路径 A，继续使用现有 Xense 回放器。** 在桌面固定两只带朝向约束的夹爪定位座，或使用可重复触碰的标志点和方向标记。在物体接触前留出一段双手静止时间，核对两手同步、跟踪状态、位置和完整姿态的稳定性。若需裁剪，只在确认的起手区间内选择首帧，同步裁剪双手状态、动作、视频、触觉和时间戳。Xense 默认读取首帧，质量检查和裁剪需要在回放前完成。

机器人复位后的两侧抓取点相对桌面、物体的位置和朝向也要匹配定位座。仅保证不同操作者起手一致，只能保证重放的一致性。还要用独立的已知点复核机器人侧的抓取高度和方向。不要把每个人的头显高度写进机械臂 home。

**路径 B，已录制的数据起手不一致，或者物体摆放会变化。** 建议增加基于任务坐标系的重定向。以下是扩展方案，当前 Xense CLI 未提供该模式。

1. 在录制场景和机器人场景选取同一个任务参考。固定工装可用桌面上的三个已知非共线点或带方向的标记板。桌面法向和高度只提供高低和倾斜信息，平面内的 XY 原点、朝向仍需定位。若杯子会移动，抓取阶段应定位杯子，放置阶段应定位目标容器。
2. 统一夹爪参考点。把手持 TCP 和机器人 TCP 都换算到相同语义的抓取点，例如两指接触面的中点，并标定两侧工具轴。若抓取点随开度变化，标定也需考虑开度。
3. 保留演示中抓取点相对物体的位姿。用机器人现场测得的物体位姿重新生成接触目标。靠近和撤离路径根据机器人可达性重新规划，不要求从人体的第一帧直接跳到接触点。

记 `T_AB` 把 B 系中的坐标变到 A 系。U 是录制世界，W 是机器人公共世界，O 是同一物体或工装的坐标系，G 是统一后的抓取点，F 是机器人驱动所控制的法兰。两边的 O 必须使用同一个原点和轴定义。

```python
# 录制阶段，标定后得到的抓取点和物体位姿都在 U 中
T_OG = np.linalg.inv(T_UO) @ T_UG
# 回放阶段，把同一个抓取关系放到机器人现场
T_WG = T_WO @ T_OG
T_WF = T_WG @ np.linalg.inv(T_FG)
```

如果控制接口已经设置为抓取点 G，直接使用 `T_WG`，不重复扣除工具偏置。若直接使用原始录制 TCP，需要先用标定变换得到 `T_UG`。该公式已包含参考系的旋转和平移，不能再叠加首帧 rebase 或第二次 yaw 校正。

这一步如何消除头显高度差？将录制世界系整体变换 S，物体和夹爪坐标都随之改变。由 `inv(S @ T_UO) @ (S @ T_UG) = inv(T_UO) @ T_UG`，抓取关系保持不变。两人从不同起点出发，只要接触时手与物体的相对位姿相同，就产生同一个机器人接触目标。

**若两个人选择了不同的抓取点，物体对齐会保留差异。** 在合成测试中，只将左手抓取点沿物体 X 轴移动 30 mm，即使两侧物体标定完全准确，机器人左手目标也会移动 30 mm，右手不动。若任务要求唯一接触区，就在物体坐标系内规定允许的位置、方向和开度，超出范围的样本单独复核。若抓杯柄与抓杯身都能完成任务，分别标注并验证两种握法，直接取平均可能让夹爪落在两者之间。

**双手共同搬运刚体时**，在抓稳后记录两侧各自的 `T_OG_left`、`T_OG_right`，用同一条物体轨迹生成两手目标。检查 `inv(T_WG_left) @ T_WG_right` 是否保持预期的相对变换。转到各臂基座后再求逆解。用躯干升降、腰部和肘部冗余满足可达性，避免按身高比或臂长比缩放物体尺寸、抓取间距和接触深度。

#### 2.3.4 只有历史数据时如何决定能否回放

| 已有依据 | 处理方式 |
|---|---|
| 已知同一对物理起点和任务布局 | 使用现有 rebase，验证工具方向、抓取高度和两手相对姿态 |
| 有工装标记、相机标定和同步视频 | 在录制参考系中恢复工装或物体位姿，另在机器人侧定位同一参考，使用路径 B |
| 仅有可靠的桌面高度和已知接触帧 | 可以校正法向高度，无法仅凭高度确定平面内位置和方向。夹爪闭合本身不能证明已接触桌面 |
| 仅有头显和双手轨迹，起点未知、物体也未定位 | 可以分析相对运动。绝对接触位置无法唯一确定，需补测任务参考或重新采集 |

实时遥操作中，若操作者够不到远端区域，可在自由空间用离合重新定锚。Xense 的 [Pico4 手柄控制器][clutch] 已实现这一功能。松开时保持目标，重新按下时把当前手柄位置和上一次机器人目标位置配对。位移倍率 `pos_sensitivity` 可手动设置，[forward-04 配方][gain] 取 1.0。这些设置属于实时手柄控制，不会自动修改已录制的 UMI 轨迹。

#### 2.3.5 怎样验证方案对不同采集者有效

1. **记录人和工位条件。** 给参与者分配匿名编号，分开记录会话、任务、工装版本、头显佩戴方式和设备标定。记录起手高度、双手间距、可达范围、遮挡和换握情况。包括无法使用定位座、开录失败和中途退出的尝试，避免只统计能完成的人。常规部署不需要登记体重。
2. **做配对对照。** 同一批人使用同一物体和工装，分别从自然姿势和定位座起手，覆盖近处、远处与双手协同。交替安排顺序并重复采集。对具备工装标定的同一条数据分别计算首帧法和物体参考法。单独比较同一人的重复误差和不同人之间的差异。
3. **标注可独立复核的事件。** 在接近、首次接触、抓稳、搬运、放置和释放时，用同步视频、触觉或独立工装测量核对。每个阶段记录工具相对物体的位置与转角误差。若物体随手移动，要使用对应时刻的物体位姿。对刚性双手抓持，将每帧的左右相对位姿与抓稳时的值比较，另查滑移、最小间隙、逆解、关节连续性和碰撞。
4. **按任务容差验收。** 从实际夹爪、物体和工装确定可接受的接触位置、方向和间隙误差，试验前固定判据。按人报告尝试数、拒绝率、接触误差中位数与 P95、超限次数和真实任务成功率。样本少时列出逐次结果。调参或训练时按人划分，保留从未参与调参的人员做最终验证。没有独立实测时将该项标记为未验证。

在本工作区的仓库根目录可复现以上统计和扰动实验。脚本还用人工构造的工装变换校验了路径 B 的坐标变换恒等式。没有测量真实工装外参。

```bash
source umi_offline_0176cd4/env.sh
"$P" operator_variation.py
"$P" review_operator_variation.py > logs/operator_yaw_review.log
tail -n 29 logs/operator_yaw_review.log
```

逐条结果见本工作区的 `umi_offline_0176cd4/results/operator_yaw_review.csv`。这些脚本均为离线评审使用，未改变 Xense 的控制逻辑。

[example]: https://github.com/XenseRobotics-AI/xense-openpi/tree/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt
[commit]: https://github.com/XenseRobotics-AI/xense-openpi/commit/0176cd4cb4387df40f33ddddd42221f37e946d1c
[pick]: https://huggingface.co/datasets/Xense/xtac-umi-g1-pick-place-new-261211/tree/b3ea471a9596dc35af5d5751696d9a4202866cb1
[loader]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L95-L121
[pose]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/gripper_frame.py#L13-L56
[offlineyaw]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L203-L219
[yaw]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L488-L516
[formula]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L123-L140
[plan]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L164-L180
[codec]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/replay_trajectory.py#L43-L112
[checks]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/replay.py#L117-L153
[loop]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L597-L620
[recipe]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/bi_flexiv_rizon4_rt/recipes/forward-04.yaml
[config]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/configs/_examples/pi05_base_xtac_umi_g1_pick_place_fwd04_head_1211_h100.yaml#L1-L10
[heading]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L144-L161
[runhome]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0176cd4cb4387df40f33ddddd42221f37e946d1c/examples/xtac_umi_bi_flexiv_rizon4_rt/umi_replay.py#L338-L360
[startbox]: https://github.com/XenseRobotics-AI/XTac-UMI-G1-Docs/blob/548e75393bcf05ea947f67bb9cc519c3cca8f0a6/docs/backpack/monitor-record.md#L107-L133
[boundschange]: https://github.com/XenseRobotics-AI/XTac-UMI-G1-Docs/commit/c34dc82f320ad92c75d16e57d99c00d0e856b1ea
[sessionwhy]: https://github.com/XenseRobotics-AI/xense-openpi/blob/98034c6e17371172c8e3aba47320442218d1511e/examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L14-L19
[sessioncode]: https://github.com/XenseRobotics-AI/xense-openpi/blob/98034c6e17371172c8e3aba47320442218d1511e/examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L216-L266
[exportorigin]: https://github.com/XenseRobotics-AI/XTac-UMI-G1-Docs/blob/548e75393bcf05ea947f67bb9cc519c3cca8f0a6/docs/common/coordinates.md#L22-L38
[transition]: https://github.com/XenseRobotics-AI/xense-openpi/blob/0545925b6f7bcd839ba7bba015a665225697f96c/examples/xtac_umi_bi_flexiv_rizon4_rt/rebase_umi_dataset.py#L14-L24
[newanchor]: https://github.com/XenseRobotics-AI/xense-openpi/commit/fd102211dcee2d8d4d80e932fbde36f1c72691d8
[originalreplay]: https://github.com/XenseRobotics-AI/xense-openpi/blob/dced882f3b81427d96eafe7bdc5c37ad5096590d/examples/xtac_umi_bi_flexiv_rizon4_rt/replay_agent.py#L6-L16
[clutch]: https://github.com/XenseRobotics-AI/lerobot-xense/blob/e4be7aad212fbc03eae6999027b492330415db9f/src/lerobot/teleoperators/pico4/teleop_pico4.py#L610-L686
[gain]: https://github.com/XenseRobotics-AI/lerobot-xense/blob/e4be7aad212fbc03eae6999027b492330415db9f/recipes/teleop/bi_flexiv_rizon4_rt/forward-04-taccap.yaml#L64-L67
