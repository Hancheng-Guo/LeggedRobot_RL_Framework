# 足端地形扫描性能与训练示例

## 复跑

在仓库根目录运行。MuJoCo 使用 `quadruped_rl`，Isaac 使用 `quadruped_isaacsim`。两种机型各有一份双后端共用的手工验收扫描配置。[ANYmal C](../../configs/foot_terrain_scan/anymal_c.yaml) · [Go1](../../configs/foot_terrain_scan/unitree_go1.yaml)

```powershell
python tests/manual/profile_scan_delivery.py mujoco visible_ground --robot anymal_c --envs 4 --train 1 --output temp/scan/anymal-mj
python tests/manual/profile_scan_delivery.py isaac_sim visible_ground --robot anymal_c --envs 4 --train 1 --output temp/scan/anymal-isaac
python tests/manual/profile_scan_delivery.py mujoco visible_ground --robot unitree_go1 --envs 4 --train 1 --output temp/scan/go1-mj
python tests/manual/profile_scan_delivery.py isaac_sim visible_ground --robot unitree_go1 --envs 4 --train 1 --output temp/scan/go1-isaac
```

脚本使用现有的 ANYmal C 课程任务或 Go1 站立任务，在策略观测中加入逐束高度与有效掩码，并将实际使用的 `env.yaml`、`sim.yaml` 和 `task.yaml` 写入输出目录。每足 61 点、四足共 244 束，策略输入增加 488 维。间距 0.12 m、4 层、量程 2 m、视场半角 90°。参考平面低于机身原点的距离分别为 0.50 m 和 0.27 m。每轮 PPO 采集 64 个控制步，回合上限 32 步。短训检查观测、训练统计与参数的有限性、策略参数实际更新，并保存 `scan.pt`。输出目录应按运行区分。

## 训练路径性能

Windows、AMD EPYC 9554、RTX 4080 16 GB。使用无窗口 ANYmal C、种子 5、4 个 Torch 线程、2 ms 物理步和 20 ms 控制步。MuJoCo 的主表使用 CPU 张量，Isaac 使用 CUDA。每个配置启动独立进程，在第一次 reset 后预热 4 个控制步，随后以零动作计时 24 个完整环境步。吞吐单位为单环境控制步/秒，PPO 更新单独验收。

| 后端与规模 | 关闭扫描 | visible_ground | 每批求交 | 局部 reset，关闭 → 启用 |
|---|---:|---:|---:|---:|
| MuJoCo，4 环境 | 418.2 | 234.7 | 4.52 ms | 9.82 → 11.68 ms |
| Isaac，4 环境 | 40.7 | 36.9 | 4.74 ms | 35.35 → 41.04 ms |
| MuJoCo，32 环境 | 1100.2 | 415.3 | 40.77 ms | 12.84 → 18.03 ms |
| Isaac，1024 环境 | 7222.0 | 6821.6 | 5.17 ms | 85.01 → 97.60 ms |

在阶段 4 同规模的 4 环境对照中，吞吐验收下限取各基线的 75%。MuJoCo 关闭和启用的基线分别为 428.1、225.8，Isaac 分别为 40.6、38.6，本次四项均通过。Isaac 对应的 Torch 分配峰值为 9.31、10.44 MiB，与阶段 4 保留一位小数的 9.3、10.4 MiB 一致。阶段 4 未记录 MuJoCo RSS，32 环境本次关闭与启用的进程峰值均约为 9210 MiB。

1024 个 Isaac 环境每帧有 249,856 个射线槽位，启用扫描后吞吐下降约 5.5%，Torch 分配峰值从 36.07 增至 91.82 MiB。32 个 MuJoCo 环境的吞吐下降约 62%。另以 MuJoCo、CUDA 策略、16 环境实测，一批含 64 次安装点求交，整批 17.57 ms，每安装点原生调用中位数 225.65 µs，同形状输入和结果的 CPU/GPU 往返中位数 0.177 ms。该配置也完成了一轮 PPO。

[32 组原始指标](benchmark.csv) 包含关闭扫描与三种命中模式。初始化时间从构建 runner 到首次 reset 完成；局部 reset 选前 `max(1, N // 16)` 个环境，取三次中位数。求交时间按真实姿态和批形状额外测五次，CUDA 计时前后同步。内存列分别为进程峰值 RSS、PyTorch 分配峰值和测量结束时的整卡已用显存。整卡采样含其他进程，无法从该读数推算 Kit 的独立显存峰值。所有内存列单位为 MiB。单次短测适合相同配置下复核，长程训练吞吐还取决于策略更新、回合长度与日志频率。

```powershell
python tests/manual/profile_scan_delivery.py isaac_sim visible_ground --envs 1024 --output temp/scan/isaac-1024-visible
python tests/manual/profile_scan_delivery.py mujoco visible_ground --device cuda --envs 16 --train 1 --output temp/scan/mj-cuda
```

将模式替换为 `off`、`ground_only`、`first_surface` 或 `visible_ground`。MuJoCo 环境数取 1、4、16、32，Isaac 取 1、4、16、1024。

## 机载感知

4 个 Isaac 环境、`visible_ground`、30 个控制步，配置采样周期 50 ms、交付延迟 12 ms、最大帧龄 100 ms。用仿真物理步时间戳计算更新频率。策略每 20 ms 读取一次，记录新帧第一次可读的帧龄；覆盖率为可用帧在各控制步、环境及每足 61 个点上的有效比例。平地保持初始关节目标，混合地形上施加周期关节目标使机身移动。

| 场景 | 更新频率 | 首次读取延迟 | 最大读取帧龄 | 右前 / 左前 / 右后 / 左后有效率 | 最大机身位移 |
|---|---:|---:|---:|---|---:|
| 平地 | 20 Hz | 20–30 ms | 60 ms | 93.6% / 93.6% / 93.3% / 93.3% | 0.099 m |
| 混合地形运动 | 20 Hz | 20–30 ms | 60 ms | 92.8% / 92.5% / 94.1% / 94.0% | 0.261 m |

```powershell
python tests/manual/profile_scan_delivery.py isaac_sim visible_ground --envs 4 --perception --scene flat --output temp/scan/flat
python tests/manual/profile_scan_delivery.py isaac_sim visible_ground --envs 4 --perception --scene configured --output temp/scan/moving
```

每次运行在关闭 runner 后写入 `metrics.json`。Windows 上可紧接命令读取 `$LASTEXITCODE` 核对原生退出。[验收脚本](../../profile_scan_delivery.py)
