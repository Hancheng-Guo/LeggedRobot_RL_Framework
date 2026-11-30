# 随机几何地形交付验收

2026-11-30 在 Windows Server 2025、AMD EPYC 9554（进程可见 32 核）和 RTX 4080 上测量。两端使用 ANYmal C、2 ms 物理步长和 20 ms 控制周期。规模测试采用任务原有本体观测，混合场景将 plane、slope、rough、stairs 和难度接入命令所用课程，并启用独立摩擦倍率。平地使用资产原始地面。配置和种子由验收入口生成。

## 目标规模与预算

事先选定 MuJoCo 64 环境、Isaac Sim 1024 环境。混合场景要求保留本后端至少 50% 的平地吞吐，两种场景初始化均须在 180 s 内，进程峰值 RSS 上限 16 GiB，Isaac 的设备已用显存采样上限 16 GiB。初始化计时包含 VectorEnv 配置与原生场景创建。MuJoCo 使用 24 个步进线程及 `playback_only_textures: true`。两端的 Torch CPU 线程数均为 4。

| 后端 / 场景 | 初始化 s | 环境步/s | 平地吞吐占比 | 物理步进 ms | 状态采集 ms | 峰值 RSS GiB | 设备显存 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| MuJoCo 平地 | 0.62 | 3646 | 100% | 3.69 | 4.23 | 2.36 | — |
| MuJoCo 混合 | 0.87 | 2122 | 58.2% | 13.09 | 7.18 | 2.49 | — |
| Isaac 平地 | 81.89 | 6554 | 100% | 134.04 | 4.40 | 9.62 | 4.69 |
| Isaac 混合 | 121.12 | 4639 | 70.8% | 216.86 | 12.22 | 9.75 | 5.14 |

独立进程预热 5 个控制步，随后对 24 次完整 VectorEnv.step 取平均；每次步进使用零动作。物理步进为一个完整控制周期，物理和状态读取分别另测 8 次。CUDA 操作前后同步。吞吐不含 PPO 或渲染。显存取渲染完成时整张设备的已用量，历史峰值和其他主机上的性能需单独测量。 [原始记录](measurements.json)

| 后端 / 混合地形 | 单环境复用 reset ms | 请求换块 reset ms | 单环境地形回滚快照 ms | 常规 RGB 帧 ms | 换块后首帧 ms |
|---|---:|---:|---:|---:|---:|
| MuJoCo | 14.35 | 19.23 | 0.88 | 234.23 | 237.79 |
| Isaac | 51.31 | 67.88 | 1.73 | 520.16 | 602.55 |

复用在评估模式下测 5 次，换块在训练模式下对播放环境请求一次重新分配。两项均包含完整的局部 reset。快照项只计后端地形事务捕获。MuJoCo 换块后首帧包含一次高度场上传，原生上传调用耗时 0.56 ms，使用本机软件 OpenGL。Isaac 切换预建区域，首帧计时包含相机渲染。

## 复跑

从项目根目录使用对应解释器。PowerShell 示例中的后端可取 `mujoco` 或 `isaac_sim`。每次命令均启动一个进程，退出码 0 表示完成；测量文件在环境正常关闭后写入。

```powershell
$backend = 'mujoco'
foreach ($surface in 'flat','mixed','check') {
    python tests/manual/benchmark_terrain_delivery.py $backend $surface --output temp/terrain-delivery
    if ($LASTEXITCODE) { throw "Terrain benchmark failed: $surface" }
}

foreach ($phase in 'source','resume') {
    python tests/manual/verify_scan_training.py $backend $phase --flat --output temp/terrain-flat-training
    if ($LASTEXITCODE) { throw "Flat PPO failed: $phase" }
}

foreach ($phase in 'source','resume','geometry') {
    python tests/manual/verify_scan_training.py $backend $phase --task-config "temp/terrain-delivery/$backend/mixed/task.yaml" --output temp/terrain-delivery-training
    if ($LASTEXITCODE) { throw "Mixed terrain acceptance failed: $phase" }
}
```

PPO 验收使用 4 环境、每足 61 束扫描，独立于规模吞吐测试。source 执行短训、固定评估与 RGB 回放，resume 加载上一进程的检查点，对照首次重置后的扫描与掩码并继续训练。geometry 核对高度查询和射线，验证局部 reset、终止观测及失败回滚，Isaac 额外对照 PhysX 原生碰撞查询。台阶立面、单调斜坡、摩擦隔离的专项复跑见[阶段计划](../../../../docs/plans/terrain_development_plan_zh.md)。

两端的平地和混合课程均通过短训、恢复及回放。Isaac 混合场景的 854 束 GPU / PhysX 对照通过，规模测量和 PPO 验收进程均正常退出。MuJoCo/core 回归 1353 项通过，Isaac/core 回归 1284 项通过，各跳过 11 项，两套 Pyright 均为零错误、零警告。

## 配置与适用范围

- 双端任务可复用脚本生成的 `mixed/task.yaml`。省略 terrain term 可关闭随机地形；固定地形选择 Fixed 类别与 Fixed 难度，配置 terrain.seed 并关闭 resample_patch、resample_spawn 可复现初始分配。恢复后续采样使用 runner 检查点。 [任务配置参考](../../../../docs/7_task_zh.md)
- MuJoCo 每环境持有独立碰撞模型。按播放环境保留完整贴图适用于本体和几何射线训练；需要读取所有复制环境的彩色图像时使用完整纹理。 [仿真器配置](../../../../docs/6_simulators_zh.md)
- Isaac 使用共享静态地形图，切换条件时移动出生点。相同任务参数可以生成一致的局部几何，地块布局、碰撞求解和完整动力学轨迹取决于后端。
