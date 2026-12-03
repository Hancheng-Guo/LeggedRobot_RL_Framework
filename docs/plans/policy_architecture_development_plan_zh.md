# 策略架构开发计划

> 更新时间：2026-12-03（Asia/Shanghai）
>
> 当前进度：前置扩展 A 至 C 已验收，下一项为阶段 1 的技能条件策略与模块迁移。

本计划完善项目的策略架构，使 policy 能通过配置组合更丰富的网络结构，并接入监督预训练、教师标注、PPO 微调等训练模式。开发以 `rl/policies` 为主，交付可复用的网络模块、观测与状态接口、模块迁移能力、示例配置和架构验收用例。算法、采样存储和 runner 优先沿用现有接口，按训练模式补齐所需数据与反馈。

架构设计图中的分阶段技能训练是首个验证用例，用于检验这些能力能否组合成完整流程。训练任务实现、奖励调参、正式训练和策略效果评估留给后续训练项目。

## 当前进展

| 实施顺序 | 阶段或扩展 | 内容 | 状态 |
|---|---|---|---|
| 1 | 前置扩展 A | 建立现有策略接口的兼容性基线，核对观测字段、网络输出与检查点恢复 | 已完成 |
| 2 | 前置扩展 B | 支持蜂窝扫描的逐足六邻域卷积、有效位处理和地形特征导出 | 已完成 |
| 3 | 前置扩展 C | 从策略 YAML 生成 Actor 和 Critic 的网络拓扑图 | 已完成 |
| 4 | 阶段 1 | 支持技能条件输入、编码器和 Motor 组合及工件导出 | 待实施 |
| 5 | 阶段 2 | 支持冻结技能模块、残差动作和时序辅助输出 | 待实施 |
| 6 | 阶段 3 | 支持执行者与标注者切换、序列标签对齐及学生独立推理 | 待实施 |
| 7 | 阶段 4 | 支持基于转移的隐变量更新、分布输出与并行状态隔离 | 待实施 |
| 8 | 阶段 5 | 核对探测动作、执行反馈与信息指标所需扩展点 | 待细化 |

## 一、目标与现状

以 ANYmal C 作为首个验证模型，验证可配置条件输入、卷积与循环编码、命名多分支输出，以及基于转移反馈的策略状态。沿用现有平地、复杂地形、足端扫描和 on-policy 入口。先建立兼容性基线，再实现阶段 2 和阶段 3 所需的蜂窝地形编码器。图中的斜线模块暂按继承并冻结解释。

| 首个验证用例的目标 | 当前可复用能力与代码位置 | 需要补齐 |
| --- | --- | --- |
| 1 平地学习受技能条件控制的 Motor | rl/policies/modules/network.py 支持观测字段切片、命名分支、拼接与嵌套网络；配置可表达独立的特权编码器 g_p 和技能编码器 g_g | 配置技能输入不等于学会技能。框架须允许外部任务提供技能条件，并使训练侧能按技能关联样本。现有 QuadrupedalGaitPhase 描述相位，技能类别另行提供 |
| 2 在复杂地形选择技能并修正动作 | network.py 的 inherit、trainable 和模块工件支持迁移；operators.py 的 Add 能计算基础动作与残差之和；分支和输出切片能表达 Skill MLP 的两个头 | 技能偏好、残差幅度和相邻步变化需进入训练目标。ppo.py 的现有目标只有策略、价值和熵项 |
| 3 从特权教师蒸馏至带记忆的学生 | 观测层已有 FootTerrainScanHeights、FootTerrainScanValid；现有 GRU、按环境重置和序列 PPO 能支撑 Belief Encoder；教师可复用阶段 2 工件 | 干净与含噪扫描的配对、教师和学生输入隔离、同状态动作标签、两路隐变量重构，以及监督预训练与 PPO 微调的切换 |
| 4 对未训练环境参数做在线校正 | rl/utils/storage.py 的 RolloutTensors 已保存 next_obs、terminated、truncated；runner 已向算法传递 transition_next_obs | 小批次 RolloutBatch 未提供这些转移字段；需要暴露动力学预测误差、逐环境校正状态、残差分布参数与配对样本标识 |
| 5 主动探测 | 学生可提供运动基线，校正器可提供隐变量估计 | 图中只规定动作用于获取信息。信息目标、探测成本、触发与停止条件尚待定义 |

## 二、职责与接口

1. **网络与状态**。保留 ConfigurableNetwork 和现有 YAML。扩展 forward_sequence，允许按名称返回所需节点的时间序列，与 forward_with_outputs 对齐。默认调用维持现有签名与行为。训练同一步在一次前向中取得动作和辅助输出，避免重复推进 GRU。先使用已有 GRU；校正所需的上一动作、预测及逐环境缓存封装在组合策略内。critic 沿用前馈网络。
2. **观测与部署**。拟将已有扁平观测按字段映射为本体、指令、外感知、特权和技能条件。教师和学生使用显式字段清单；部署入口只要求学生字段。任务层负责提供真实可测信号、仿真标签与技能条件，策略层负责网络路由。按来源、单位、缩放、维度、时间戳和扫描有效位登记字段。采集一次干净扫描，再生成学生版本；存储实际使用的噪声样本或结果，训练重放不得重新随机污染同一帧。
3. **算法与采样**。策略计算可微输出，算法负责选择执行者、教师标注、损失权重、优化器与日志。纯监督训练可通过算法注册入口接入，复用 runner 已有 act、process_transition、compute_returns、update 生命周期；监督模式可跳过回报计算。PPO 仅增设默认关闭的辅助损失入口。storage 按需传递标签、掩码和转移字段，平坦与序列小批次对所有字段采用相同索引。优先复用现有阶段配置与回调；阶段名、教师调用和损失公式均无需写入 runner。
4. **工件与恢复**。沿用 configurable_actor_critic.py 的模块工件机制。跨阶段导入时校验输入字段顺序、编码维度、动作坐标和归一化约定；形状相同也可能语义不兼容。训练恢复保存当前阶段、角色工件、优化器和必要的采集状态。冻结教师采用 eval 和无梯度标注；冻结的 Motor 仍允许梯度经过其输入回传给技能选择器。部署只导出执行链。

## 三、前置扩展 A：建立兼容性基线

### 阶段目标

建立可重复的兼容性基线，明确各阶段传递哪些字段、谁能读取，以及梯度应到达哪些模块。

### 具体实施方案

1. **固定参照配置。** 以 [ANYmal C 的 MuJoCo CPU 速度跟踪配置](../../configs/anymal_c_mujoco_cpu_velocity_phase.yaml) 为集成基线，按其引用的 `actor_critic_direct_actuation.yaml` 构建 actor 和 critic。固定权重、输入和所选动作，记录确定性动作、价值以及该动作的对数概率。后续改动用相同输入逐项复算。
2. **确定张量布局。** 在现有观测切片上标出本体、指令、特权、技能、扫描高度及有效位的字段名和顺序。分别列出在线形状 `[N,D]` 和序列形状 `[T,N,D]`，其中 `N` 为环境数、`T` 为步数、`D` 为字段宽度。标明每个字段由谁提供、教师与学生谁可读、是否随 reset 清除。
3. **追踪一次转移。** 从 `PPO.act` 跟到 `process_transition`、`RolloutStorage.add` 及两种小批次生成方法。给两个环境的每个时间步填入不同编号，在其中一个环境中间插入 reset，核对动作、观测、下一帧和初始循环状态在采集与重放时的对应关系。
4. **建立恢复对照。** 分别走完整检查点恢复和单模块导出、加载路径。用现有阶段切换测试确定同名继承发生的时机。记录开启新能力前的默认配置、返回结构及固定输入结果，作为随后各阶段的回归依据。

### 完成标准

现有策略、storage、runner 和阶段切换回归通过。相同权重和输入在扩展前后给出一致输出。后续阶段均可用合成张量、固定权重和短转移序列独立验收。

### 兼容性基线记录

基线使用 ANYmal C、MuJoCo 和 CPU float32。现有集成配置提供 12 维策略动作，默认观测宽度为 120，启用足端扫描后为 608。采集接口接收 `[N,D]`，循环回放使用 `[T,N,D]`。下面的切片采用左闭右开索引，观测全局裁剪范围为 `[-3,3]`。 [任务配置](../../configs/tasks/locomotion_anymal_c_phase.yaml) · [基线测试](../../tests/test_policy_compatibility_baseline.py)

| 字段 | 切片 | 来源、缩放与 reset 语义 |
| --- | --- | --- |
| `base_linear_velocity`、`base_angular_velocity`、`base_height`、`projected_gravity` | `0:3`、`3:6`、`6:7`、`7:10` | 机身状态与重力投影，缩放分别为 0.5、0.05、2、1。从 reset 后的新状态读取 |
| `command` | `10:21` | 指令管理器提供三维速度指令和两组各四维的足端相位指令，缩放 0.5。新回合按任务指令规则更新 |
| `joint_position`、`joint_position_diff`、`joint_velocity` | `21:33`、`33:45`、`45:57` | 关节状态，缩放分别为 0.3、0.5、0.05。从 reset 后的新状态读取 |
| `quadrupedal_gait_phase`、`foot_contact_state`、`foot_height` | `57:61`、`61:65`、`65:69` | 任务步态相位与仿真足端状态，缩放分别为 1、1、3。相位按任务状态 reset，足端状态从新帧读取 |
| `last_action` 和三项 `*_error_integral_tanh` | `69:117`、`117:118`、`118:119`、`119:120` | 动作历史和速度跟踪误差历史，缩放分别为 0.1 和 1。按环境清除历史 |
| `foot_terrain_scan_heights`、`foot_terrain_scan_valid` | 启用扫描时为 `120:364`、`364:608` | 按 RF、LF、RH、LH 和扫描点序展开，高度裁剪为 `[-1,0.6]`，有效位为 0 或 1。本基线使用同步扫描，reset 后从新状态查询 |

现有默认策略由同一份观测驱动 actor 和 critic。后续教师与学生均使用本体与指令，教师读取特权字段与干净扫描，学生读取含噪扫描及其有效位。独立特权输入、技能条件及两路扫描的字段绑定待相应阶段接入。`quadrupedal_gait_phase` 是已有相位观测。现有冻结模块用例验证参数无梯度、梯度仍通过输入回传。教师无梯度标注和冻结 Motor 的组合梯度分别在实际接入时验收。

固定权重用例的两行确定性动作前两维分别为 `[0.25,-0.5]`、`[-0.196735,-0.125]`，其余维为零，价值分别为 `-1.5`、`-0.893469`。第二行的首个输入为 `-ln(2)`，覆盖两层 ELU 的负半轴。两行动作均值的对数概率约为 `-2.709496`，指定动作相对均值在前两维偏移 `[0.25,-0.5]` 后，对数概率约为 `-3.334496`。策略返回 `action`、`value` 和 `log_prob`，动作形状为 `[N,12]`，其余为 `[N]`。

两环境、三步用例把旧回合末帧和新回合首帧分别标为 3 和 8，并用固定随机种子生成逐样本可区分的动作及旧对数概率。时间截断使用旧末帧计算 bootstrap，终止不做 bootstrap。循环小批次用采集时的初始隐藏状态重放，并在进入新回合的第一步前只重置结束环境。ANYmal C 集成用例核对 runner 存储的转移末帧与下一次决策输入。完整恢复用例执行一次 PPO 更新后保存，重新构建 runner 并比较迭代号、优化器状态及同输入的策略输出，再从下一迭代继续更新。命名模块工件从磁盘重载，同名继承通过独立用例比较迁移前后的输出。

在 `quadruped_rl` 环境中执行以下命令，验收结果为 **160 项通过**，包括前馈与循环轨迹、无扫描与启用扫描的 ANYmal C 集成用例，以及现有策略、存储、runner、阶段切换和扫描观测回归。

```text
python -m pytest -q tests/test_policy_compatibility_baseline.py tests/test_configurable_actor_critic.py tests/test_storage.py tests/test_on_policy_runner.py tests/test_stage_workflow.py tests/test_observation_manager.py tests/test_foot_terrain_scan.py
```

## 四、前置扩展 B：蜂窝扫描六邻域卷积

### 阶段目标

将足端扫描的高度与有效位编码为固定宽度的外感知特征。逐足应用共享卷积，保留足序和方向信息，供阶段 2 的 `g_e` 和阶段 3 的教师、学生扫描分支复用。

### 具体实施方案

1. **复用扫描布局。** 将 [FootTerrainScan](../../envs/simulators/state/terms/foot_terrain_scan.py) 中的轴坐标枚举提取为扫描器和编码器共用的纯函数，维持按 `(层号, r, q)` 排定的采样顺序。采用 [ANYmal C 扫描验收配置](../../tests/manual/configs/foot_terrain_scan/anymal_c.yaml)，按 RF、LF、RH、LH 的足序使用 4 层、0.12 m 点距和每足 61 点。按参考平面的轴坐标计算各点的邻居。槽位顺序固定为中心 `(0,0)`，再依次取 `(1,0)`、`(0,1)`、`(-1,1)`、`(-1,0)`、`(0,-1)`、`(1,-1)`。边界缺失的邻居指向附加的零值槽，索引表注册为非持久 buffer，由输入布局重建并随模块迁移设备。
2. **实现逐足卷积。** 读取 `foot_terrain_scan_heights` 与 `foot_terrain_scan_valid`，清零无效高度，并在拼接后的值与有效位末尾附加一个零值槽。初始化时为各网格预计算扁平邻域索引，前向通过一次 `index_select` 获取中心和六个邻居的值与有效位，再用共享的 `Linear(14,16)` 计算局部特征。各方向拥有独立权重，同一组权重用于所有足和采样点。卷积后清零无效中心的特征，再按网格、点、通道的顺序展平。需要激活或压缩逐点特征时，在策略配置中显式接相应的层。
3. **接入策略配置与工件。** 在 [`modules/terms`](../../rl/policies/modules/terms) 实现 `HexConv`，使用 [模块注册装饰器](../../rl/policies/modules/terms/registry.py) 登记为 `hex_conv`。示例配置将命名分支 `g_e` 的 `inputs` 依次绑定到 `obs.foot_terrain_scan_heights` 和 `obs.foot_terrain_scan_valid`。[ConfigurableNetwork](../../rl/policies/modules/network.py) 构建时将值与有效位的输入宽度交给模块校验，按模块的 `out_features` 推导下游宽度。模块工件沿用现有导出与加载接口。足端扫描观测 term 从扫描器获取测量契约，包括足序、点序、点距、射线命中模式和参考高度，并记录自己的缩放与裁剪设置，供迁移时核对。
4. **用固定权重验证。** 令中心和六邻居的高度依次为 `1…7`，令卷积高度通道的权重依次为 `1…7`，有效位通道权重及偏置为零。核对激活前的中心输出为 `140`，屏蔽最后一个邻居后为 `91`。另测零层布局、边界补位、单足脉冲、有效零高度、无效槽位夹带非零高度、全无效足及反向传播。通过命名分支比较单步与序列重放的输出，再比较导出前和重新加载后的输出。最后用 ANYmal C 的实际扫描观测跑一次策略前向，核对足序、宽度和设备。

### 完成标准

邻接表与扫描点序一致，手算结果与张量计算一致，边界或无效高度不会影响应被屏蔽的贡献。卷积的逐足输出相互独立，全无效足的逐点特征为零，卷积权重可训练。示例配置能构建、显式投影、前向和重载，真实扫描观测可直接进入卷积模块，前置扩展 A 的兼容性回归通过。

### 配置与验收

- 足端扫描器和编码器共用 10 层上限，对应每足最多 331 点。
- [ANYmal C 集成测试配置](../../tests/configs/actor_critic_hex_terrain.yaml) 将扫描高度和有效位依次接入 `g_e`。两个切片各为 244 维，`g_e` 输出 3904 维逐点特征。配置先用独立的 `elu` 激活，再用无偏置线性层 `terrain_features` 将其压到 128 维。测试用 actor 结合这些特征、机身线速度和指令生成 12 维动作。集成测试会启用 [ANYmal C 足端扫描](../../tests/manual/configs/foot_terrain_scan/anymal_c.yaml)，并将 `foot_terrain_scan_heights` 和 `foot_terrain_scan_valid` 加入任务观测。
- 策略配置的 `grid_count` 表示并列网格数，默认为 1。`channels` 指定每点的卷积通道数。输出宽度为网格数、每网格点数和通道数的乘积。策略在构建时使用两个输入切片的宽度推导布局，独立使用的 `HexConv` 在首次前向时从张量宽度推导。宽度对不上、点数无法组成完整蜂窝，或布局确定后宽度发生变化时会报错。ANYmal C 每个切片 244 维，四个网格各 61 点，对应 4 层。工件保存推导出的点序，用于重载校验。高度缩放在 `foot_terrain_scan_heights.scale` 配置，观测管理器在组装观测时应用。迁移独立模块时，将源扫描观测 term 的 `checkpoint_state_dict()` 与权重工件一同保存，由目标 term 的 `validate_observation_contract()` 校验，再通过策略工件接口装载权重。完整检查点恢复时，扫描布局和观测设置随环境状态校验。
- [卷积测试](../../tests/test_hex_conv.py) 覆盖手算结果 140 和 91、边界补位、无效中心、全无效网格、网格隔离与梯度，并比较单步和序列输出、磁盘工件重载与同名继承。[观测测试](../../tests/test_observation_manager.py) 在输入宽度相同的情况下分别改变足序、点序、点距、命中模式、参考高度、缩放和裁剪，验证目标 term 会拒绝迁移。
- [ANYmal C 集成测试](../../tests/test_policy_compatibility_baseline.py) 通过 runner 加载示例策略，核对实际扫描的足序、点序、点距和高度缩放，并比较命名分支与直接编码真实扫描的结果。MuJoCo 用于实际扫描前向，Isaac Sim 的相关回归覆盖状态管理器与配置路径。

在 `quadruped_rl` 环境中，本阶段、兼容性基线和检查点回归共 **207 项通过**，包括扁平邻域取数与逐网格取数的输出及梯度对照、独立工件重载和非 GRU 模块的循环回放。Isaac Sim 状态管理器与射线配置验证共 **2 项通过**，核心与 MuJoCo 回归共 **1379 项通过、11 项跳过**。

```text
python -m pytest -q tests/test_hex_conv.py tests/test_policy_compatibility_baseline.py tests/test_configurable_actor_critic.py tests/test_storage.py tests/test_on_policy_runner.py tests/test_stage_workflow.py tests/test_observation_manager.py tests/test_foot_terrain_scan.py tests/test_declarative_checkpoint.py tests/test_play_checkpoint.py
python -m pytest -q tests/test_isaac_simulator.py -k "state_manager_configuration or ground_ray_requirement"
python -m pytest -q -m "core or mujoco"
```

## 五、前置扩展 C：策略网络拓扑可视化

### 阶段目标

从 [实验主 YAML](../../configs/anymal_c_mujoco_cpu_velocity_phase.yaml) 生成各 stage 的策略拓扑，用于在训练前检查 Actor 和 Critic 的数据流、观测字段绑定、分支合并顺序和各层特征宽度。阶段 1 开始用该工具检查技能条件、编码器和 Motor 的连接。

### 具体实施方案

1. **从实验主 YAML 解析 stage。** 每个 stage 使用生效的组件配置，列表较短时沿用最后一项。工具以单环境、无渲染模式读取实际观测切片和动作维度，再构建策略获取各层数值宽度。过程中无需开始训练、执行策略前向或读取检查点。每个 stage 输出一张 Mermaid 图。
2. **画出实际数据流。** Actor 和 Critic 上下排列，共享观测从子图外直接连到各自的首个处理节点。箭头只表示数据流。拼接与拆分用虚线边框标识，切片范围标在切片节点上。显式声明或从上一 stage 复用的 `sequential` 都能展开。
3. **保持横向布局。** 默认使用 ELK 对齐 Actor 和 Critic 的中心线，可用 `--layout dagre` 选择 Dagre。节点宽度随文字调整，高度统一保持三行。节点依次显示名称、加粗的类型及尺寸，缺少的行省略，其余文字整体居中。拼接显示为 `[a,b,c] → x`，拆分显示为 `x → [a,b,c]`。循环层还标出状态宽度。动作分布接在 Actor 最后一层之后，Critic 输出标量价值。

从项目根目录执行以下命令。终端会显示 `temp/` 下的相对路径，可在 VS Code 中打开。查看后切回终端，按回车删除本次生成的临时子目录并正常退出。终端输入结束时也会清理。

```powershell
python -m tools.render_policy_topology configs/anymal_c_mujoco_cpu_velocity_phase.yaml
```

如需保留结果，使用 `-o policy_topology.md` 保存到指定位置。管道或脚本可使用 `--stdout` 直接取得 Markdown。

Typora 和 VS Code 的预览区都随当前图的显示高度调整。VS Code 可以用内置预览的平移和缩放控件查看图表。

各 stage 使用相同观测和动作接口时，可用 `--dimensions` 提供已知尺寸来跳过环境初始化。也可以直接输入策略 YAML 查看单张图，此时未知维度会保留为符号。`observation_slices` 采用左闭右开区间，需列出策略引用的命名观测字段。

```yaml
obs_dim: 608
action_dim: 12
observation_slices:
  base_linear_velocity: [0, 3]
  command: [10, 21]
  foot_terrain_scan_heights: [120, 364]
  foot_terrain_scan_valid: [364, 608]
```

将这份维度配置保存为 `anymal_dimensions.yaml`，即可生成带数值宽度的蜂窝扫描拓扑图。

```powershell
python -m tools.render_policy_topology tests/configs/actor_critic_hex_terrain.yaml --dimensions anymal_dimensions.yaml -o anymal_policy_topology.md
```

### 预期拓扑

以 [ANYmal C 蜂窝扫描测试配置](../../tests/configs/actor_critic_hex_terrain.yaml) 为例。扫描高度和有效位各为 244 维，`HexConv` 输出 `4 × 61 × 16 = 3904` 维特征。显式线性层将其投影为 128 维地形特征，再与 3 维基座线速度、11 维指令按图中顺序拼成 142 维。完整观测为 608 维，Actor 向动作分布提供 12 维输出。 [ANYmal C 验收配置与观测基线](../../tests/test_policy_compatibility_baseline.py)

```mermaid
---
config:
  layout: elk
  htmlLabels: false
  markdownAutoWrap: false
  flowchart:
    minNodeWidth: 0
    padding: 10
    wrappingWidth: 1000
---
flowchart LR
    obs("`Observations
608`"):::dataNode
    classDef default height:70.8px,y:-35.4px
    classDef dataNode height:70.8px,y:-35.4px,rx:35.4px,ry:35.4px
    classDef routing height:70.8px,y:-35.4px,stroke-dasharray: 5 4
    subgraph actor["`**Actor**`"]
        direction LR
        actor_0["`g_e
**hex_conv**
488 → 3904`"]
        actor_0_concat["`**Concat**
[244,244] → 488`"]:::routing
        actor_0_concat --> actor_0
        actor_field_0 --> actor_0_concat
        actor_field_1 --> actor_0_concat
        actor_1["`terrain_activation
**elu**
3904 → 3904`"]
        actor_0 --> actor_1
        actor_2["`terrain_features
**linear**
3904 → 128`"]
        actor_1 --> actor_2
        actor_3["`hidden
**linear**
142 → 128`"]
        actor_3_concat["`**Concat**
[3,11,128] → 142`"]:::routing
        actor_3_concat --> actor_3
        actor_field_2 --> actor_3_concat
        actor_field_3 --> actor_3_concat
        actor_2 --> actor_3_concat
        actor_4["`**elu**
128 → 128`"]
        actor_3 --> actor_4
        actor_5["`**linear**
128 → 12`"]
        actor_4 --> actor_5
        actor_obs_split["`**Split**
608 → [244,244,3,11]`"]:::routing
        actor_field_0("`obs.foot_terrain_scan_heights
244`"):::dataNode
        actor_obs_split --> actor_field_0
        actor_field_1("`obs.foot_terrain_scan_valid
244`"):::dataNode
        actor_obs_split --> actor_field_1
        actor_field_2("`obs.base_linear_velocity
3`"):::dataNode
        actor_obs_split --> actor_field_2
        actor_field_3("`obs.command
11`"):::dataNode
        actor_obs_split --> actor_field_3
    end
    subgraph critic["`**Critic**`"]
        direction LR
        critic_0["`**linear**
608 → 256`"]
        critic_1["`**elu**
256 → 256`"]
        critic_0 --> critic_1
        critic_2["`**linear**
256 → 128`"]
        critic_1 --> critic_2
        critic_3["`**elu**
128 → 128`"]
        critic_2 --> critic_3
        critic_4["`**linear**
128 → 1`"]
        critic_3 --> critic_4
    end
    obs --> actor_obs_split
    obs --> critic_0
    actor_5 --> distribution["`**diagonal_gaussian**
12 → 12`"]
    critic_4 --> value("`State value
1`"):::dataNode
```

### 完成标准

- 从 ANYmal C 实验主 YAML 生成数值维度图。多阶段配置每阶段输出一图，覆盖沿用组件配置及复用模块。
- 配合 ANYmal C 的观测和动作维度绘制蜂窝扫描策略，核对共享观测入口、独立拼接和拆分节点。交换两路扫描输入后，检查连线按实际配置顺序换序。
- 用包含嵌套网络、输出切片和跨层引用的小配置逐条核对连线和切片范围。错误引用须指出所属网络、模块及输入。策略构建与前向回归通过。

### 验收记录

已从 ANYmal C 实验主 YAML 生成带数值维度的横向拓扑图。[拓扑测试](../../tests/test_render_policy_topology.py) 覆盖多阶段复用模块、环境观测宽度随任务变化、两路扫描输入换序、GRU 状态宽度、切片和无效引用。[ANYmal C 集成用例](../../tests/test_policy_compatibility_baseline.py) 使用 MuJoCo 环境实际提供的观测切片核对蜂窝卷积的拓扑尺寸。

在 `quadruped_rl` 中，定向回归 **69 项通过**，此前的核心与 MuJoCo 全量回归 **1388 项通过、11 项跳过**。Windows 交互终端确认按回车会删除本次生成的子目录并正常退出。

```powershell
python -m pytest -q tests/test_render_policy_topology.py tests/test_configurable_actor_critic.py tests/test_hex_conv.py tests/test_policy_compatibility_baseline.py
python -m pytest -q -m "core or mujoco"
```


## 六、阶段 1：技能条件策略与模块迁移

### 阶段目标

让调用方通过技能条件选择 Motor 的输入，并能将编码器和 Motor 独立迁移到下一阶段。

### 具体实施方案

1. **配置三条输入路径。** 在 `ConfigurableActorCritic.config_update` 已接收的 `observation_slices` 中绑定技能字段。示例 actor 用命名子网络 `g_p` 读取特权字段，`g_g` 读取调用方提供的技能向量，Motor 按本体、指令、`g_p` 输出、`g_g` 输出的顺序拼接输入。动作宽度沿用环境提供的 `action_dim`。
2. **检查字段绑定。** 在网络构建时解析切片与输入宽度。用两个环境分别传入 `[1,0]` 和 `[0,1]`，本体与指令取相同值。给编码器设置可手算的线性权重，通过 `actor_forward_with_outputs` 核对两个编码和最终动作；交换技能字段后只应交换技能编码及其下游结果。
3. **定义模块迁移边界。** 沿用 `export_module_artifacts` 和 `save_module_artifacts`，分别保存两个编码器和 Motor。对需要跨阶段复用的工件补充输入字段顺序、编码宽度和动作约定，加载时与目标配置核对。旧工件继续走已有加载路径；当新配置依赖旧工件未记录的语义时，由配置显式给出对应关系。
4. **接入下一阶段配置。** 同一进程切换阶段时使用同名继承，新进程使用导出的工件构建相同网络。用同一组观测比较两条路径的中间输出和动作；再交换两个同宽输入的语义顺序，确认可在装配阶段定位到不兼容的模块。

### 完成标准

用两种 one-hot 输入和已知权重验证编码进入正确分支；固定输入下，工件重新装载前后 Motor 输出一致。字段或动作维度不兼容时在构建阶段给出明确错误。

## 七、阶段 2：技能选择、残差与时序输出

### 阶段目标

支持在冻结的 Motor 上组合技能选择与残差动作，使算法能从同一回合的相邻步输出计算平滑约束。

### 具体实施方案

1. **装配选择器与动作分支。** 加载阶段 1 的 `g_p`、`g_g`、Motor 并冻结参数。`g_e` 使用前置扩展 B 的六邻域编码器处理扫描高度与有效位。Skill MLP 接收本体、指令、特权编码和扫描编码。按命名输出或现有切片分别取得技能向量和 `action_dim` 宽的残差；技能向量送入 `g_g`，最后用 `Add` 合并 Motor 输出与残差，再建立动作分布。
2. **一次前向取得辅助量。** 在线路径复用 `forward_with_outputs`。在 `ConfigurableNetwork` 的显式状态序列路径按名称收集各步输出并沿时间维堆叠，将技能向量、基础动作和残差与最终动作一同交给调用方。沿用 `forward_sequence` 现有默认返回形式；辅助输出和动作共享同一次 GRU 状态推进。
3. **保留可求导的相邻残差。** 在更新时对连续观测片段重算残差，以回合边界和前驱是否存在构造有效对掩码。小批次若从回合中段开始，可多取一个前驱步作为上下文；缺失前驱的首项标为无效。将有效对和残差交给 PPO 的可选辅助目标入口，采集期间保存的脱图张量仅供对照。
4. **用已知序列定位错位。** 一维残差取 `[1,3,8,9]`，第三步为新回合首帧，有效差值应为 `2` 和 `1`。再加入第二个环境并打乱环境顺序，复核同一结果。单独从 Motor 输出反传到技能分支，检查冻结权重和可训练输入两侧的梯度。

### 完成标准

残差置零时输出等于基础动作；使用手算序列核对相邻残差项，覆盖并行环境和回合边界。用一次反向传播验证冻结 Motor 的参数无梯度，梯度可经过 Motor 的输入到达选择器。

## 八、阶段 3：教师标注、学生执行与序列重放

### 阶段目标

让执行动作与教师标注可分别指定，在序列重放时保持标签对齐，并支持学生独立推理。

### 具体实施方案

1. **构建教师与学生视图。** 教师使用特权字段与干净扫描。学生只接收本体、指令、同帧含噪扫描和有效位。两路扫描沿用同一种六邻域编码模块，各自绑定其观测字段。为每次采集保留实际学生输入，重放直接读取该样本。Belief Encoder 的循环状态按环境维护，其两个命名输出分别与教师的特权编码和干净扫描编码对齐。
2. **拆开执行与标注。** 通过策略组合与算法注册入口选择执行者。教师执行时从同一次教师前向取动作和标签；学生执行时用冻结教师对动作执行前的同一状态标注。学生 PPO 模式同时记录学生采样动作及该分布的旧对数概率。三种用法都沿用 runner 的一次环境步进。
3. **将标签送到小批次。** 在 `RolloutStorage.add` 到 `RolloutBatch` 之间按需携带教师动作、两路重构目标和有效位。平坦批次共用同一扁平索引，循环批次共用同一环境选择和时间片段。更新时从片段初始状态重算学生输出，标签保持脱图；动作回归与两路重构可分别读取所需字段。
4. **核对时序和独立推理。** 让教师和学生替身输出不同动作，并用环境号、时间步编码标签。分别检查执行者切换、采集后打乱和局部 reset 的结果。导出学生编码器、循环模块和动作头，在新策略实例中仅凭学生字段重放同一片段，与组合策略中的学生输出逐步比较。

### 完成标准

用输出可区分的教师和学生替身验证三种用法。检查送往环境的动作来源、标签与样本的对应关系，以及 PPO 轨迹中的动作与旧对数概率是否来自同一执行策略。在线单步与带重置掩码的序列重放一致。仅装载学生工件、仅传入部署字段时可独立推理。

## 九、阶段 4：基于转移的在线隐变量校正

### 阶段目标

让每个环境根据已执行动作的反馈更新隐变量，供下一步决策使用，同时保留原始估计作为对照。

### 具体实施方案

1. **组合预测器与校正器。** 在策略层按环境保存当前本体状态、指令、初始估计 `z0` 和当前估计 `zk`。由配置指定待校正分量及特权监督对应的字段和时刻。预测器读取当前状态、指令和估计，校正器输出与待校正分量等宽的均值、对数方差，两者单独命名供后续目标读取。
2. **按环境步进顺序更新。** 在 `act` 时保存当前估计、下一帧预测和送往环境的动作；在 `process_transition` 收到 `transition_next_obs` 后计算预测误差，把误差与该步的上下文送入校正器。将修正后的估计留给下一次决策。评估或播放路径也须在步进后传递反馈，先核对各入口，再补齐缺少的调用。
3. **对齐监督与两路样本。** 复用 `RolloutTensors.next_obs`、`terminated` 和 `truncated`，按需将对应字段传至小批次。为使用原始估计和校正估计的轨迹标注来源，各自保存执行动作与状态缓存。用带时间编号的特权标签检查重排后预测、误差、残差分布与目标仍属于同一转移。
4. **处理终止与恢复。** 先消费已执行动作对应的末帧，再清除结束环境的预测和估计；缺失可用末帧时屏蔽该条监督。用两环境、两步序列分别制造终止和截断，仅重置其中一行。若检查点恢复的是同一环境轨迹，则一并恢复校正状态；若环境重新开始，则以新回合的初始估计启动。

### 完成标准

用固定预测器、校正器和两步转移逐项验证更新值与发生时刻；改变下一帧只影响后续决策。并行运行两路估计，检查缓存独立、分布输出和样本标识正确。终止和截断时正确处理末帧并清除相应环境历史。

## 十、阶段 5：主动探测扩展点

### 阶段目标

验证外部探测策略能读取隐变量估计、接管动作并获得反馈，随后将控制交回运动策略。

### 具体实施方案

1. **复用已有角色接口。** 将运动策略和返回固定动作的探测替身接入阶段 3 的执行者选择。探测调用读取阶段 4 输出的当前估计与不确定度，两个执行者使用相同的动作形状、坐标和尺度。切换信号由用例显式提供，便于独立核对切换时刻。
2. **闭合执行反馈。** 用两个环境执行三个时间步，仅在其中一个环境的第二步选择探测动作，第三步恢复运动。逐步记录执行者、送往环境的动作、返回的观测以及更新前后的估计，检查校正器在探测步收到的是实际探测动作，另一个环境继续其原轨迹。
3. **界定扩展所需数据。** 将探测前后的估计、分布参数、动作和有效转移按步提供给外部指标计算方。复用同一序列覆盖探测步后立即终止的情况，检查下一回合的初始估计和执行者。阶段交付记录哪些数据可从既有接口取得，具体信息目标确定后再评审缺少的字段。

### 完成标准

在一段固定转移序列中完成运动、探测、恢复运动的切换，动作来源与校正器收到的执行动作一致；可按步提取计算信息指标所需的数据。探测目标、奖励公式和收益评估由后续实验定义。

## 十一、审核与执行顺序

审核重点是各角色的可见字段、冻结模块的梯度边界、教师标签与执行动作的对应关系，以及校正目标对应的隐变量和时刻。优先复用 rl/policies 下的配置、模块和工件机制，仅在现有接口不能传递必需数据时扩展算法、storage 或 runner。

依次执行前置扩展 A、B、C，再推进阶段 1 至 5。阶段 1 使用前置扩展 C 的拓扑图核对技能条件、编码器和 Motor 的连接。阶段 2 和阶段 3 的扫描分支使用前置扩展 B 的卷积模块。每阶段记录配置样例、接口变更、验证命令及结果，并同步更新进展表。阶段间迁移用固定权重工件验证，各阶段均可在前序模型尚未训练时开发和验收。
