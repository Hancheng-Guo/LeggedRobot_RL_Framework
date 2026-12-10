# 2. Runner 配置

[开发者手册目录](guide.md) · [项目首页](../README.md)

以下配置路径和命令均以项目根目录为基准。

`configs/runners/*.yaml`：

```yaml
rollout_length: 256                # 必填，单次更新前每个环境采样步数
rollout_length_history_size: 50    # 默认 50，统计平均 episode 长度的历史数量
callbacks:
  - progress_bar                   # 无参数写法
  - keyboard_interrupt
  - logging:
      log_interval: 1
  - checkpoint:
      save_iter_interval: 100
      directory_name: checkpoints
      save_on_train_end: false
```

回调可写成字符串（使用默认参数），也可写成仅含一个回调名的映射。

## 2.1 全部回调

| 回调 | 参数 |
|---|---|
| `progress_bar` | `width=30`，`refresh_interval=0.2` 秒 |
| `keyboard_interrupt` | 无参数；在交互终端按 Ctrl+X，请求在本次更新结束后停止训练 |
| `logging` | `log_interval=1` |
| `checkpoint` | `save_iter_interval=100`，`directory_name="checkpoints"`，`save_on_train_end=false` |
| `adaptive_learning_rate` | 必填 `monitor`、`allowed_range: [lower, upper]`、`factor`；可选 `min_learning_rate=null`、`max_learning_rate=null`、`buffer_len=10` |
| `early_stopping` | 必填 `monitor`、`max_no_improve_iters`、`mode: min\|max`、`min_delta`；可选 `warmup_iters=0` |
| `tensorboard` | 见下例 |

```yaml
- tensorboard:
    log_dir: tensorboard
    step_log_interval: 10
    distribution_step_interval: 10000
    flush_secs: 10
    initial_load_timeout: 600.0
    max_reload_threads: 4
    step_metrics:
      "reward": [value]
      "reward/*": [mean]
      "termination/*": [mean]
      "command/*": [histogram]
```

step_metrics 的键可以是指标全名或通配模式。记录标量（包括只有一个元素的张量）用 `value`；对于逐环境张量，选用 `mean`、`std`、`min`、`max` 或 `histogram`。例如要比较各环境的跟踪表现，可以把 `"reward/*": [mean]` 改为 `"reward/*": [mean, std]`，在 TensorBoard 中同时观察均值和离散程度。

同一指标匹配到的规则会合并。`value` 必须单独使用。`multiline_count` 和 `multiline_share` 可以同时配置，`multiline_value` 用于上报已经算好的分组数值。一个指标的多折线与直方图互斥。直方图沿用完整指标名，例如 `curriculum/locomotion/learning_progress`。

对于地形类别、难度等按候选计数的离散指标，`multiline_count` 在 **Scalars** 中生成 `/count` 次数图，`multiline_share` 生成 `/share` 占比图。占比等于候选次数除以同一窗口内所有候选的总次数。MuJoCo 和 Isaac Sim runner 默认启用次数图：

```yaml
step_metrics:
  "randomization/terrain/category": [multiline_count]
  "randomization/terrain/difficulty": [multiline_count]
```

子 run 以 `母run名_指标名_候选值` 命名，例如 `stage_000_randomization_terrain_category_plane`。指标名中的 `/` 在 run 名里显示为 `_`，Unicode 字符、下划线、方括号和中间的空格直接保留。同一指标的子 run 共用图名，各显示一条线。配置 `[multiline_count, multiline_share]` 可以同时查看两张图。

横轴是训练步数。`distribution_step_interval` 同时设置直方图和多折线的写入周期。多折线从收到候选数据后开始，只在训练步数达到窗口长度的整数倍时写点。`multiline_count` 和 `multiline_share` 汇总每个窗口的次数，空窗口记 `0`。`multiline_value` 写入边界处最新的一组值，没有新值时沿用上一组。训练在窗口中途结束时，多折线到上一个边界为止，直方图补写末段。

MuJoCo 和 Isaac Sim runner 默认用 `"curriculum/*/axes/*/probability": [multiline_value]` 显示课程各轴的采样概率。例如 `curriculum/locomotion/axes/terrain_category/probability` 中每个地形类别一条线，连续命令轴中每个课程区间一条线，区间标签写成 `[0,0.25]`。

训练结束后，可用 `python -m tools.launch_tensorboard` 打开已有记录。

如需按直方图查看分布，可以把该指标的配置改为 `[histogram]`。如需查看累计占比和样本数，可在 `step_metrics` 中为 `randomization/terrain/category/*`、`randomization/terrain/difficulty/*` 和 `randomization/terrain/assignment_count` 配置 `[value]`。

自适应学习率的 monitor 需匹配一个支持的指标：`rollout/approx_kl`、`rollout/clip_fraction` 或 `rollout/entropy`。以示例 Runner 的 approx_kl 为例，窗口均值超过上限时学习率乘以 factor，低于下限时除以 factor。两个边界须递增，factor 须在 0 与 1 之间。

## 2.2 播放时的速度追踪图

Runner 配置中的可选 `playback` 列表定义视频右侧的追踪图，每项把 `info` 中的一个目标指令与一个状态分量对应起来：

```yaml
playback:
  - target: "command/lin_vel_x"
    measured: "state/base_lin_vel_body[0]"
    label: "X linear velocity (m/s)"
    limits: [-2.8, 2.8]
  - target: "command/lin_vel_y"
    measured: "state/base_lin_vel_body[1]"
    label: "Y linear velocity (m/s)"
    limits: [-0.8, 0.8]
  - target: "command/ang_vel_z"
    measured: "state/base_ang_vel_body[2]"
    label: "Z angular velocity (rad/s)"
    limits: [-2.0, 2.0]
```

`target` 必须是 `command/` 开头的 `info` 键；`measured` 使用 `state/<name>[index]` 形式。`label` 是图标题，`limits` 是纵轴下限和上限。各图按列表顺序横向排列。曲线分别表示目标值、原始实测值和实测值的滑动平均。

若替换了任务中的 command，请同步更新 playback 的 target。可先录一段短视频，检查目标和实测曲线的方向、分量及纵轴范围。
