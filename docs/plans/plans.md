# 开发计划总览

<table>
    <tr>
        <th>顺序</th>
        <th>阶段</th>
        <th>内容</th>
        <th>状态</th>
    </tr>
    <tr>
        <td colspan="3">
            <a href="terrain_development_plan_zh.md"><b>随机几何地形</b></a>
        </td>
        <td><b>已完成 10/10</b></td>
    </tr>
    <tr>
        <td>1</td>
        <td>阶段 1</td>
        <td>统一契约、确定性生成及平地基线</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>2</td>
        <td>阶段 2</td>
        <td>MuJoCo 地形仿真链路</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>3</td>
        <td>阶段 3</td>
        <td>任务信号适配与首轮训练验证</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>4</td>
        <td>阶段 4</td>
        <td>地形独立／联合课程采样、MuJoCo 状态恢复及固定场景评估回放</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>5</td>
        <td>扩展 A：MuJoCo</td>
        <td>地面与足端滑动摩擦倍率随机化，接入课程、检查点与评估</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>6</td>
        <td>阶段 5</td>
        <td>Isaac Sim 地形链路及课程、恢复与评估接入</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>7</td>
        <td>扩展 A：Isaac</td>
        <td>摩擦随机化及对应状态恢复、评估验证</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>8</td>
        <td>扩展 B</td>
        <td>台阶地形、正负斜率、随机踏面宽度与自动级数</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>9</td>
        <td>扩展 C</td>
        <td>斜坡地形从中央向外围单调升降</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>10</td>
        <td>阶段 6</td>
        <td>跨后端验收、性能与交付</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td colspan="3">
            <a href="terrain_sensor_development_plan_zh.md"><b>足端地形感知</b></a>
        </td>
        <td><b>已完成 6/6</b></td>
    </tr>
    <tr>
        <td>1</td>
        <td>阶段 1</td>
        <td>状态管理与平地基线：构建 <code>SimulatorStateManager</code> 和足端扫描 term，验证采样契约与配置</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>2</td>
        <td>阶段 2</td>
        <td>机身传感器安装点资产：ANYmal C 与 Go1 的 MJCF、USD 安装点及窗口验收</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>3</td>
        <td>阶段 3</td>
        <td>参考平面蜂窝迁移与平地复验：安装点映射、逐足转向、射线契约与测试迁移</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>4</td>
        <td>阶段 4</td>
        <td>双后端地形扫描与训练集成：MuJoCo 批量求交、Isaac GPU 批量求交、PPO 短训与吞吐基线</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>5</td>
        <td>扩展 A</td>
        <td>采集时序与缓存：独立采样频率、延迟、逐环境缓存与重置恢复</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>6</td>
        <td>阶段 5</td>
        <td>性能与交付：双后端训练吞吐与资源用量、小规模感知链路性能、示例配置和验收脚本</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td colspan="3">
            <a href="policy_architecture_development_plan_zh.md"><b>策略架构开发</b></a>
        </td>
        <td><b>已完成 2/8</b></td>
    </tr>
    <tr>
        <td>1</td>
        <td>前置扩展 A</td>
        <td>建立现有策略接口的兼容性基线，核对观测字段、网络输出与检查点恢复</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>2</td>
        <td>前置扩展 B</td>
        <td>支持蜂窝扫描的逐足六邻域卷积、有效位处理和地形特征导出</td>
        <td>已完成</td>
    </tr>
    <tr>
        <td>3</td>
        <td>前置扩展 C</td>
        <td>从策略 YAML 生成 Actor 和 Critic 的网络拓扑图</td>
        <td>待实施</td>
    </tr>
    <tr>
        <td>4</td>
        <td>阶段 1</td>
        <td>支持技能条件输入、编码器和 Motor 组合及工件导出</td>
        <td>待实施</td>
    </tr>
    <tr>
        <td>5</td>
        <td>阶段 2</td>
        <td>支持冻结技能模块、残差动作和时序辅助输出</td>
        <td>待实施</td>
    </tr>
    <tr>
        <td>6</td>
        <td>阶段 3</td>
        <td>支持执行者与标注者切换、序列标签对齐及学生独立推理</td>
        <td>待实施</td>
    </tr>
    <tr>
        <td>7</td>
        <td>阶段 4</td>
        <td>支持基于转移的隐变量更新、分布输出与并行状态隔离</td>
        <td>待实施</td>
    </tr>
    <tr>
        <td>8</td>
        <td>阶段 5</td>
        <td>核对探测动作、执行反馈与信息指标所需扩展点</td>
        <td>待细化</td>
    </tr>
    <tr>
        <td></td>
        <td></td>
        <td></td>
        <td></td>
    </tr>
</table>

顺序按各自计划计算。验收标准和验证结果见计划正文。
