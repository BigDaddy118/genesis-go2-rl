# Genesis World · Unitree Go2 强化学习训练复现与实验

在单张 8GB 消费级显卡（Windows）上用 [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world)
从零训练 Unitree Go2，先复现官方行走策略，再改造成**速度跟踪**任务并完成完整消融。

**六条速度指令（直走 / 快走 / 后退 / 横移 / 转向 / 斜走）平均跟踪误差 0.039，零摔倒。**

![Go2 五种动作](sandbox/renders/aw08_commands.gif)

> 速度跟踪策略：直走 0.5 → 快走 1.2 → 后退 0.6 → 横移 0.3 → 转向 0.8 rad/s，每段 3 秒。
> 左上角是该段的指令与实测速度（单位 m/s，转向为 rad/s）。

---

## 结果一览

| 指标 | 数值 |
|---|---|
| 速度跟踪 | 6 条指令平均误差 **0.039 ± 0.003**（3 个种子） |
| 转向 | **0.78 rad/s**（目标 0.8，达成 97.5%） |
| 后退 | −0.58 m/s（达成 97%），5 秒退 2.92 米，航向漂移仅 0.1° |
| 零指令 | 精确静止（+0.001 m/s） |
| 指令突变 | 5/5 稳定，平均 **0.50 秒**；过渡期峰值姿态 5–6°（摔倒阈值 10°） |
| 空间边界 | 6 条边界/组合指令达成率 80–94%，零摔倒 |
| 训练成本 | 2048 环境 × 800 轮，约 **5.6 分钟**；4096 并行环境未 OOM |
| 累计 | 23 次训练、约 80 分钟 GPU 时间 |

---

## 环境

- Windows 11 + NVIDIA RTX 5060 Laptop (8GB)，驱动 621.40
- Python 3.14.7 · PyTorch 2.13.0+cu130 · genesis-world 1.5.0 · rsl-rl-lib 6.0.0

在 Windows 上从零安装 Genesis World 会遇到 5 个非教科书式的问题
（`ensurepip` 被拦、pip 下载失败、`C:/quadrants_cache` 不可写、缺 `imgui-bundle`、ImGui 字体断言），
每个的根因和修法都记在 [notes/genesis-windows-setup.md](notes/genesis-windows-setup.md)。

---

## 快速开始

```powershell
# 1. 环境（详见 notes/genesis-windows-setup.md）
python -m venv --without-pip --system-site-packages .venv
python -m pip --python .venv\Scripts\python.exe install genesis-world "rsl-rl-lib>=5.0.0" imgui-bundle
git clone --depth 1 https://github.com/Genesis-Embodied-AI/genesis-world.git sandbox/genesis-world

# 2. 训练速度跟踪策略（最优配置：转向奖励权重 0.8）
$py = ".\.venv\Scripts\python.exe"
& $py sandbox\train_ang_weight.py --w-ang 0.8 -b 2048 --max-iterations 800 -e aw08-seed1

# 3. 逐指令评测（每条重复 3 次给方差）
& $py sandbox\eval_commands.py -e aw08-seed1 --ckpt 799 --repeat 3

# 4. 指令突变测试（遥控工况）
& $py sandbox\eval_switch.py -e aw08-seed1 --ckpt 799

# 5. 渲染五动作演示（离屏相机，不开窗口）
& $py sandbox\render_commands.py -e aw08-seed1 --ckpt 799 --tag aw08

# 6. 可视化窗口（需要桌面）
& $py sandbox\run.py eval -e aw08-seed1 --ckpt 799
```

---

## 实验报告

| 报告 | 内容 |
|---|---|
| [阶段总结（第 1 层）](sandbox/experiments/2026-12-03-go2-summary.md) | 环境搭建、基线复现、并行度 scaling、种子与轮数的汇总 |
| [基线训练](sandbox/experiments/2026-12-03-go2-baseline-2048.md) | 固定速度任务的完整训练曲线与量化评测 |
| [并行度 scaling](sandbox/experiments/2026-12-03-go2-scaling.md) | 512/1024/2048/4096 环境的吞吐、收敛、样本效率对比 |
| [种子与轮数](sandbox/experiments/2026-12-03-go2-layer1.md) | 种子方差、训练轮数预算、奖励与行为质量的关系 |
| **[第 2 层：速度跟踪](sandbox/experiments/2026-12-05-go2-layer2.md)** | 任务改造、两个假设检验、权重扫描、鲁棒性收尾（12 节） |

---

## 主要发现

1. **单卡上加环境数换不到更短的训练时间。** 4096 环境吞吐是 512 的 3.89 倍，但达到同等质量的
   墙钟时间都在 100 秒量级——两个效应互相抵消。批量影响的是显存和最终质量上限，不是速度。

2. **训练奖励不能代表行为质量。** 训练 300 轮比 101 轮的总奖励高 47%，但训练奖励里的
   `tracking_lin_vel` 反而从 0.820 掉到 0.618——而独立评测显示速度误差从 0.041 降到 0.019 m/s。
   奖励量级随任务变简单而升高，**跨任务比较毫无意义**。

3. **训练分布外的指令不会被"做差"，而是被映射成最近的已知行为。** 固定速度策略被要求后退时，
   实测是 **+0.10 m/s——朝反方向走**；被要求横移时，它走成了前进；被要求"站住"时，
   它以 0.33 m/s 继续走。四种指令、四种错误，同一个机制。

4. **能力瓶颈由奖励权重的相对比例决定，而非物理参数。** 提高 `action_scale` 想改善转向，
   结果转向从 0.58 掉到 0.32 rad/s（否决）；把 `tracking_ang_vel` 权重从 0.2 提到 0.8，
   转向升到 0.78 rad/s，且整体误差同时改善。

5. **两点定曲线几乎总是错的。** 只测权重 0.2 和 0.5 得出"转向变好必然牺牲平移"；
   补测 0.8 后发现它在所有指令上更好。这个错误在项目里犯了三次。

6. **没有多个种子的对照结论默认不可信，而且要先开确定性算法。**
   同一 seed 跑两次曾相差 10%；开启 `use_deterministic_algorithms=True` 后两次训练逐位一致，
   且无速度代价。

---

## 目录结构

```
sandbox/
├── run.py                     训练 / 评测 / 后空翻的统一入口
├── gs_patch.py                Windows 兼容补丁（缓存路径 + 退出噪音）
├── eval_headless.py           无头量化评测：均速、误差、姿态角
├── eval_commands.py           逐指令评测（--repeat 给方差，--boundary 测边界）
├── eval_switch.py             指令突变测试（遥控工况）
├── render_go2.py              离屏相机渲染：mp4 + 关键帧
├── render_commands.py         脚本化五种动作演示 + 带标签视频 + 拼图
├── train_velocity_tracking.py 任务改造：固定速度 → 速度跟踪
├── train_ang_weight.py        奖励权重重调（最终配置 w=0.8）
├── train_action_scale.py      动作幅度对照实验
├── train_deterministic.py     确定性模式复现性测试
├── summarize_scaling.py       多实验指标汇总
├── summarize_layer1.py        种子 / 轮数 / 样本效率汇总
├── experiments/               5 份实验报告
└── renders/                   渲染结果：视频、GIF、对比图
notes/
├── genesis-windows-setup.md   Windows 安装踩坑记录（5 个坑）
└── genesis-quickstart.md      引擎心智模型：五步 API、PD 控制、并行环境
```

---

## 已知局限

- 早期实验多为单种子；`w=0.8` 这个最终配置有 3 个种子确认，但权重扫描的其它点仍是单种子
- 训练未完全收敛（800 轮时每 100 轮仍 +0.6）
- 评测噪声的标准差为 0.002–0.012，小于 0.02 的差异不可信
- 只测了平地、无地形、无域随机化——离 sim2real 还有距离
- 笔记本显卡存在热降频

完整清单见[第 2 层报告](sandbox/experiments/2026-12-05-go2-layer2.md)的"局限"一节。

---

## 说明

这不是 SOTA。任务、网络、超参都基于官方 `examples/locomotion`，改动只在奖励权重与命令范围。
价值在于过程：**两个假设（一个被否决、一个被确认）、三次推翻自己的结论、以及每次推翻都留有记录。**

## 许可

本项目代码以 [MIT License](LICENSE) 发布。

Genesis World 本体为 Apache 2.0，本仓库不包含其源码（`sandbox/genesis-world/` 被 `.gitignore` 排除）。

## 致谢

- [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world)（Apache 2.0）
- [rsl-rl](https://github.com/leggedrobotics/rsl_rl)（PPO 实现）
- 上游 PR [#3988](https://github.com/Genesis-Embodied-AI/genesis-world/pull/3988) 修复了 ImGui 字体断言
