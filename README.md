# Genesis World · Unitree Go2 强化学习训练复现与实验

在单张 8GB 消费级显卡（Windows）上用 [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world)
从零训练 Unitree Go2 四足行走策略，并完成 4 组共 13 次实验。

**单次训练 2–3 分钟收敛、零摔倒、速度跟踪误差 1–4%。**

![Go2 行走](sandbox/renders/go2_walk.gif)

> 上图为训练好的策略在 Genesis World 中的实际行走（离屏相机渲染，
> 由 [sandbox/render_go2.py](sandbox/render_go2.py) 生成）。

---

## 结果一览

| 指标 | 数值 |
|---|---|
| 训练收敛 | 2048 环境 × 300 轮，约 2.8 分钟；末 20 轮 reward 变异系数 0.1% |
| 走路表现 | 10 秒零摔倒，平均速度 0.541 m/s（目标 0.5），位移 5.25 m |
| 姿态稳定 | 最大横滚 / 俯仰 2.3° / 4.3°（摔倒阈值 10°，余量 2 倍） |
| 训练吞吐 | 5.4 万 → 20.8 万 steps/s（512 → 4096 环境） |
| 显存 | 4096 并行环境未 OOM |
| 累计消耗 | 13 次训练、约 31 分钟 GPU、约 1.2 亿仿真步 |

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

# 2. 训练
$py = ".\.venv\Scripts\python.exe"
& $py sandbox\run.py train -b 2048 --max-iterations 300 -e it300

# 3. 量化评测（无头）
& $py sandbox\eval_headless.py -e it300 --ckpt 299 --steps 500

# 4. 渲染成视频（离屏相机，不开窗口）
& $py sandbox\render_go2.py -e it300 --ckpt 299 --steps 400

# 5. 可视化窗口（需要桌面）
& $py sandbox\run.py eval -e it300 --ckpt 299
```

---

## 实验报告

| 报告 | 内容 |
|---|---|
| [阶段总结](sandbox/experiments/2026-12-03-go2-summary.md) | 全部实验的汇总、5 条主要发现、推荐配置、局限 |
| [基线训练](sandbox/experiments/2026-12-03-go2-baseline-2048.md) | 完整训练曲线与量化评测 |
| [并行度 scaling](sandbox/experiments/2026-12-03-go2-scaling.md) | 512/1024/2048/4096 环境的吞吐与收敛对比 |
| [种子与轮数](sandbox/experiments/2026-12-03-go2-layer1.md) | 种子方差、训练轮数预算、奖励与行为质量的关系 |

---

## 五条主要发现

1. **单卡上加环境数换不到更短的训练时间。** 4096 环境吞吐是 512 的 3.89 倍，但达到同等质量的
   墙钟时间都在 100 秒量级——两份效应互相抵消。批量影响的是显存和最终质量上限，不是速度。

2. **批越小，样本效率越高。** 达到同一质量阈值需要 1.46 M（512 环境）到 7.57 M（4096）样本，差 5.2 倍。

3. **没有多种子的对照结论默认不可信。** 3 个种子下速度跟踪奖励的标准差 0.079、极差 0.175，
   足以吞掉任何更小的配置差异。本文档早期"4096 比 2048 好"的判断因此被推翻。

4. **训练奖励不能代表行为质量。** 训练 300 轮比 101 轮的总奖励高 47%，但训练奖励里的
   `tracking_lin_vel` 反而从 0.820 掉到 0.618——而独立评测显示速度误差从 0.041 降到 0.019 m/s，
   实际表现**好了一倍**。原因是该奖励惩罚瞬时平方误差，而非均值偏差。

5. **放宽姿态正则项能把速度误差减半，但训练更抖。** `similar_to_default` 从 -0.1 调到 -0.02，
   速度误差 0.012 → 0.006 m/s（n=3），但训练曲线的变异系数从 2.6% 涨到 14.1%。

---

## 目录结构

```
sandbox/
├── run.py                     训练 / 评测 / 后空翻的统一入口
├── gs_patch.py                Windows 兼容补丁（缓存路径 + 退出噪音）
├── eval_headless.py           无头量化评测：均速、误差、姿态角
├── render_go2.py              离屏相机渲染：mp4 + 关键帧
├── train_reward_variant.py    奖励权重重调（不改上游仓库）
├── summarize_scaling.py       多实验指标汇总
├── summarize_layer1.py        种子 / 轮数 / 样本效率汇总
├── experiments/               4 份实验报告
└── renders/                   训练结果的渲染视频与关键帧
notes/
├── genesis-windows-setup.md   Windows 安装踩坑记录（5 个坑）
└── genesis-quickstart.md      引擎心智模型：五步 API、PD 控制、并行环境
```

---

## 已知局限

- 只有 3 个种子，给不出可靠置信区间
- 评测是单次 10 秒 rollout，评测本身的方差未估计
- 墙钟时间含约 60 秒的 kernel 编译
- 只测了固定速度直走一个任务
- 笔记本显卡存在热降频

完整清单见[阶段总结](sandbox/experiments/2026-12-03-go2-summary.md)第六节。

---

## 说明

这是一次**复现 + 消融**，不是 SOTA。所有实验基于官方 `examples/locomotion` 的默认配置，
改进幅度是 1–2% 量级。价值在于过程：环境搭建、实验设计、以及**两次推翻自己的结论**。

## 许可

本项目代码以 [MIT License](LICENSE) 发布。

Genesis World 本体为 Apache 2.0，本仓库不包含其源码（`sandbox/genesis-world/` 被 `.gitignore` 排除）。

## 致谢

- [Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world)（Apache 2.0）
- [rsl-rl](https://github.com/leggedrobotics/rsl_rl)（PPO 实现）
- 上游 PR [#3988](https://github.com/Genesis-Embodied-AI/genesis-world/pull/3988) 修复了 ImGui 字体断言
