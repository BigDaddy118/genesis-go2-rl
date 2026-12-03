# Genesis World 快速上手

> 记录于 2026-12-03 · 对应版本 v1.5.0 · 官方文档 <https://genesis-world.readthedocs.io/en/latest/>
> 定位：**沙盒，不是主线**。跑通即可，用来建立"仿真是什么"的心智模型。

## 平台支持（官方明确）

Genesis World **原生支持 Windows**，不需要 Linux/WSL。官方支持矩阵：

| OS | GPU | GPU 仿真 | CPU 仿真 | 交互窗口 | 离屏渲染 |
|---|---|:---:|:---:|:---:|:---:|
| Linux | NVIDIA / AMD | ✅ | ✅ | ✅ | ✅ |
| **Windows** | **NVIDIA / AMD** | **✅** | **✅** | **✅** | **✅** |
| macOS | Apple Silicon | ✅ | ✅ | ✅ | ✅ |

- Python 要求 `>=3.12,<3.15`
- "Linux + CUDA 显卡性能最好"，但 Windows 不是残废版
- AMD ROCm 在 Windows 上仍是实验性，可能不稳
- 后端解析顺序：CUDA → AMD → Metal → CPU；`gs.gpu` 没卡时自动退回 CPU 并告警

---

## 一、心智模型：任何 Genesis 程序都是这五步

```
init  →  Scene  →  add_entity  →  build  →  step
```

| 步骤 | 干什么 | 关键点 |
|---|---|---|
| `gs.init(backend=...)` | 初始化引擎，选后端 | 全局只调一次；`gs.cpu` / `gs.cuda` / `gs.gpu`（自动选） |
| `gs.Scene(...)` | 建场景，装所有物体、相机、光源 | 默认无窗口；要看得见就 `show_viewer=True` |
| `scene.add_entity(morph)` | 加物体。`morph` = 几何 + 初始位姿 | 返回 entity 本身，用它的方法驱动 |
| `scene.build()` | **必须显式调用**。分配显存、编译 kernel | 第一次很慢；`n_envs=` 也在这里传 |
| `scene.step()` | 推进一个 `dt` | 你自己写循环，**没有内置的训练器** |

**最重要的认知**：Genesis 是**引擎**，不是**框架**。
它只负责"把世界推进一帧"，策略、采样、梯度、训练循环，全部要你自己写。
（这一点和 LeRobot 正相反——LeRobot 给你现成的训练和评测脚本。）

---

## 二、最小程序（15 行）

```python
import genesis as gs

gs.init(backend=gs.cpu)

scene = gs.Scene()                          # 默认无窗口

plane = scene.add_entity(gs.morphs.Plane())
franka = scene.add_entity(
    gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"),
)

scene.build()
for i in range(1000):
    scene.step()
```

> `xml/franka_emika_panda/panda.xml` 是**相对路径**，Genesis 会在 `genesis/assets` 里找。
> 想看到画面：`gs.Scene(show_viewer=True)`。

---

## 三、让机械臂动起来：PD 控制

Genesis 不给你"高级控制器"，给你的是**关节级的 PD 控制**：

```python
import numpy as np
import genesis as gs

gs.init(backend=gs.cpu)

scene = gs.Scene(
    sim_options=gs.options.SimOptions(dt=0.01),
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(0, -3.5, 2.5),
        camera_lookat=(0.0, 0.0, 0.5),
        camera_fov=30,
    ),
    show_viewer=True,
)

plane = scene.add_entity(gs.morphs.Plane())
franka = scene.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
scene.build()

names = [f"joint{i}" for i in range(1, 8)] + ["finger_joint1", "finger_joint2"]
dofs = [franka.get_joint(n).dofs_idx_local[0] for n in names]

# 三个必须先设的东西：刚度 kp、阻尼 kv、力矩上限
franka.set_dofs_kp(kp=np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]),
                   dofs_idx_local=dofs)
franka.set_dofs_kv(kv=np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]),
                   dofs_idx_local=dofs)
franka.set_dofs_force_range(
    lower=np.array([-87, -87, -87, -87, -12, -12, -12, -100, -100]),
    upper=np.array([87, 87, 87, 87, 12, 12, 12, 100, 100]),
    dofs_idx_local=dofs,
)

target = np.array([1, 1, 0, 0, 0, 0, 0, 0.04, 0.04])
for i in range(1000):
    franka.control_dofs_position(target, dofs)   # 给目标位置，PD 环算力矩
    scene.step()

    # 想看点东西的话：
    # print(franka.get_dofs_position(dofs))
```

**要点**：
- `kp` 太小 → 掉下来；太大 → 抖到发散；`kv` 和 `kp` 大概是 1:10 量级
- `force_range` 是力矩限幅，不设可能数值爆炸
- 还有 `control_dofs_velocity` / `control_dofs_force`，可以混用（前者管某个关节，后者管剩下的）

---

## 四、它相对 MuJoCo 的核心卖点：`n_envs`

```python
gs.init(backend=gs.gpu)          # 必须 GPU 后端
# ... 场景和物体照旧 ...
B = 20
scene.build(n_envs=B, env_spacing=(1.0, 1.0))   # 一行变成 20 个并行环境
```

一旦 `n_envs > 0`，**所有状态量都多出一个前导 batch 维度**：

```python
q = franka.get_dofs_position()          # (20, 9)
franka.control_dofs_position(torch.tile(target_tensor, (B, 1)))
```

只想控制其中几个环境：

```python
franka.control_dofs_position(
    position=torch.zeros(3, 9, device=gs.device),
    envs_idx=torch.tensor([1, 5, 7], device=gs.device),
)
```

> 张量尽量建在 `gs.device` 上，避免每步 host↔device 拷贝——大批量时这是主要开销。
> `env_spacing` **只影响可视化**，不改变物理位置。

---

## 五、必踩的坑

| 坑 | 现象 | 处理 |
|---|---|---|
| Python 版本 | 装不上 | 要求 **3.12 ≤ Python < 3.15**；先装 PyTorch 再装 genesis-world |
| 首次 `build()` 极慢 | 等几分钟 | 正常，在 JIT 编译 kernel。**缓存只在正常退出或 Ctrl-C 时写入**（Ctrl-\ 会丢） |
| 场景一改就重编译 | 又等几分钟 | kernel 按场景配置缓存，改物体数量就重算。调试期忍，正式跑再开 `performance_mode=True`（快约 30%，但每次改动重编译） |
| 观感卡顿 | 仿真跑得比真实慢 | 有窗口时默认按实时节奏；`realtime_factor=None` 关掉 |
| URDF 的 base 是自由的 | 机器人自己飞走 | MJCF 自带 base 关节；URDF 要 `fixed=True` |
| 终端刷 FPS | 满屏数字 | `ProfilingOptions(show_FPS=False)` |

---

## 六、和你主线项目的关系（重要）

**值得花的时间：2 小时。** 跑完 `hello_genesis` → `control_your_robot` → `parallel_simulation` 三个教程，
你会真正搞懂四件在 VLA 工作里天天出现的事：

1. **dof 是什么** —— 为什么动作是 7 维 / 9 维而不是"向前走"
2. **PD 控制是什么** —— VLA 输出的动作目标最后怎么变成力矩
3. **dt 和 step** —— 为什么"30Hz 控制频率"是个有意义的说法
4. **batch 维度** —— 为什么 LIBERO 评测算成功率时要跑很多 episode

**不值得花的时间：一周。** 因为它不给你 benchmark 数字，不给你可比较的指标，
你的简历上写不出东西。主线还是 [LIBERO 复现](../project-libero-vla/README.md)。

**判断标准**：如果你已经能用一句话说清"仿真就是一个 while 循环，每步把力和位置积分一次"，
那就可以了，回去干活。

---

## 七、练习（选做，每个 15 分钟）

- [ ] 把 `hello_genesis` 的 `show_viewer` 打开，让机械臂从空中落下
- [ ] 在 `control_your_robot` 里把 `kp` 改成 10，观察它是怎么软塌塌的
- [ ] 在 `parallel_simulation` 里把 `B` 从 20 加到 2000，用 `ProfilingOptions` 看 FPS 怎么变
- [ ] 加载 `gs.morphs.Box(pos=(0, 0, 0.5))` 让机械臂去推它（这就是"操作"的起点）

---

## 八、一个容易混淆的点：Genesis 和 LeRobot 不是竞品

| | Genesis World | LeRobot |
|---|---|---|
| 是什么 | **物理引擎**（世界怎么动） | **学习框架**（怎么训策略） |
| 给你什么 | `scene.step()` | `lerobot-train` / `lerobot-eval` |
| 你要写什么 | 你自己的训练循环 | 改配置、换模型 |
| 底层物理 | 自研（多物理耦合） | MuJoCo（过 LIBERO 等） |

它们的关系是"`Genesis` 可以被当成 `LeRobot` 的一个后端"，而不是"选一个"。
但 **LeRobot 的 LIBERO 用 MuJoCo，不走 Genesis**——所以你现在不需要把两者接起来。
