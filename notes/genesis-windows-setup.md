# Genesis World 在 Windows 上的安装记录

> 实际安装于 2026-12-03 · Windows + RTX 5060 Laptop (8GB) · Python 3.14.7
> 结论：**Genesis 在 Windows 上可用，且能训练 Go2**。下面记录踩到的坑和解法。

---

## 最终环境布局

```
Embodied Intelligence/                 # 工作区
├── .venv/                             # Python 3.14.7，--system-site-packages
│   └── Lib\site-packages\
│       └── sitecustomize.py           # ★ 自动设置缓存环境变量，见坑 3
│                                       #   （复用全局 torch 2.13.0+cu130，不重下 2GB）
├── .qd_cache/                         # Quadrants 编译缓存（含 ptx_cache_sm_120）
├── .gs_cache/                         # Genesis 自己的缓存
├── Genesis.cmd                        # 菜单式启动器（桌面有快捷方式）
└── sandbox/
    ├── genesis-world/                 # 官方仓库，浅克隆
    ├── gs_patch.py                    # 兜底补丁（现在环境变量已覆盖，保留）
    ├── run.py                         # 统一入口：train / eval / backflip
    └── smoke_test2.py                 # 冒烟测试
```

已安装的关键包：
`genesis-world 1.5.0` · `quadrants 1.4.0` · `rsl-rl-lib 6.0.0` · `mujoco 4.1.0` · `tensordict 0.15.6` ·
**`imgui-bundle 1.93.101`**（可视化窗口必需，见坑 4）（共 54 个）

---

## 五个坑（按踩到的顺序）

### 坑 1：`python -m venv` 直接失败

```
Error: Command '[...ensurepip...]' returned non-zero exit status 1
PermissionError: '...\Temp\dsh-XXXX\tmp...\pip-26.2.1-py3-none-any.whl'
```

`ensurepip` 要往临时目录写文件，被沙箱的低完整性级别拦住。

**解法**：跳过 pip 自举，用全局 pip 往 venv 里装。

```powershell
python -m venv --without-pip --system-site-packages .venv
python -m pip --python .venv\Scripts\python.exe install <包名>
```

`--system-site-packages` 让 venv 复用全局的 torch，省下 2GB 下载。

### 坑 2：`pip install` 下载阶段全部失败

```
ERROR: Could not install packages due to an OSError:
[Errno 13] Permission denied: '...\pip-unpack-xxx\genesis_world-1.5.0-py3-none-any.whl.metadata'
```

pip 要下载 PEP 658 的 `.metadata` 附带文件，同样被低完整性级别拦住。
`pip download`、`--no-deps`、换 TEMP 目录都无效。

**解法**：跳出沙箱装（一次提权即可）。如果不想提权，也可以用 `urllib` 手工下载
wheel 再本地安装——但 genesis-world 有 30 个依赖，手工解析不划算。

```powershell
# 需要完整权限
python -m pip --python .venv\Scripts\python.exe install genesis-world "rsl-rl-lib>=5.0.0"
```

### 坑 3：`scene.build()` 抛 `PermissionError: 'C:/quadrants_cache'`

这是最隐蔽的一个。Quadrants 把离线编译缓存默认放在**盘根目录**
`C:/quadrants_cache`，普通权限根本写不了。

**没有环境变量能改它**（扫过 `quadrants_python.cp314-win_amd64.pyd` 里的全部
`QD_*` 变量，只有 12 个，没有缓存路径相关的）。`qd.init()` 的 kwargs 也只作用于
它显式 `configure()` 过的键。

**解法（唯一正确的那一个）**：设置两个环境变量，**必须在 Quadrants 初始化之前**生效。

```powershell
QD_OFFLINE_CACHE_FILE_PATH = <工作区>\.qd_cache
GS_CACHE_FILE_PATH         = <工作区>\.gs_cache
```

为什么有效：`quadrants/lang/misc.py` 的 `qd.init()` 会遍历 `CompileConfig` 的全部属性，
每项都通过 `_EnvironmentConfigurator` 从 `QD_<KEY_UPPER>` 环境变量读取。所以
`QD_OFFLINE_CACHE_FILE_PATH` 是官方支持的入口——它不在 `.pyd` 的字符串表里，
因为变量名是运行时拼出来的（`"QD_" + key.upper()`），扫二进制找不到。

**让它自动生效**：写成 `.venv\Lib\site-packages\sitecustomize.py`。这是 CPython 规定的
启动钩子，每个解释器启动时自动 import，早于任何用户代码，因此覆盖 venv 下的所有入口：
`python script.py`、`gs.exe`、pytest、jupyter，一个都不漏。内容就是两行 `os.environ.setdefault(...)`。

验证方法：跑完之后 `C:\quadrants_cache` 不应该存在，而 `.qd_cache\ptx_cache_sm_120\`
应该出现——那个目录以前在 atexit 阶段报 `Access is denied`，现在也被重定向了。

> 备选（现在已不需要）：在 `gs.init()` 之后改 `CompileConfig.offline_cache_file_path`，
> 这能让 Python 侧缓存生效（实测首次 build 88.9 秒 → 二次 28.7 秒），但**管不到原生侧**的
> PTX 缓存，退出时仍会报错。所以环境变量才是正解，`gs_patch.py` 保留下来只作兜底。

### 坑 4：交互窗口报 `requires the optional 'imgui-bundle' dependency`

```
GenesisException: ImGuiOverlayPlugin requires the optional 'imgui-bundle' dependency.
Install Genesis with the 'render' extras (pip install 'genesis-world[render]').
```

基础安装**不含可视化窗口的依赖**，`imgui-bundle` 被放在 `[render]` 可选依赖里。

**解法**：单独补装这一个包就行，不用装整个 `[render]`（那还会拉 `open3d` 和 `pybind11`，体积大且用不上）。

```powershell
python -m pip --python .venv\Scripts\python.exe install imgui-bundle
```

验证：`Viewer created. Resolution: 1600x1200, refresh_rate: 60` 出现在日志里就算成功。

> 顺带一提：Genesis 启动时会打印带方框字符和 emoji 的 banner。本机控制台是 GBK，
> 那些框线字（`鈺攢鈹€`）会显示成乱码。不影响运行。想干净的话给 `gs.init()` 传
> `theme="raw"`，它会打印纯文本、无框线无 emoji。

### 坑 5：窗口能创建，但首帧渲染时抛 `Unexpected viewer error`

```
[Genesis] [ERROR] GenesisException: Unexpected viewer error.
```

Genesis 的异常钩子只打外层消息，真正原因藏在 `__cause__` 里，要先抓出来：

```python
import traceback
from genesis._main import launch
try:
    launch("urdf/go2/urdf/go2.urdf", backend=None)
except BaseException as e:
    traceback.print_exception(type(e), e, e.__traceback__)
    c = e.__cause__
    while c is not None:
        traceback.print_exception(type(c), c, c.__traceback__)
        c = c.__cause__
```

真实根因：

```
RuntimeError: IM_ASSERT( ... "AddFontDefault() font selection heuristic parameters
changed between load/init time and now. Verify which parameters have changed or
load a default font explicitly!" )   ---   imgui.cpp:11926
```

**真正的根因（上游 PR #3988 的结论）**：ImGui 1.92+ 的 `add_font_default()` 会依据
**style font size（样式字号）** 在位图字体和矢量字体之间二选一，并且要求这个选择在
`AddFontDefault()` 时和首帧时一致。Genesis 加载字体时样式字号还没设，首帧才从字体反推成
18px，启发式两边不一致 → 断言。

**修法（上游官方，已落地本地）**：在 `add_font_default()` **之前**把样式字号设好。

```python
import imgui_bundle

if tuple(map(int, imgui_bundle.__version__.split(".")[:2])) >= (1, 92):
    imgui.get_style().font_size_base = 18.0
font_cfg = imgui.ImFontConfig()
font_cfg.size_pixels = 18.0
io.fonts.add_font_default(font_cfg)
```

**这个修复已于 2026-12-02 合入 main（PR #3988），但 PyPI 最新版仍是 1.5.0（11-23 发布）。**
所以 `pip install genesis-world` 装到的必然还是有 bug 的版本，要等下一个 release。
升级到含修复的版本后，这个本地改动会被覆盖，**而且不需要再打**。

**试过但不对的路子（记录一下，别再走）**：

- 去掉 `size_pixels = 18.0` → 能跑，但字号掉到 13px
- 改用 `add_font_default_vector()` → 能跑且保 18px，但那是绕开启发式，不是修根因
- 只把 `create_renderer` 提前 → 断言照旧复现，顺序不是根因

**两个踩过的假象**：

- **`io.fonts.build()` 在 imgui_bundle 1.93 里不存在**（`ImFontAtlas` 没有这个方法）。
  调用它会抛 AttributeError，而插件的 `try/except` 会**静默降级成"没有面板"**，
  日志只留一行 `Failed to initialize ImGui`。于是"120 帧无异常"是假通过——
  验证时一定要检查 `plugin._available` 是否为 True。
- **`ImFont.font_size` 在 1.93 里改名成了 `legacy_size`**，读字号要用后者。

> 这条已在上游修复（PR #3988，2026-12-02 合入 main），**不用再提 issue**。
> PyPI 1.5.0 尚未包含该修复，等下一个 release 即可；升级后本地这一行改动无需重打。

---

## 验证结果

| 项目 | 结果 |
|---|---|
| `import genesis` | ✅ 4.2 秒 |
| `gs.init(backend=gs.gpu)` | ✅ `cuda:0`，RTX 5060 |
| Go2 URDF 加载 | ✅ 18 dof / 13 link |
| `scene.build()` 首次 | 88.9 秒（编译） |
| `scene.build()` 二次 | **28.7 秒**（缓存命中） |
| 训练吞吐（512 环境） | **~44,000 steps/秒** |
| 小规模训练（512 × 3 轮） | ✅ 103.6 秒，产出 checkpoint |

产物：`logs/go2-walking/` 下有 `cfgs.pkl`、`events.out.tfevents.*`、`model_0.pt`、`model_2.pt`。
18 个 TensorBoard 标量指标全部正常记录。

---

## 常用命令

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"          # 不然中文/emoji 会触发 GBK 编码错误

# 冒烟测试
& $py sandbox\smoke_test2.py

# 小规模训练（调参、验证用）
& $py sandbox\run.py train -b 512 --max-iterations 5

# 正式训练（官方默认：4096 环境 x 101 轮）
& $py sandbox\run.py train

# 看它走
& $py sandbox\run.py eval -e go2-walking --ckpt 100

# 后空翻（官方带预训练权重）
& $py sandbox\run.py backflip -e single -v

# TensorBoard
& $py -m tensorboard.main --logdir sandbox\genesis-world\logs
```

---

## 启动器

工作区根目录下的 `Genesis.cmd` 提供菜单式入口，桌面上有快捷方式 `Genesis World`（指向它）。
菜单项：打开 Go2 窗口 / 演示场景 / 快速训练 / 正式训练 2048 或 4096 / 评测观看 / 后空翻 /
TensorBoard / 冒烟测试 / 打开工作区。

**写 .cmd 里的中文有个硬规矩**（下次自己写会再踩）：

- 文件必须是 **GBK（cp936）编码**，因为本机 `chcp` 默认是 936。
- 行尾必须是 **CRLF**。纯 LF 会让 cmd 把整行切成一条条命令，报
  `'结构' is not recognized as an internal or external command`。
- 不要在 UTF-8 文件里 `chcp 65001`。中途切代码页会让解析器把后面的中文行读歪。

本机的 `pwsh` 其实不存在，`Get-Command pwsh` 为空，只有
`C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`（5.1）。
所以别写 `.ps1` 给它跑——5.1 读无 BOM 的 UTF-8 脚本会把中文弄乱。

## 两个必须记住的注意事项

1. **`go2_train.py` 会用 `shutil.rmtree` 删掉同名日志目录**。做对比实验时每次换
   `-e` 名字，否则上一次的曲线和 checkpoint 全没。

2. **`simulate_action_latency` 在 `go2_env.py` 里是硬编码 `True` 的**，
   `env_cfg` 里那个同名键不生效。想关掉 20ms 延迟模拟做对照，得改源码。

---

## 8GB 显存的边界

- 512 环境：跑得很轻松，44k steps/s
- 4096 环境（官方默认）：**未验证**，8GB 可能吃紧，先试 2048，逐步加
- 爆显存的表现是 `CUDA out of memory`，直接降 `-b` 即可

吞吐随环境数增长，但笔记本卡会热降频，长跑时注意温度。
