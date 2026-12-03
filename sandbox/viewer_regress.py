"""确认「普通 show_viewer=True 场景」是否也受 ImGui 字体断言影响。

做法：运行时把 plugin.py 的 _init_imgui 还原成打补丁之前的版本（把 size_pixels 那行加回去），
然后跑一个**不设 enable_gui** 的普通窗口。
"""

import inspect
import pathlib
import sys
import textwrap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from genesis.ext.pyrender.overlay import plugin as P

src = textwrap.dedent(inspect.getsource(P.ImGuiOverlayPlugin._init_imgui))
if "size_pixels" not in src:
    src = src.replace(
        "        io.fonts.add_font_default(font_cfg)",
        "        font_cfg.size_pixels = 18.0\n        io.fonts.add_font_default(font_cfg)",
        1,
    )
    print("已还原成原始行为（size_pixels = 18.0）", flush=True)
else:
    print("源码里已有 size_pixels，直接使用", flush=True)

exec(compile(src, "<original _init_imgui>", "exec"), P.__dict__)
P.ImGuiOverlayPlugin._init_imgui = P.__dict__["_init_imgui"]

import genesis as gs

gs.init(backend=gs.cpu, logging_level="warning", theme="raw")

# 关键：不传 enable_gui，模拟 go2_eval.py / 用户自己写的窗口
scene = gs.Scene(show_viewer=True)
scene.add_entity(gs.morphs.Plane())
scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0.0, 0.0, 0.42)))
scene.build()
print("build OK，开始渲染...", flush=True)

try:
    for i in range(60):
        scene.step()
        if not scene.viewer.is_alive():
            print(f"RESULT: 窗口在第 {i} 步被关闭")
            sys.exit(0)
    print("RESULT: OK —— 普通窗口不受影响")
except BaseException as exc:
    cause = exc.__cause__
    print(f"RESULT: FAILED {type(exc).__name__}")
    if cause is not None:
        print(f"  根因: {type(cause).__name__}: {str(cause)[:200]}")
    sys.exit(1)
