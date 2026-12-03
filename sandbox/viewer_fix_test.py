"""试探 ImGui 字体断言的修法。

用法: python viewer_fix_test.py <variant>
variant: no_size | no_font | renderer_first

做法：从已安装的 plugin.py 里把 `_init_imgui` 的源码取出来，做字符串替换后重新 exec，
不动 site-packages 里的文件。
"""

import inspect
import pathlib
import sys
import textwrap
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from genesis.ext.pyrender.overlay import plugin as P

variant = sys.argv[1] if len(sys.argv) > 1 else "no_size"

src = textwrap.dedent(inspect.getsource(P.ImGuiOverlayPlugin._init_imgui))

FONT_BLOCK = """        io.fonts.clear()
        font_cfg = imgui.ImFontConfig()
        font_cfg.size_pixels = 18.0
        io.fonts.add_font_default(font_cfg)
"""
RENDERER = "        self._impl = pyglet_backend.create_renderer(self.viewer, attach_callbacks=False)\n"

if variant == "no_size":
    src = src.replace("font_cfg.size_pixels = 18.0", "pass  # no_size: 不设字号")
elif variant == "no_font":
    if FONT_BLOCK not in src:
        print("!! 找不到字体块，源码可能已变")
        sys.exit(3)
    src = src.replace(FONT_BLOCK, "        pass  # no_font: 完全不管字体\n")
elif variant == "renderer_first":
    if FONT_BLOCK not in src or RENDERER not in src:
        print("!! 找不到字体块或渲染器行")
        sys.exit(3)
    # 渲染器先建，字体后加，再显式 build 图集
    src = src.replace(
        FONT_BLOCK + RENDERER,
        RENDERER
        + "        io.fonts.clear()\n"
        + "        font_cfg = imgui.ImFontConfig()\n"
        + "        font_cfg.size_pixels = 18.0\n"
        + "        io.fonts.add_font_default(font_cfg)\n"
        + "        io.fonts.build()\n",
    )
else:
    print("未知 variant")
    sys.exit(2)

# 用 plugin 模块自己的命名空间执行，apply_dark_theme 等才能解析到
exec(compile(src, "<patched _init_imgui>", "exec"), P.__dict__)
P.ImGuiOverlayPlugin._init_imgui = P.__dict__["_init_imgui"]

print(f"=== variant = {variant} ===", flush=True)

import genesis as gs

gs.init(backend=gs.cpu, logging_level="warning", theme="raw")

scene = gs.Scene(
    viewer_options=gs.options.ViewerOptions(
        camera_pos=(3.5, 0.0, 2.5),
        camera_lookat=(0.0, 0.0, 0.5),
        camera_fov=40,
        enable_gui=True,
    ),
    show_viewer=True,
)
scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf"))
scene.build()
print("build OK，开始跑帧...", flush=True)

try:
    for i in range(90):
        scene.step()
        alive = scene.viewer.is_alive()
        if not alive:
            print(f"RESULT: 窗口在第 {i} 步关闭")
            sys.exit(1)
    print("RESULT: OK 90 帧渲染无异常")
except BaseException as exc:
    print(f"RESULT: FAILED {type(exc).__name__}: {str(exc)[:120]}")
    cause = exc.__cause__
    if cause is not None:
        print(f"  根因: {type(cause).__name__}: {str(cause)[:300]}")
    sys.exit(1)
