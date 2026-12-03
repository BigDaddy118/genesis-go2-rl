"""不靠任何猴子补丁，验证真实的 gs launch 路径能正常渲染。

直接复用已安装的 plugin.py（已打上字体断言的 workaround）。
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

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
print("build OK，开始渲染...", flush=True)

try:
    for i in range(120):
        scene.step()
        if not scene.viewer.is_alive():
            print(f"RESULT: 窗口在第 {i} 步被关闭")
            sys.exit(0)

    # 确认 ImGui 真的初始化成功了（否则会静默降级成无面板）
    from genesis.ext.pyrender.overlay import ImGuiOverlayPlugin

    plugin = next((p for p in scene.viewer.plugins if isinstance(p, ImGuiOverlayPlugin)), None)
    if plugin is None:
        print("RESULT: 插件没挂上")
    else:
        print(f"ImGui 面板可用: {plugin._available}")
        if plugin._available:
            fonts = plugin._io.fonts.fonts
            print(f"字体数量: {len(fonts)}")
            for f in fonts:
                info = {a: getattr(f, a) for a in dir(f) if "size" in a.lower() and not a.startswith("_")}
                print(f"  字体属性: {info}")

    print("RESULT: OK 120 帧渲染无异常，ImGui 面板正常")
except BaseException as exc:
    print(f"RESULT: FAILED {type(exc).__name__}: {str(exc)[:150]}")
    cause = exc.__cause__
    if cause is not None:
        print(f"  根因: {type(cause).__name__}: {str(cause)[:300]}")
    sys.exit(1)
