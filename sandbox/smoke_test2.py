"""Genesis 冒烟测试 v2：把 Quadrants 的离线编译缓存重定向到工作区内。

Quadrants 默认把缓存放在 C:/quadrants_cache（磁盘根目录），普通权限写不了。
这里在 gs.init() 之后、scene.build() 之前改掉 CompileConfig 里的路径。
"""

import os
import sys
import time
import traceback
from pathlib import Path

t0 = time.time()
CACHE = (Path.cwd() / ".qd_cache").resolve()
CACHE.mkdir(parents=True, exist_ok=True)


def lap(msg):
    print(f"{msg}   [{time.time() - t0:6.1f}s]", flush=True)


try:
    import genesis as gs

    lap("[1/5] import genesis OK")
except Exception:
    traceback.print_exc()
    sys.exit(1)

try:
    gs.init(backend=gs.gpu, logging_level="warning", seed=0)
    lap("[2/5] gs.init OK")
    print("      backend:", gs.backend, " device:", gs.device, flush=True)
except Exception:
    traceback.print_exc()
    sys.exit(1)

# --- 关键一步：重定向 Quadrants 编译缓存 ---
try:
    from quadrants.lang import impl as qd_impl

    cfg = qd_impl.get_runtime().prog.config()
    print("      原缓存路径:", cfg.offline_cache_file_path, flush=True)
    cfg.offline_cache_file_path = str(CACHE)
    print("      新缓存路径:", cfg.offline_cache_file_path, flush=True)
    lap("[3/5] 缓存路径已重定向")
except Exception:
    traceback.print_exc()
    print("[3/5] 重定向 FAILED", flush=True)
    sys.exit(1)

# --- 建场景 ---
try:
    scene = gs.Scene()
    scene.add_entity(gs.morphs.Plane())
    go2 = scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0.0, 0.0, 0.42)))
    print("      Go2 关节数:", go2.n_dofs, " link 数:", go2.n_links, flush=True)

    scene.build()
    lap("[4/5] scene.build OK（kernel 编译完成）")
except Exception:
    traceback.print_exc()
    print("[4/5] 建场景 FAILED", flush=True)
    sys.exit(1)

# --- 步进 ---
try:
    for _ in range(50):
        scene.step()
    pos = go2.get_pos()
    print("      50 步后 base 位置:", [round(float(v), 4) for v in pos], flush=True)
    lap("[5/5] 步进 OK")
except Exception:
    traceback.print_exc()
    print("[5/5] step FAILED", flush=True)
    sys.exit(1)

print("\n全部通过 ✅  缓存目录:", CACHE, flush=True)
