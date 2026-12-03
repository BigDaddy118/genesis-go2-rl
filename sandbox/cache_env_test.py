"""验证 QD_OFFLINE_CACHE_FILE_PATH 环境变量能替代猴子补丁。

这个脚本**故意不 import gs_patch**，完全靠环境变量。
"""

import os
import sys

print("QD_OFFLINE_CACHE_FILE_PATH =", os.environ.get("QD_OFFLINE_CACHE_FILE_PATH"))
print("GS_CACHE_FILE_PATH         =", os.environ.get("GS_CACHE_FILE_PATH"))
if not os.environ.get("QD_OFFLINE_CACHE_FILE_PATH"):
    print("!! 环境变量没设置，测试无意义，退出")
    sys.exit(1)

import genesis as gs

gs.init(backend=gs.gpu, logging_level="warning", seed=0, theme="raw")

from quadrants.lang import impl as qd_impl

actual = qd_impl.get_runtime().prog.config().offline_cache_file_path
print("Quadrants 实际用的缓存路径 =", actual)

if "quadrants_cache" in str(actual):
    print("!! 仍然指向盘根目录，环境变量没生效")
    sys.exit(2)

scene = gs.Scene()
scene.add_entity(gs.morphs.Plane())
scene.add_entity(gs.morphs.URDF(file="urdf/go2/urdf/go2.urdf", pos=(0.0, 0.0, 0.42)))
scene.build()
for _ in range(10):
    scene.step()

print("OK 没有 PermissionError，环境变量方案成立")
