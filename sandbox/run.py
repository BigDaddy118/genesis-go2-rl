"""在 Windows 上跑 genesis-world 官方 Go2 例子的统一入口。

自动打 gs_patch（缓存重定向），并把工作目录和 import 路径摆对。

用法（在**工作区根目录**执行）：
    .\\.venv\\Scripts\\python.exe sandbox\\run.py train  -b 512 --max-iterations 5
    .\\.venv\\Scripts\\python.exe sandbox\\run.py eval   -e go2-walking --ckpt 100
    .\\.venv\\Scripts\\python.exe sandbox\\run.py backflip -e single -v

参数和官方脚本完全一致，只是外面套了一层补丁。
"""

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "genesis-world"
LOCOMOTION = REPO / "examples" / "locomotion"

SCRIPTS = {
    "train": "go2_train.py",
    "eval": "go2_eval.py",
    "backflip": "go2_backflip.py",
}


def main() -> int:
    if not LOCOMOTION.is_dir():
        print(f"[run] 找不到 {LOCOMOTION}，先克隆仓库：")
        print("      git -c http.sslBackend=openssl clone --depth 1 "
              "https://github.com/Genesis-Embodied-AI/genesis-world.git sandbox/genesis-world")
        return 2

    if len(sys.argv) < 2 or sys.argv[1] not in SCRIPTS:
        print(__doc__)
        return 2

    mode = sys.argv[1]
    script = LOCOMOTION / SCRIPTS[mode]

    # 让 `from go2_env import Go2Env` 能找到模块
    sys.path.insert(0, str(LOCOMOTION))

    # 打补丁（必须在脚本 import genesis 之前）
    sys.path.insert(0, str(HERE))
    import gs_patch

    gs_patch.install()

    # logs/ 和相对路径都以仓库根目录为基准
    import os

    os.chdir(REPO)

    # 把剩余参数透传给官方脚本
    sys.argv = [str(script)] + sys.argv[2:]
    print(f"[run] {mode} -> {script.name} {sys.argv[1:]}", flush=True)

    runpy.run_path(str(script), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
