"""可复现性测试：开启确定性算法后，同一 seed 两次训练是否一致。

背景：第 4 节发现同一 seed 跑两次曲线相差约 10%，推测是 go2_train.py 的
performance_mode=True 关闭了确定性算法。这里强制打开，量化代价与效果。

用法:
    .venv\\Scripts\\python.exe sandbox\\train_deterministic.py -b 2048 --max-iterations 300 --seed 1 -e det-run1
"""

import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE / "genesis-world"
LOCOMOTION = REPO / "examples" / "locomotion"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LOCOMOTION))

import gs_patch  # noqa: E402

gs_patch.install(verbose=False)

import genesis as gs  # noqa: E402
import go2_train  # noqa: E402

COMMAND_CFG = {
    "num_commands": 3,
    "lin_vel_x_range": [-1.0, 1.5],
    "lin_vel_y_range": [-0.5, 0.5],
    "ang_vel_range": [-1.0, 1.0],
}

_orig_get_cfgs = go2_train.get_cfgs
_orig_gs_init = gs.init


def _patched_get_cfgs():
    env_cfg, obs_cfg, reward_cfg, _ = _orig_get_cfgs()
    return env_cfg, obs_cfg, reward_cfg, dict(COMMAND_CFG)


def _patched_gs_init(*args, **kwargs):
    kwargs["use_deterministic_algorithms"] = True
    print("[variant] use_deterministic_algorithms = True", flush=True)
    return _orig_gs_init(*args, **kwargs)


def main() -> int:
    go2_train.get_cfgs = _patched_get_cfgs
    gs.init = _patched_gs_init
    os.chdir(REPO)

    sys.argv = ["go2_train.py"] + sys.argv[1:]
    go2_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
