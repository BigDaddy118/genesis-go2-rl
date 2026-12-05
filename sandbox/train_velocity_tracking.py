"""第二层：把任务从"固定速度直走"改成"速度跟踪"。

唯一改动是 command_cfg 的三条范围，其余（奖励权重、网络、PD 增益、轮数逻辑）与基线完全一致，
这样变量只有一个：任务难度。

用法（在工作区根目录）:
    .venv\\Scripts\\python.exe sandbox\\train_velocity_tracking.py -b 2048 --max-iterations 300 -e vt-seed1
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

import go2_train  # noqa: E402

# 基线：lin_vel_x=[0.5,0.5], lin_vel_y=[0,0], ang_vel=[0,0]
COMMAND_CFG = {
    "num_commands": 3,
    "lin_vel_x_range": [-1.0, 1.5],  # 可以后退，也能快走
    "lin_vel_y_range": [-0.5, 0.5],  # 横移
    "ang_vel_range": [-1.0, 1.0],    # 转向
}

_orig_get_cfgs = go2_train.get_cfgs


def _patched_get_cfgs():
    env_cfg, obs_cfg, reward_cfg, _ = _orig_get_cfgs()
    return env_cfg, obs_cfg, reward_cfg, dict(COMMAND_CFG)


def main() -> int:
    go2_train.get_cfgs = _patched_get_cfgs
    os.chdir(REPO)

    sys.argv = ["go2_train.py"] + sys.argv[1:]
    print("[variant] 速度跟踪任务：", flush=True)
    for k, v in COMMAND_CFG.items():
        print(f"    {k} = {v}", flush=True)
    go2_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
