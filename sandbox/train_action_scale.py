"""验证假设：转向不足是否由动作幅度限制导致。

唯一改动：action_scale（默认 0.25 rad）-> 由命令行指定。
指令范围保持"速度跟踪"，其余配置全部与 vt800-seed1 一致，种子也相同。

若转向达成率明显上升（0.58 -> 0.7 以上），则动作幅度假设成立。

用法:
    .venv\\Scripts\\python.exe sandbox\\train_action_scale.py --scale 0.4 -b 2048 --max-iterations 800 -e as04-seed1
"""

import argparse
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

COMMAND_CFG = {
    "num_commands": 3,
    "lin_vel_x_range": [-1.0, 1.5],
    "lin_vel_y_range": [-0.5, 0.5],
    "ang_vel_range": [-1.0, 1.0],
}

_orig_get_cfgs = go2_train.get_cfgs


def make_patched(scale: float):
    def _patched_get_cfgs():
        env_cfg, obs_cfg, reward_cfg, _ = _orig_get_cfgs()
        env_cfg["action_scale"] = scale
        return env_cfg, obs_cfg, reward_cfg, dict(COMMAND_CFG)

    return _patched_get_cfgs


def main() -> int:
    # 先解析出 --scale，再把它从 argv 里摘掉，避免传给 go2_train 的 argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--scale", type=float, default=0.4)
    known, rest = parser.parse_known_args()
    scale = known.scale

    go2_train.get_cfgs = make_patched(scale)
    os.chdir(REPO)

    sys.argv = ["go2_train.py"] + rest
    print(f"[variant] action_scale = {scale} (默认 0.25)", flush=True)
    print("[variant] 指令范围 = 速度跟踪 [-1,1.5] x [-0.5,0.5] x [-1,1]", flush=True)
    go2_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
