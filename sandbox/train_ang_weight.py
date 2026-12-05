"""验证假设：转向不足是否因为奖励对转向的权重偏低。

唯一改动：reward_scales["tracking_ang_vel"]（默认 0.2）-> 由 --w-ang 指定。
action_scale 保持默认 0.25，指令范围保持速度跟踪，其余与 vt800-seed1 一致。

若转向达成率明显上升，则"奖励塑形"假设成立，同时反证"控制分辨率"而非"物理极限"。

用法:
    .venv\\Scripts\\python.exe sandbox\\train_ang_weight.py --w-ang 0.5 -b 2048 --max-iterations 800 -e aw05-seed1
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


def make_patched(w_ang: float):
    def _patched_get_cfgs():
        env_cfg, obs_cfg, reward_cfg, _ = _orig_get_cfgs()
        reward_cfg["reward_scales"]["tracking_ang_vel"] = w_ang
        return env_cfg, obs_cfg, reward_cfg, dict(COMMAND_CFG)

    return _patched_get_cfgs


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--w-ang", type=float, default=0.5)
    known, rest = parser.parse_known_args()

    go2_train.get_cfgs = make_patched(known.w_ang)
    os.chdir(REPO)

    sys.argv = ["go2_train.py"] + rest
    print(f"[variant] tracking_ang_vel 权重 = {known.w_ang} (默认 0.2)", flush=True)
    print("[variant] action_scale = 0.25 (默认)", flush=True)
    print("[variant] 指令范围 = 速度跟踪 [-1,1.5] x [-0.5,0.5] x [-1,1]", flush=True)
    go2_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
