"""奖励权重重调实验：在不修改 genesis-world 仓库的前提下覆盖 get_cfgs()。

背景：第 1 层实验发现，训练 300 轮后策略把 action_rate / similar_to_default 等正则项
大幅改善，却牺牲了 tracking_lin_vel（0.816 → 0.618），而独立评测显示真实速度跟踪反而
变准了。假设：正则项权重过大，逼着策略"少动"。

本脚本把 similar_to_default 从 -0.1 调到 -0.02，其余一切不变。

用法（在工作区根目录）:
    .venv\\Scripts\\python.exe sandbox\\train_reward_variant.py -b 2048 --max-iterations 300 --seed 2 -e rw002-seed2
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

NEW_SIMILAR_TO_DEFAULT = -0.02  # 原值 -0.1

_orig_get_cfgs = go2_train.get_cfgs


def _patched_get_cfgs():
    env_cfg, obs_cfg, reward_cfg, command_cfg = _orig_get_cfgs()
    reward_cfg["reward_scales"]["similar_to_default"] = NEW_SIMILAR_TO_DEFAULT
    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main() -> int:
    # go2_train.main() 在函数体内按全局名查找 get_cfgs，所以替换模块属性即可生效
    go2_train.get_cfgs = _patched_get_cfgs

    # go2_train 里的路径（logs/、cfgs.pkl）都以仓库根目录为基准
    os.chdir(REPO)

    sys.argv = ["go2_train.py"] + sys.argv[1:]
    print(f"[variant] reward_scales['similar_to_default'] = {NEW_SIMILAR_TO_DEFAULT} (默认 -0.1)", flush=True)
    go2_train.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
