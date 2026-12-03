"""无头评测：加载 checkpoint，量化策略的实际表现。

不依赖窗口，输出可写进实验记录的硬指标。
用法（在工作区根目录）:
    .venv\Scripts\python.exe sandbox\eval_headless.py [--ckpt 100] [--steps 500]
"""

import argparse
import pathlib
import pickle
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE / "genesis-world"
LOCOMOTION = REPO / "examples" / "locomotion"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LOCOMOTION))

import gs_patch  # noqa: E402

gs_patch.install(verbose=False)

import genesis as gs  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_env import Go2Env  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", type=str, default="go2-walking")
    parser.add_argument("--ckpt", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500, help="控制步数；dt=0.02s，500 步 = 10 秒")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    log_dir = REPO / "logs" / args.exp_name
    ckpt = log_dir / f"model_{args.ckpt}.pt"
    if not ckpt.is_file():
        print(f"找不到 {ckpt}")
        return 2

    with open(log_dir / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    # 评测不需要奖励，置空避免额外计算
    reward_cfg["reward_scales"] = {}

    gs.init(backend=gs.gpu, logging_level="warning", seed=args.seed, theme="raw")

    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
    )

    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=gs.device)

    dt = env.dt
    cmd = env.commands[0].tolist()  # [vx, vy, yaw]

    obs = env.reset()
    fwd, heights, rolls, pitches, rew = [], [], [], [], []
    falls = 0
    x_start = float(env.base_pos[0, 0])

    with torch.no_grad():
        for _ in range(args.steps):
            actions = policy(obs)
            obs, rews, dones, _ = env.step(actions)
            fwd.append(float(env.base_lin_vel[0, 0]))
            heights.append(float(env.base_pos[0, 2]))
            rolls.append(abs(float(env.base_euler[0, 0])))
            pitches.append(abs(float(env.base_euler[0, 1])))
            rew.append(float(rews[0]))
            if bool(dones[0]):
                falls += 1

    n = len(fwd)
    total_time = n * dt
    dx = float(env.base_pos[0, 0]) - x_start

    def mean(xs):
        return sum(xs) / len(xs)

    print(f"\n=== 评测结果  exp={args.exp_name} ckpt={args.ckpt} ===")
    print(f"命令指令        : vx={cmd[0]:+.2f} m/s, vy={cmd[1]:+.2f} m/s, yaw_rate={cmd[2]:+.2f} rad/s")
    print(f"仿真时长        : {total_time:.1f} s（{n} 步 x {dt}s）")
    print(f"摔倒/重置次数   : {falls}")
    print(f"平均前进速度    : {mean(fwd):+.3f} m/s   (目标 {cmd[0]:+.2f})")
    print(f"速度跟踪误差    : {abs(mean(fwd) - cmd[0]):.3f} m/s")
    print(f"x 方向位移      : {dx:+.2f} m")
    print(f"平均机身高度    : {mean(heights):.3f} m   (目标 {reward_cfg.get('base_height_target', 0.3):.2f})")
    print(f"最大横滚 / 俯仰 : {max(rolls):.1f}° / {max(pitches):.1f}°   (阈值 10°)")
    print(f"平均每步奖励    : {mean(rew):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
