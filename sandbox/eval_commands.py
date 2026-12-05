"""按固定的速度指令逐条评测，看策略是不是真的会"速度跟踪"。

Go2Env 会每 resampling_time_s(4s) 重采样指令，所以每条指令只跑 150 步（3 秒）避免被覆盖。

用法:
    python sandbox/eval_commands.py -e vt-seed1 --ckpt 299
    python sandbox/eval_commands.py -e it300 --ckpt 299      # 基线作为对照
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

# (名字, vx, vy, yaw_rate)
COMMANDS = [
    ("直走 0.5", 0.5, 0.0, 0.0),
    ("快走 1.2", 1.2, 0.0, 0.0),
    ("退后 -0.6", -0.6, 0.0, 0.0),
    ("横移 +0.3", 0.0, 0.3, 0.0),
    ("转向 +0.8", 0.0, 0.0, 0.8),
    ("斜走 (0.7,0.3)", 0.7, 0.3, 0.0),
]

# 训练分布的边界与组合，用 --boundary 启用
BOUNDARY = [
    ("极限快走 1.5", 1.5, 0.0, 0.0),
    ("极限后退 -1.0", -1.0, 0.0, 0.0),
    ("右横移 -0.5", 0.0, -0.5, 0.0),
    ("极限转向 -1.0", 0.0, 0.0, -1.0),
    ("边走边转 (1.0,+0.6)", 1.0, 0.0, 0.6),
    ("斜走+转 (0.5,0.3,-0.5)", 0.5, 0.3, -0.5),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", default="vt-seed1")
    parser.add_argument("--ckpt", type=int, default=299)
    parser.add_argument("--steps", type=int, default=150, help="150 步 = 3 秒，短于 4 秒重采样周期")
    parser.add_argument("--repeat", type=int, default=1, help="每条指令重复次数，用于估计评测方差")
    parser.add_argument("--boundary", action="store_true", help="额外测试训练分布的边界与组合指令")
    args = parser.parse_args()

    commands = list(COMMANDS) + (BOUNDARY if args.boundary else [])

    log_dir = REPO / "logs" / args.exp_name
    with open(log_dir / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}

    gs.init(backend=gs.gpu, logging_level="warning", seed=0, theme="raw")
    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
    )
    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
    runner.load(str(log_dir / f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    print(f"策略: {args.exp_name} ckpt={args.ckpt}   每条指令 {args.steps} 步 ({args.steps*env.dt:.1f} 秒)")
    print(f"重复次数: {args.repeat}" + ("   含边界/组合指令" if args.boundary else "") + "\n")

    if args.repeat > 1:
        print(f"{'指令':18s} {'目标 vx/vy/wz':>18s} {'误差 均值±标准差':>18s} {'极差':>7s} {'实测(vx/vy/wz)':>20s}")
    else:
        print(f"{'指令':16s} {'目标 vx/vy/wz':>20s} {'实测 vx/vy/wz':>22s} {'误差(范数)':>10s}  {'姿态最大角':>10s}")

    rows = []
    for name, vx, vy, wz in commands:
        errs, mvs, rolls_all, min_n = [], [], [], args.steps
        for _rep in range(args.repeat):
            obs = env.reset()
            env.commands[0, 0] = vx
            env.commands[0, 1] = vy
            env.commands[0, 2] = wz

            vs, rolls = [], []
            with torch.no_grad():
                for _ in range(args.steps):
                    obs, _, done, _ = env.step(policy(obs))
                    vs.append(
                        [float(env.base_lin_vel[0, 0]), float(env.base_lin_vel[0, 1]), float(env.base_ang_vel[0, 2])]
                    )
                    rolls.append(max(abs(float(env.base_euler[0, 0])), abs(float(env.base_euler[0, 1]))))
                    if bool(done[0]):
                        break

            n = len(vs)
            min_n = min(min_n, n)
            mv = [sum(v[i] for v in vs) / n for i in range(3)]
            errs.append(((mv[0] - vx) ** 2 + (mv[1] - vy) ** 2 + (mv[2] - wz) ** 2) ** 0.5)
            mvs.append(mv)
            rolls_all.append(max(rolls))

        mean_err = sum(errs) / len(errs)
        std_err = (sum((e - mean_err) ** 2 for e in errs) / len(errs)) ** 0.5
        mv = [sum(m[i] for m in mvs) / len(mvs) for i in range(3)]
        rows.append((name, (vx, vy, wz), mv, mean_err, max(rolls_all), min_n))

        if args.repeat > 1:
            print(
                f"{name:18s} {vx:+5.2f}/{vy:+5.2f}/{wz:+5.2f} "
                f"{mean_err:10.3f} ± {std_err:5.3f} {max(errs)-min(errs):7.3f} "
                f"{mv[0]:+7.2f}/{mv[1]:+6.2f}/{mv[2]:+5.2f}"
            )
        else:
            print(
                f"{name:16s} {vx:+5.2f}/{vy:+5.2f}/{wz:+5.2f} "
                f"{mv[0]:+7.2f}/{mv[1]:+6.2f}/{mv[2]:+5.2f} "
                f"{mean_err:10.3f}  {max(rolls_all):9.1f}°"
            )

    print(f"\n平均跟踪误差: {sum(r[3] for r in rows)/len(rows):.3f}")
    n_short = sum(1 for r in rows if r[5] < args.steps)
    print(f"提前终止（摔倒）的指令数: {n_short}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
