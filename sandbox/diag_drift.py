"""诊断：零指令下会不会漂移，以及各指令下的世界坐标位移方向。

回答"为什么它倒着走"这个问题：区分
  (a) 指令本身就是负的（设计行为）
  (b) 零指令时自己后退（真 bug）
  (c) 转身后方向看起来相反（视觉误解）

用法: python sandbox/diag_drift.py -e vt800-seed1 --ckpt 799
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

CASES = [
    ("零指令 (0,0,0)", 0.0, 0.0, 0.0),
    ("前进 0.5", 0.5, 0.0, 0.0),
    ("后退 -0.6", -0.6, 0.0, 0.0),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", default="vt800-seed1")
    parser.add_argument("--ckpt", type=int, default=799)
    parser.add_argument("--steps", type=int, default=250, help="250 步 = 5 秒")
    args = parser.parse_args()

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

    # 关键：关掉指令重采样。默认每 resampling_time_s(4s) 会换一条随机指令，
    # 如果测试时长超过它，最后那一段量的就是另一条指令，结果无效。
    env.env_cfg["resampling_time_s"] = 1e6

    print(f"策略 {args.exp_name} ckpt={args.ckpt}，每例 {args.steps} 步 ({args.steps*env.dt:.0f} 秒)")
    print(f"（已关闭指令重采样，原周期 {4.0}s）\n")
    print(f"{'用例':18s} {'世界位移 dx/dy':>18s} {'实测体速 vx/vy/wz':>22s} {'朝向变化':>10s} {'机身高度':>9s}")

    with torch.no_grad():
        for label, vx, vy, wz in CASES:
            obs = env.reset()
            env.commands[0, 0] = vx
            env.commands[0, 1] = vy
            env.commands[0, 2] = wz

            p0 = env.base_pos[0].clone()
            yaw0 = float(env.base_euler[0, 2])
            vs, h = [], []
            for _ in range(args.steps):
                obs, _, done, _ = env.step(policy(obs))
                vs.append(
                    [float(env.base_lin_vel[0, 0]), float(env.base_lin_vel[0, 1]), float(env.base_ang_vel[0, 2])]
                )
                h.append(float(env.base_pos[0, 2]))
                if bool(done[0]):
                    break

            p1 = env.base_pos[0]
            d = (p1 - p0).cpu().numpy()
            n = len(vs)
            m = [sum(v[i] for v in vs) / n for i in range(3)]
            dyaw = float(env.base_euler[0, 2]) - yaw0
            print(
                f"{label:18s} {d[0]:+8.2f}/{d[1]:+7.2f} "
                f"{m[0]:+8.3f}/{m[1]:+7.3f}/{m[2]:+7.3f} "
                f"{dyaw:+9.1f}° {sum(h)/len(h):8.3f} m"
            )

    print("\n说明：dyaw 是 5 秒内朝向的变化，接近 0 表示没转身，只是平移")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
