"""指令突变测试：模拟真机遥控时"突然换方向"，看策略的反应时间和稳定性。

做法：每条用例先保持指令 A 走 3 秒，然后**瞬间**切到指令 B，再观察 3 秒。
关掉环境自动重采样，指令完全由脚本控制。

指标：
  - 切后稳定时间：误差范数降到 0.15 以下并保持 10 步所需的秒数
  - 过渡峰值姿态：切换后 3 秒内的最大横滚/俯仰（摔倒阈值 10°）
  - 是否摔倒

用法:
    python sandbox/eval_switch.py -e aw05-seed1 --ckpt 799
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

# (名字, 起始指令, 目标指令)  每条指令是 (vx, vy, wz)
CASES = [
    ("快走1.5 -> 后退-1.0", (1.5, 0.0, 0.0), (-1.0, 0.0, 0.0)),
    ("前进0.5 -> 转向1.0", (0.5, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ("横移0.5 -> 前进1.2", (0.0, 0.5, 0.0), (1.2, 0.0, 0.0)),
    ("转向+1.0 -> 转向-1.0", (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)),
    ("快走1.5 -> 急停", (1.5, 0.0, 0.0), (0.0, 0.0, 0.0)),
]

SETTLE_THR = 0.15
SETTLE_HOLD = 10


def err(env, cmd):
    import math

    v = [float(env.base_lin_vel[0, 0]), float(env.base_lin_vel[0, 1]), float(env.base_ang_vel[0, 2])]
    return math.sqrt(sum((v[i] - cmd[i]) ** 2 for i in range(3)))


def set_cmd(env, cmd):
    for i in range(3):
        env.commands[0, i] = cmd[i]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", default="aw05-seed1")
    parser.add_argument("--ckpt", type=int, default=799)
    parser.add_argument("--warm", type=int, default=150, help="切换前保持 A 的步数")
    parser.add_argument("--after", type=int, default=150, help="切换后观察的步数")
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
    # 关闭自动重采样，指令完全由脚本控制
    env.env_cfg["resampling_time_s"] = 1e6

    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
    runner.load(str(log_dir / f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    dt = env.dt
    print(f"策略 {args.exp_name} ckpt={args.ckpt}  切换后观察 {args.after} 步 = {args.after*dt:.1f} 秒")
    print(f"稳定判据：误差 < {SETTLE_THR} 保持 {SETTLE_HOLD} 步\n")
    print(f"{'用例':22s} {'切换后首误差':>10s} {'稳定耗时':>9s} {'过渡峰值姿态':>12s} {'摔倒':>5s}")

    rows = []
    with torch.no_grad():
        for label, c_a, c_b in CASES:
            obs = env.reset()
            set_cmd(env, c_a)
            for _ in range(args.warm):
                obs, _, done, _ = env.step(policy(obs))
                if bool(done[0]):
                    obs = env.reset()
                    set_cmd(env, c_a)

            # 瞬间切换
            set_cmd(env, c_b)
            first_err = None
            settle = None
            below = 0
            max_tilt = 0.0
            fell = False

            for i in range(args.after):
                obs, _, done, _ = env.step(policy(obs))
                e = err(env, c_b)
                if first_err is None:
                    first_err = e
                below = below + 1 if e < SETTLE_THR else 0
                if settle is None and below >= SETTLE_HOLD:
                    settle = (i + 1 - SETTLE_HOLD) * dt
                tilt = max(abs(float(env.base_euler[0, 0])), abs(float(env.base_euler[0, 1])))
                max_tilt = max(max_tilt, tilt)
                if bool(done[0]):
                    fell = True
                    break

            rows.append((label, first_err, settle, max_tilt, fell))
            settle_s = f"{settle:.2f} s" if settle is not None else "未稳定"
            print(f"{label:22s} {first_err:10.3f} {settle_s:>9s} {max_tilt:11.1f}° {'是' if fell else '否':>5s}")

    n_settle = sum(1 for r in rows if r[2] is not None)
    print(f"\n稳定完成: {n_settle}/{len(rows)}   摔倒: {sum(1 for r in rows if r[4])}/{len(rows)}")
    if n_settle:
        avg = sum(r[2] for r in rows if r[2] is not None) / n_settle
        print(f"平均稳定耗时: {avg:.2f} 秒")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
