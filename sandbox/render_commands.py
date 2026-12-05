"""按脚本化的指令序列渲染速度跟踪策略，每个动作一段，并生成对比图。

默认指令每 4 秒随机重采样，直接录会很乱。这里改成固定顺序演示：
直走 -> 快走 -> 退后 -> 横移 -> 转向，每段 3 秒。

用法:
    python sandbox/render_commands.py -e vt800-seed1 --ckpt 799
    python sandbox/render_commands.py -e it300 --ckpt 299 --tag baseline
"""

import argparse
import os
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

import cv2  # noqa: E402
import genesis as gs  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from go2_env import Go2Env  # noqa: E402

CAMERA = []

SEGMENTS = [
    ("forward 0.5 m/s", 0.5, 0.0, 0.0),
    ("forward 1.2 m/s", 1.2, 0.0, 0.0),
    ("backward 0.6 m/s", -0.6, 0.0, 0.0),
    ("sidestep 0.3 m/s", 0.0, 0.3, 0.0),
    ("turn 0.8 rad/s", 0.0, 0.0, 0.8),
]


def _patch_scene_build():
    orig = gs.Scene.build

    def build(self, *args, **kwargs):
        if not CAMERA:
            CAMERA.append(
                self.add_camera(
                    res=(640, 480),
                    pos=(0.0, -3.0, 1.0),
                    lookat=(0.0, 0.0, 0.35),
                    up=(0.0, 0.0, 1.0),
                    fov=40,
                    near=0.1,
                    far=100.0,
                )
            )
        return orig(self, *args, **kwargs)

    gs.Scene.build = build


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", default="vt800-seed1")
    parser.add_argument("--ckpt", type=int, default=799)
    parser.add_argument("--steps-per-seg", type=int, default=150)
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--tag", default=None, help="输出文件名后缀")
    args = parser.parse_args()

    log_dir = REPO / "logs" / args.exp_name
    with open(log_dir / "cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}

    _patch_scene_build()
    gs.init(backend=gs.gpu, logging_level="warning", seed=0, theme="raw")

    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
    )
    cam = CAMERA[0]

    runner = OnPolicyRunner(env, train_cfg, str(log_dir), device=gs.device)
    runner.load(str(log_dir / f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    out_dir = HERE / "renders"
    out_dir.mkdir(exist_ok=True)
    tag = args.tag or f"{args.exp_name}_{args.ckpt}"
    video = out_dir / f"cmd_{tag}.mp4"

    cam.start_recording(save_to_filename=str(video), fps=args.fps)
    stats = []

    with torch.no_grad():
        for label, vx, vy, wz in SEGMENTS:
            obs = env.reset()
            env.commands[0, 0] = vx
            env.commands[0, 1] = vy
            env.commands[0, 2] = wz

            vs = []
            for _ in range(args.steps_per_seg):
                x = float(env.base_pos[0, 0])
                cam.set_pose(pos=(x, -3.0, 1.0), lookat=(x, 0.0, 0.35))
                obs, _, _, _ = env.step(policy(obs))
                vs.append(
                    [float(env.base_lin_vel[0, 0]), float(env.base_lin_vel[0, 1]), float(env.base_ang_vel[0, 2])]
                )
            m = [sum(v[i] for v in vs) / len(vs) for i in range(3)]
            stats.append((label, (vx, vy, wz), m))
            print(f"  {label:20s} 目标 {vx:+.2f}/{vy:+.2f}/{wz:+.2f}  实测 {m[0]:+.2f}/{m[1]:+.2f}/{m[2]:+.2f}", flush=True)

    cam.stop_recording()

    # 给整段视频加指令标签，便于直接放进 README
    labeled = out_dir / f"cmd_{tag}_labeled.mp4"
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or args.fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vw = cv2.VideoWriter(str(labeled), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        seg = min(idx // args.steps_per_seg, len(SEGMENTS) - 1)
        label, tgt, m = stats[seg][0], stats[seg][1], stats[seg][2]
        cv2.rectangle(frame, (0, 0), (w, 54), (0, 0, 0), -1)
        cv2.putText(frame, label, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(
            frame,
            "actual %+.2f/%+.2f/%+.2f" % (m[0], m[1], m[2]),
            (12, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (120, 255, 120),
            1,
        )
        vw.write(frame)
        idx += 1
    cap.release()
    vw.release()
    print(f"带标签视频 -> {labeled.name}")

    # 抽每段的关键帧，拼成对比图
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    panels = []
    for i, (label, tgt, m) in enumerate(stats):
        fidx = min(i * args.steps_per_seg + int(args.steps_per_seg * 0.75), total - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (640, 480))
        cv2.rectangle(frame, (0, 0), (640, 62), (0, 0, 0), -1)
        cv2.putText(frame, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(
            frame,
            f"target {tgt[0]:+.2f}/{tgt[1]:+.2f}/{tgt[2]:+.2f}   actual {m[0]:+.2f}/{m[1]:+.2f}/{m[2]:+.2f}",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (120, 255, 120),
            1,
        )
        panels.append(frame)
    cap.release()

    if panels:
        grid = np.vstack([np.hstack(panels[:3])] + [np.hstack(panels[3:] + [np.zeros_like(panels[0])])])
        png = out_dir / f"cmd_{tag}_grid.png"
        cv2.imwrite(str(png), grid)
        print(f"\n对比图 -> {png.name}")

    print(f"视频   -> {video.name}  ({video.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
