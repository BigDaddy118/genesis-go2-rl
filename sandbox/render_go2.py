"""把训练好的 Go2 策略渲染成视频和关键帧。

不依赖窗口：用 CameraSensor 离屏渲染，录成 mp4，再抽几帧存 PNG。

用法（在工作区根目录）:
    .venv\\Scripts\\python.exe sandbox\\render_go2.py -e it300 --ckpt 299 --steps 400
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

CAMERA = []


def _patch_scene_build():
    """Go2Env 在 __init__ 里就 build 了，所以要在 build 前插入相机。"""
    orig_build = gs.Scene.build

    def build(self, *args, **kwargs):
        if not CAMERA:
            CAMERA.append(
                self.add_camera(
                    res=(960, 720),
                    pos=(0.0, -3.0, 1.0),
                    lookat=(0.0, 0.0, 0.35),
                    up=(0.0, 0.0, 1.0),
                    fov=40,
                    near=0.1,
                    far=100.0,
                )
            )
        return orig_build(self, *args, **kwargs)

    gs.Scene.build = build


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp-name", type=str, default="it300")
    parser.add_argument("--ckpt", type=int, default=299)
    parser.add_argument("--steps", type=int, default=400, help="400 步 = 8 秒")
    parser.add_argument("--fps", type=int, default=50, help="dt=0.02 -> 50fps 为实时速度")
    args = parser.parse_args()

    log_dir = REPO / "logs" / args.exp_name
    ckpt = log_dir / f"model_{args.ckpt}.pt"
    if not ckpt.is_file():
        print(f"找不到 {ckpt}")
        return 2

    out_dir = HERE / "renders"
    out_dir.mkdir(exist_ok=True)
    video = out_dir / f"go2_{args.exp_name}_{args.ckpt}.mp4"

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
    runner.load(str(ckpt))
    policy = runner.get_inference_policy(device=gs.device)

    obs = env.reset()
    print(f"开始渲染 {args.steps} 步 -> {video.name}", flush=True)

    cam.start_recording(save_to_filename=str(video), fps=args.fps)

    with torch.no_grad():
        for i in range(args.steps):
            # 侧视跟拍：相机跟着机器人的 x 坐标平移
            x = float(env.base_pos[0, 0])
            cam.set_pose(pos=(x, -3.0, 1.0), lookat=(x, 0.0, 0.35))
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{args.steps}  x={float(env.base_pos[0, 0]):.2f} m", flush=True)

    cam.stop_recording()

    # 从视频里抽 3 帧存 PNG
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = [0, total // 3, (2 * total) // 3] if total > 3 else [0]
    for idx, fidx in enumerate(picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if ok:
            png = out_dir / f"go2_{args.exp_name}_{args.ckpt}_f{idx}.png"
            cv2.imwrite(str(png), frame)
            print(f"  关键帧 -> {png.name}")
    cap.release()

    size_mb = video.stat().st_size / 1e6 if video.exists() else 0
    print(f"\n完成：{video}  ({size_mb:.1f} MB, {total} 帧)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
