"""把训练结果的 mp4 转成适合放进 README 的 GIF。

用法: python sandbox/make_gif.py [--src ...] [--out ...] [--width 480] [--every 5]
"""

import argparse
import pathlib
import sys

import cv2
import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(HERE / "renders" / "go2_it300_299.mp4"))
    parser.add_argument("--out", default=str(HERE / "renders" / "go2_walk.gif"))
    parser.add_argument("--width", type=int, default=480, help="输出宽度，高度按比例缩放")
    parser.add_argument("--every", type=int, default=5, help="每隔多少帧取一帧")
    parser.add_argument("--max-frames", type=int, default=90)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.src)
    if not cap.isOpened():
        print(f"打不开 {args.src}")
        return 1

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    frames = []
    idx = 0
    while len(frames) < args.max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.every == 0:
            h = int(frame.shape[0] * args.width / frame.shape[1])
            small = cv2.resize(frame, (args.width, h), interpolation=cv2.INTER_AREA)
            # BGR -> RGB，并量化到 128 色以减少体积
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=128)
            frames.append(img)
        idx += 1
    cap.release()

    if not frames:
        print("没抽到帧")
        return 1

    fps = src_fps / args.every
    duration_ms = int(round(1000 / fps))
    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )

    size_mb = pathlib.Path(args.out).stat().st_size / 1e6
    print(f"已生成 {args.out}")
    print(f"  帧数: {len(frames)}  尺寸: {args.width}x{frames[0].height}  {fps:.1f} fps  {size_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
