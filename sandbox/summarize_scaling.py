"""汇总多个 Go2 训练实验的关键指标，输出 Markdown 表格。

用法: python sandbox/summarize_scaling.py
"""

import glob
import pathlib

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

REPO = pathlib.Path(__file__).resolve().parent / "genesis-world"
LOGS = REPO / "logs"

# 每个实验的墙钟时间（秒），由训练时的计时得出；None 表示未知
WALL = {
    "scaling-b512": 82.7,
    "scaling-b1024": 126.2,
    "go2-walking": 136.7,  # 这是 2048 环境那次
    "scaling-b4096": 142.7,
}
LABEL = {
    "scaling-b512": 512,
    "scaling-b1024": 1024,
    "go2-walking": 2048,
    "scaling-b4096": 4096,
}


def load(exp: str) -> EventAccumulator | None:
    files = glob.glob(str(LOGS / exp / "events*"))
    if not files:
        return None
    acc = EventAccumulator(files[0], size_guidance={"scalars": 0})
    acc.Reload()
    return acc


def series(acc, tag):
    if tag not in acc.Tags()["scalars"]:
        return []
    return [(e.step, e.value) for e in acc.Scalars(tag)]


def first_iter_reaching(pairs, threshold):
    for step, val in pairs:
        if val >= threshold:
            return step
    return None


def main() -> None:
    rows = []
    for exp, n_envs in sorted(LABEL.items(), key=lambda kv: kv[1]):
        acc = load(exp)
        if acc is None:
            print(f"{exp}: 没有事件文件，跳过")
            continue

        ep_len = series(acc, "Training/mean_episode_length")
        reward = series(acc, "Training/mean_reward")
        tvel = series(acc, "Episode/rew_tracking_lin_vel")
        sps = series(acc, "Performance/steps_per_second")

        # 吞吐：跳过第 0 轮（含首次编译，且 rsl-rl 的第一轮偏慢）
        sps_vals = [v for s, v in sps if s > 0]
        mean_sps = sum(sps_vals) / len(sps_vals) if sps_vals else float("nan")

        n_iters = len(ep_len)
        total_steps = n_envs * 24 * n_iters
        wall = WALL.get(exp, float("nan"))

        rows.append(
            {
                "exp": exp,
                "envs": n_envs,
                "iters": n_iters,
                "wall": wall,
                "sps": mean_sps,
                "steps": total_steps,
                "it200": first_iter_reaching(ep_len, 200),
                "it500": first_iter_reaching(ep_len, 500),
                "it900": first_iter_reaching(ep_len, 900),
                "ep_final": ep_len[-1][1] if ep_len else float("nan"),
                "rew_final": reward[-1][1] if reward else float("nan"),
                "tvel_final": tvel[-1][1] if tvel else float("nan"),
            }
        )

    # ---- Markdown 表 1：吞吐 ----
    print("### 表 1 吞吐与耗时\n")
    print("| 环境数 | 迭代 | 墙钟(秒) | 平均吞吐(万 steps/s) | 处理样本数 |")
    print("|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['envs']} | {r['iters']} | {r['wall']:.1f} | {r['sps']/1e4:.1f} | {r['steps']/1e6:.2f} M |"
        )

    # ---- Markdown 表 2：收敛 ----
    print("\n### 表 2 收敛（累计到某 episode length 的迭代轮数）\n")
    print("| 环境数 | 达到 200 轮 | 达到 500 轮 | 达到 900 轮 | 最终 ep_len | 最终 reward | 最终追踪 |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        fmt = lambda v: "-" if v is None else str(v)  # noqa: E731
        print(
            f"| {r['envs']} | {fmt(r['it200'])} | {fmt(r['it500'])} | {fmt(r['it900'])} "
            f"| {r['ep_final']:.0f} | {r['rew_final']:.2f} | {r['tvel_final']:.3f} |"
        )

    # ---- 额外：墙钟到阈值的粗估 ----
    print("\n### 表 3 到 500 轮为止的墙钟折算（秒）\n")
    print("| 环境数 | 折算墙钟 | 说明 |")
    print("|---:|---:|---|")
    for r in rows:
        if r["it500"] is None:
            print(f"| {r['envs']} | - | 101 轮内未达到 |")
            continue
        frac = r["it500"] / max(r["iters"] - 1, 1)
        est = r["wall"] * frac
        print(f"| {r['envs']} | {est:.0f} | 按 {r['it500']}/{r['iters']} 比例折算 |")

    # ---- 给文档用的原始数字 ----
    print("\n---\n")
    print("吞吐比（相对 512）：")
    base = next(r["sps"] for r in rows if r["envs"] == 512)
    for r in rows:
        print(f"  {r['envs']:5d} 环境: {r['sps']/base:.2f} x")


if __name__ == "__main__":
    main()
