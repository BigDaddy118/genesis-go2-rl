"""第 1 层汇总：种子重复 + 训练轮数预算 + 512 环境补课验证。

用法: python sandbox/summarize_layer1.py
"""

import glob
import pathlib
import statistics as st

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

LOGS = pathlib.Path(__file__).resolve().parent / "genesis-world" / "logs"

SEEDS = {"seed1(默认)": "go2-walking", "seed2": "seed2", "seed3": "seed3"}


def load(exp):
    files = glob.glob(str(LOGS / exp / "events*"))
    if not files:
        return None
    acc = EventAccumulator(files[0], size_guidance={"scalars": 0})
    acc.Reload()
    return acc


def series(acc, tag):
    if acc is None or tag not in acc.Tags()["scalars"]:
        return []
    return [(e.step, e.value) for e in acc.Scalars(tag)]


def first_at(pairs, thr):
    for s, v in pairs:
        if v >= thr:
            return s
    return None


def at_iter(pairs, it):
    for s, v in pairs:
        if s == it:
            return v
    return None


def tail_stats(pairs, n=20):
    vals = [v for _, v in pairs[-n:]]
    return (st.mean(vals), st.pstdev(vals)) if vals else (float("nan"), float("nan"))


def main():
    # ---------- 表 A：种子重复 ----------
    print("## 表 A · 种子重复（2048 环境 x 101 轮）\n")
    print("| 种子 | 最终 ep_len | 最终 reward | 最终 tracking | 到 ≥900 的轮数 | 末 20 轮 reward 均值±标准差 |")
    print("|---|---:|---:|---:|---:|---|")
    finals = {"reward": [], "tracking": [], "it900": []}
    for label, exp in SEEDS.items():
        acc = load(exp)
        if acc is None:
            print(f"| {label} | 缺失 | - | - | - | - |")
            continue
        ep = series(acc, "Training/mean_episode_length")
        rw = series(acc, "Training/mean_reward")
        tv = series(acc, "Episode/rew_tracking_lin_vel")
        it9 = first_at(ep, 900)
        m, sd = tail_stats(rw)
        print(
            f"| {label} | {ep[-1][1]:.0f} | {rw[-1][1]:.2f} | {tv[-1][1]:.3f} "
            f"| {it9 if it9 is not None else '-'} | {m:.2f} ± {sd:.2f} |"
        )
        finals["reward"].append(rw[-1][1])
        finals["tracking"].append(tv[-1][1])
        if it9 is not None:
            finals["it900"].append(it9)

    def summarize(name, vals, fmt="{:.3f}"):
        if len(vals) < 2:
            print(f"  {name}: 样本不足")
            return
        m = st.mean(vals)
        sd = st.pstdev(vals)
        rng = max(vals) - min(vals)
        cv = sd / abs(m) * 100 if m else float("nan")
        print(f"  {name:10s} 均值 {fmt.format(m)}  标准差 {fmt.format(sd)}  极差 {fmt.format(rng)}  变异系数 {cv:.1f}%")

    print("\n**跨种子的离散度**：")
    summarize("最终 reward", finals["reward"], "{:.2f}")
    summarize("最终 tracking", finals["tracking"])
    summarize("到≥900轮数", finals["it900"], "{:.1f}")

    # ---------- 表 B：训练轮数预算 ----------
    print("\n## 表 B · 训练轮数预算（2048 环境，101 轮 vs 300 轮）\n")
    a = load("go2-walking")
    b = load("it300")
    marks = [0, 25, 50, 75, 100, 150, 200, 250, 299]
    print("| 轮次 | 101轮-run reward | 300轮-run reward | 101轮-run ep_len | 300轮-run ep_len | 300轮-run tracking |")
    print("|---:|---:|---:|---:|---:|---:|")
    for it in marks:
        r101 = at_iter(series(a, "Training/mean_reward"), it)
        r300 = at_iter(series(b, "Training/mean_reward"), it)
        e101 = at_iter(series(a, "Training/mean_episode_length"), it)
        e300 = at_iter(series(b, "Training/mean_episode_length"), it)
        t300 = at_iter(series(b, "Episode/rew_tracking_lin_vel"), it)

        def f(v, fmt):
            return "-" if v is None else fmt.format(v)

        print(
            f"| {it} | {f(r101,'{:.2f}')} | {f(r300,'{:.2f}')} | "
            f"{f(e101,'{:.0f}')} | {f(e300,'{:.0f}')} | {f(t300,'{:.3f}')} |"
        )

    m, sd = tail_stats(series(b, "Training/mean_reward"), 20)
    print(f"\n300 轮 run 的末 20 轮 reward：{m:.2f} ± {sd:.2f}（已收敛则该区间很窄）")

    # ---------- 表 C：512 环境补课 ----------
    print("\n## 表 C · 512 环境给更多轮数是否能追上（-b 512）\n")
    c101 = load("scaling-b512")
    c300 = load("b512-it300")
    print("| 轮次 | 101轮 ep_len | 300轮 ep_len | 101轮 tracking | 300轮 tracking |")
    print("|---:|---:|---:|---:|---:|")
    for it in [0, 25, 50, 75, 100, 150, 200, 250, 299]:
        e1 = at_iter(series(c101, "Training/mean_episode_length"), it)
        e3 = at_iter(series(c300, "Training/mean_episode_length"), it)
        t1 = at_iter(series(c101, "Episode/rew_tracking_lin_vel"), it)
        t3 = at_iter(series(c300, "Episode/rew_tracking_lin_vel"), it)

        def f(v, fmt):
            return "-" if v is None else fmt.format(v)

        print(f"| {it} | {f(e1,'{:.0f}')} | {f(e3,'{:.0f}')} | {f(t1,'{:.3f}')} | {f(t3,'{:.3f}')} |")

    ep3 = series(c300, "Training/mean_episode_length")
    it9 = first_at(ep3, 900)
    print(f"\n512 环境跑 300 轮：最终 ep_len = {ep3[-1][1]:.0f}，首次到 ≥900 的轮数 = {it9 if it9 is not None else '未达到'}")
    print(f"对比 2048 环境：101 轮就到 900（第 {first_at(series(a,'Training/mean_episode_length'),900)} 轮）")
    steps512 = 512 * 24 * 300
    steps2048 = 2048 * 24 * (first_at(series(a, "Training/mean_episode_length"), 900) + 1)
    print(f"总样本数对比：512@300轮 = {steps512/1e6:.2f} M，2048@到900轮 = {steps2048/1e6:.2f} M")


if __name__ == "__main__":
    main()
