"""檢查收到的資料 (實驗資料夾底下每台馬達)。

    python3 plot_data.py              # 全部的馬達
    python3 plot_data.py motor2       # 只看指定的馬達

讀 results/<experiment>/motor<n>/ 的 train.csv 與 test.csv, 印出回合數、訊號種類、最大擺角、命令延遲,
並畫出前幾個回合的波形與輸入頻譜 (要涵蓋共振頻率, 否則學不到那附近的行為)。
圖在 results/<experiment>/plots/motor<n>_<train|test>_*.png。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from motor_rod import plant  # noqa: E402
from motor_rod.analysis import report_delay  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.plots import plt, save  # noqa: E402
from motor_rod.motors import data_files, motor_dirs  # noqa: E402

SHOW_EPISODES = 3


def inspect(path, motor):
    name = f"{motor}_{os.path.splitext(os.path.basename(path))[0]}"
    df = pd.read_csv(path)
    print(f"\n=== {path}")
    kinds = df.groupby("episode_id")["signal_type"].first().value_counts()
    print(f"  {df['episode_id'].nunique()} 回合, 訊號: " + ", ".join(f"{k} x{v}" for k, v in kinds.items()))
    theta = df["pos_motor"].abs().max()
    print(f"  最大擺角 {theta:.3f} rad ({np.degrees(theta):.1f} 度)"
          + ("  -> 偏大, sin(theta) 跟 theta 差超過 1.5%, 線性模型會有系統性誤差" if theta > 0.3 else ""))
    report_delay(df, cfg)

    # --- 前幾個回合的波形 ---
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ep in sorted(df["episode_id"].unique())[:SHOW_EPISODES]:
        g = df[df["episode_id"] == ep]
        t = np.arange(len(g)) * cfg.dt
        axes[0].plot(t, g["input_u"], label=f"ep {ep} {g['signal_type'].iloc[0]}")
        axes[1].plot(t, g["pos_motor"])
        axes[2].plot(t, g["vel_motor"])
    axes[0].set_ylabel("input_u [V]")
    axes[1].set_ylabel("theta [rad]")
    axes[2].set_ylabel("omega [rad/s]")
    axes[2].set_xlabel("time in episode [s]")
    axes[0].legend(loc="upper right")
    for ax in axes:
        ax.grid(True)
        ax.axvline(cfg.episode_len * cfg.dt, color="gray", ls="--", lw=0.8)
    fig.suptitle(f"{cfg.experiment} {name}: first {SHOW_EPISODES} episodes (dashed: excitation ends)")
    save(fig, os.path.join(cfg.plot_dir, f"{name}_episodes.png"))

    # --- 輸入頻譜 ---
    fn = plant.physical_constants(cfg)["fn_hz"]
    spectra = []
    for _, g in df.groupby("episode_id"):
        u = g["input_u"].to_numpy()
        spectra.append(np.abs(np.fft.rfft(u)) ** 2)
    n = min(len(s) for s in spectra)
    power = np.mean([s[:n] for s in spectra], axis=0)
    freqs = np.fft.rfftfreq(2 * (n - 1), cfg.dt)[:n]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.semilogy(freqs[1:], power[1:])
    ax.axvline(fn, color="r", ls="--", label=f"natural frequency {fn:.2f} Hz")
    ax.set_xlim(0, 10)
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("input power")
    ax.grid(True)
    ax.legend()
    ax.set_title(f"{cfg.experiment} {name}: input spectrum (averaged over episodes)")
    save(fig, os.path.join(cfg.plot_dir, f"{name}_spectrum.png"))
    plt.close("all")


def main():
    wanted = sys.argv[1:]
    existing = [m for m, _ in motor_dirs(cfg)]
    bad = [w for w in wanted if w not in existing]
    if bad:
        sys.exit(f"{os.path.abspath(cfg.experiment_dir)} 裡沒有 {', '.join(bad)}。"
                 f"有的: {', '.join(existing) or '(還沒收資料)'}")
    files = [(m, f) for kind in ("train", "test") for m, f in data_files(kind, cfg) if not wanted or m in wanted]
    if not files:
        sys.exit(f"{os.path.abspath(cfg.experiment_dir)} 底下沒有資料。先收資料: python3 collect.py train")
    for motor, path in sorted(files, key=lambda x: existing.index(x[0])):
        inspect(path, motor)


if __name__ == "__main__":
    main()
