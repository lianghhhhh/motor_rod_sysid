"""檢查收到的資料。

    python3 plot_data.py

讀 results/<experiment>/data/ 底下每一份 CSV, 印出回合數、訊號種類、最大擺角、命令延遲,
並畫出前幾個回合的波形與輸入頻譜 (要涵蓋共振頻率, 否則學不到那附近的行為)。
"""

import glob
import os
import sys

# 放在最前面: 永遠用 src/ 裡的 config.py, 不會用到 install/ 裡舊的副本
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from motor_rod import plant  # noqa: E402
from motor_rod.analysis import report_delay  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.plots import plt, save, show  # noqa: E402

SHOW_EPISODES = 3


def inspect(path):
    name = os.path.splitext(os.path.basename(path))[0]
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
    fig.suptitle(f"{name}: first {SHOW_EPISODES} episodes (dashed: excitation ends)")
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
    ax.set_title(f"{name}: input spectrum (averaged over episodes)")
    save(fig, os.path.join(cfg.plot_dir, f"{name}_spectrum.png"))


def main():
    files = sorted(glob.glob(os.path.join(cfg.data_dir, "*.csv")))
    if not files:
        print(f"{os.path.abspath(cfg.data_dir)} 底下沒有 CSV。先收資料 (ros2 run motor_rod data_collector train)")
        return
    for path in files:
        inspect(path)
    show()


if __name__ == "__main__":
    main()
