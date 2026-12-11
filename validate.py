"""Inference: 用學到的模型對這個實驗「所有馬達」的測試集做開迴路模擬, 跟實際量到的比較。

    python3 validate.py

測試資料: results/<experiment>/motor*/test.csv 全部 (每台的測試波形都不一樣, 合起來是一份比較大的測試集)。
每個測試回合從 x0 = 0 開始只餵 input_u (不看量到的角度), 一路預測到回合結束:
  - 學到的 ABCD (extract_abcd.py 存的矩陣)
  - 非線性模型另外跑「整個 NSSM」, 用來看線性化損失了多少
  - 答案的 ABCD (由物理參數推導), 當作標準
印兩張表: 全部測試資料的 R^2 / RMSE, 以及每台馬達各自的 R^2。
每台馬達畫前幾個測試回合的曲線 (results/<experiment>/plots/validate_*.png)。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from motor_rod import ss_tools  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.dataset import load_episodes  # noqa: E402
from motor_rod.model import Scaler, load_model  # noqa: E402
from motor_rod.motors import read_all  # noqa: E402
from motor_rod.plots import plt, save  # noqa: E402

from extract_abcd import _pad  # noqa: E402


def r2(y, pred):
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / np.maximum(ss_tot, 1e-12)


def simulate_abcd(abcd, u):
    return [ss_tools.simulate(*abcd, u[i]) for i in range(len(u))]


def simulate_nssm(u):
    """整個非線性 NSSM 的開迴路預測 (物理單位)。"""
    model = load_model(cfg)
    scaler = Scaler.load(cfg.scaler_path)
    with torch.no_grad():
        un = torch.tensor(u) / scaler.u_scale
        return list((model(un, torch.zeros(len(u), cfg.state_dim)) * scaler.y_scale).numpy())


def plot_episode(ep, title, u, y, curves, filename):
    """curves: {label: (預測 list, 線型)}。"""
    names = list(cfg.target_cols)
    t = np.arange(cfg.seq_len) * cfg.dt
    fig, axes = plt.subplots(len(names) + 1, 1, figsize=(12, 3 * (len(names) + 1)), sharex=True)
    axes[0].plot(t, u[ep, :, 0], "k")
    axes[0].set_ylabel("input_u [V]")
    for j, n in enumerate(names):
        ax = axes[j + 1]
        ax.plot(t, y[ep, :, j], "k", lw=2, label="measured")
        for text, (preds, style) in curves.items():
            ax.plot(t, preds[ep][:, j], style, lw=1.5, label=text)
        ax.set_ylabel(n)
        ax.grid(True)
    axes[1].legend(loc="upper right")
    axes[-1].set_xlabel("time [s]")
    fig.suptitle(f"{cfg.experiment}: {title}, open-loop from x0 = 0")
    save(fig, os.path.join(cfg.plot_dir, filename))
    plt.close(fig)


def main():
    if not os.path.exists(cfg.matrix_path):
        sys.exit(f"找不到 {os.path.abspath(cfg.matrix_path)}, 先跑 python3 train.py 和 python3 extract_abcd.py")
    print(f"實驗 {cfg.experiment}: 測試資料")
    df = read_all("test", cfg)
    if df is None:
        sys.exit(f"{os.path.abspath(cfg.experiment_dir)} 底下沒有任何 motor*/test.csv, "
                 f"先收測試集: python3 collect.py test")
    u, y, kinds, motors = load_episodes(df, cfg)
    u, y = u.numpy(), y.numpy()
    motors = np.array(motors)
    print("每個回合都從 x0 = 0 只餵 input_u\n")

    m = np.load(cfg.matrix_path)
    answer = (m["A_true"], m["B_true"], m["C_true"], m["D_true"])
    learned = simulate_abcd((m["A"], m["B"], m["C"], m["D"]), u)
    rows = [("學到的 ABCD", learned)]
    curves = {"learned ABCD": (learned, "r:")}
    if cfg.model_type == "nonlinear":
        full = simulate_nssm(u)
        rows.append(("整個 NSSM", full))
        curves["full nonlinear NSSM"] = (full, "g-.")
    truth = simulate_abcd(answer, u)
    rows.append(("答案 ABCD", truth))
    curves["answer ABCD"] = (truth, "b--")

    # --- 全部測試資料 ---
    names = list(cfg.target_cols)
    Y = np.concatenate(y)
    widths = [14] + [16, 18] * len(names)
    header = ["模型"] + [h for n in names for h in (f"R2 {n}", f"RMSE {n}")]
    print(f"全部測試資料 ({len(u)} 回合)")
    print("".join(_pad(h, w) for h, w in zip(header, widths)))
    print("-" * sum(widths))
    for label, preds in rows:
        P = np.concatenate(preds)
        score, rmse = r2(Y, P), np.sqrt(np.mean((Y - P) ** 2, axis=0))
        cells = [label] + [c for j in range(len(names)) for c in (f"{score[j] * 100:.3f}%", f"{rmse[j]:.3e}")]
        print("".join(_pad(c, w) for c, w in zip(cells, widths)))

    # --- 每台馬達 ---
    order = list(dict.fromkeys(motors))
    if len(order) > 1:
        print("\n每台馬達的測試集 (R2 = 各輸出的平均)")
        widths = [10, 8, 24] + [16] * len(rows)
        print("".join(_pad(h, w) for h, w in zip(["馬達", "回合", "訊號"] + [f"R2 {r[0]}" for r in rows], widths)))
        print("-" * sum(widths))
        for motor in order:
            idx = np.flatnonzero(motors == motor)
            Ym = np.concatenate(y[idx])
            kinds_m = sorted({kinds[i] for i in idx})
            cells = [motor, str(len(idx)), ", ".join(kinds_m)]
            cells += [f"{r2(Ym, np.concatenate([preds[i] for i in idx])).mean() * 100:.3f}%" for _, preds in rows]
            print("".join(_pad(c, w) for c, w in zip(cells, widths)))

    print("\nR^2 越接近「答案 ABCD」越好。答案也到不了 100%: 它是 sin(theta) ~ theta 線性化的模型,")
    print("振幅越大差越多。學到的跟答案差不多準, 就代表辨識成功。")

    # --- 圖: 每台馬達畫 viz_test_episodes 指定的回合 ---
    print("")
    for motor in order:
        idx = np.flatnonzero(motors == motor)
        for k in cfg.viz_test_episodes:
            if k < len(idx):
                ep = idx[k]
                plot_episode(ep, f"{motor} test episode {k} ({kinds[ep]})", u, y, curves,
                             f"validate_{cfg.model_type}_dim{cfg.state_dim}_{motor}_ep{k}.png")


if __name__ == "__main__":
    main()
