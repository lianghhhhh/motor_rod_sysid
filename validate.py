"""用 ABCD 在測試資料上做開迴路模擬, 跟實際量到的比較。

    python3 validate.py

讀 extract_abcd.py 存的矩陣與 results/<experiment>/data/test.csv, 每個測試回合從
x0 = 0 開始只餵 input_u, 比較三條曲線:
  - 量到的 (Isaac)
  - 答案的 ABCD (由物理參數推導)
  - 學到的 ABCD
非線性模型另外畫「整個 NSSM」的預測, 用來看線性化損失了多少。
"""

import os
import sys

# 放在最前面: 永遠用 src/ 裡的 config.py, 不會用到 install/ 裡舊的副本
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from motor_rod import ss_tools  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.dataset import load_episodes  # noqa: E402
from motor_rod.model import Scaler, load_model  # noqa: E402
from motor_rod.plots import plt, save, show  # noqa: E402


def r2(y, pred):
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1 - ss_res / np.maximum(ss_tot, 1e-12)


def main():
    for path, hint in ((cfg.matrix_path, "extract_abcd.py"), (cfg.test_file, "收測試集 (ros2 run motor_rod data_collector test)")):
        if not os.path.exists(path):
            sys.exit(f"找不到 {os.path.abspath(path)}, 先跑 {hint}")
    m = np.load(cfg.matrix_path)
    learned = (m["A"], m["B"], m["C"], m["D"])
    answer = (m["A_true"], m["B_true"], m["C_true"], m["D_true"])
    u, y, kinds = load_episodes(cfg.test_file, cfg)
    u, y = u.numpy(), y.numpy()

    full = None
    if cfg.model_type == "nonlinear":
        model = load_model(cfg)
        scaler = Scaler.load(cfg.scaler_path)
        with torch.no_grad():
            un = torch.tensor(u) / scaler.u_scale
            full = (model(un, torch.zeros(len(u), cfg.state_dim)) * scaler.y_scale).numpy()

    print(f"測試集: {os.path.abspath(cfg.test_file)}, {len(u)} 回合 ({', '.join(sorted(set(kinds)))})")
    names = list(cfg.target_cols)
    rows = {"答案 ABCD": [], "學到的 ABCD": []}
    if full is not None:
        rows["整個非線性 NSSM"] = []
    for i in range(len(u)):
        rows["答案 ABCD"].append(ss_tools.simulate(*answer, u[i]))
        rows["學到的 ABCD"].append(ss_tools.simulate(*learned, u[i]))
        if full is not None:
            rows["整個非線性 NSSM"].append(full[i])

    print(f"\n{'模型':<18}" + "".join(f"{'R2 ' + n:>18}{'RMSE ' + n:>20}" for n in names))
    for label, preds in rows.items():
        P, Y = np.concatenate(preds), np.concatenate(y)
        score = r2(Y, P)
        rmse = np.sqrt(np.mean((Y - P) ** 2, axis=0))
        print(f"{label:<16}" + "".join(f"{score[j] * 100:17.3f}%{rmse[j]:20.3e}" for j in range(len(names))))
    print("\n答案 ABCD 的誤差來自 sin(theta) ~ theta 的線性化, 以及 (Isaac 資料) PhysX 的積分誤差;")
    print("學到的 ABCD 跟答案差不多準, 就代表辨識成功。振幅越大, 線性模型 (包括答案) 越不準。")

    for ep in cfg.viz_test_episodes:
        if ep >= len(u):
            continue
        t = np.arange(cfg.seq_len) * cfg.dt
        fig, axes = plt.subplots(len(names) + 1, 1, figsize=(12, 3 * (len(names) + 1)), sharex=True)
        axes[0].plot(t, u[ep, :, 0], "k")
        axes[0].set_ylabel("input_u [V]")
        for j, n in enumerate(names):
            ax = axes[j + 1]
            ax.plot(t, y[ep, :, j], "k", lw=2, label="measured")
            ax.plot(t, rows["答案 ABCD"][ep][:, j], "b--", label="answer ABCD")
            ax.plot(t, rows["學到的 ABCD"][ep][:, j], "r:", lw=2, label="learned ABCD")
            if full is not None:
                ax.plot(t, full[ep][:, j], "g-.", label="full nonlinear NSSM")
            ax.set_ylabel(n)
            ax.grid(True)
        axes[1].legend(loc="upper right")
        axes[-1].set_xlabel("time [s]")
        fig.suptitle(f"test episode {ep} ({kinds[ep]}), open-loop from x0 = 0")
        save(fig, os.path.join(cfg.plot_dir, f"validate_{cfg.model_type}_dim{cfg.state_dim}_ep{ep}.png"))
    show()


if __name__ == "__main__":
    main()
