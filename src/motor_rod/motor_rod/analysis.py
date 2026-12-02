"""資料檢查用的小工具 (純 NumPy/pandas, 不依賴 ROS, 收集器和 plot_data.py 共用)。"""

import numpy as np
import pandas as pd


def episode_arrays(df: pd.DataFrame, state_cols=("pos_motor", "vel_motor"), input_col="input_u"):
    """依 episode_id 切開, 回傳 [(x[T, n], u[T]), ...]。"""
    out = []
    for _, g in df.groupby("episode_id"):
        out.append((g[list(state_cols)].to_numpy(dtype=float), g[input_col].to_numpy(dtype=float)))
    return out


def least_squares_ab(df: pd.DataFrame, input_col="input_u", delay: int = 0):
    """最小平方法解 x[k+1] = A x[k] + B u[k - delay] (狀態直接量得到時的最簡單辨識)。

    回傳 A, B, 殘差 RMS。
    """
    Z, Y = [], []
    for x, u in episode_arrays(df, input_col=input_col):
        u = np.concatenate([np.zeros(delay), u])[:len(u)]
        Z.append(np.hstack([x[:-1], u[:-1, None]]))
        Y.append(x[1:])
    Z, Y = np.vstack(Z), np.vstack(Y)
    theta, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    n = Y.shape[1]
    resid = Y - Z @ theta
    return theta[:n].T, theta[n:].T, float(np.sqrt(np.mean(resid ** 2)))


def report_delay(df: pd.DataFrame, cfg) -> int:
    """比較不同命令延遲的一步預測殘差, 印出結果並回傳最佳延遲。

    用的是 cmd_u (送出的命令): 延遲對了, 一步預測幾乎完美; 錯一步殘差就大幾十倍。
    """
    if "cmd_u" not in df.columns or df["cmd_u"].abs().max() == 0:
        return cfg.command_delay_steps
    res = {d: least_squares_ab(df, "cmd_u", d)[2] for d in range(4)}
    best = min(res, key=res.get)
    clear = res[best] * 5 <= sorted(res.values())[1]
    if best == cfg.command_delay_steps and clear:
        print(f"  命令延遲: {best} 步, 跟 config 一致 (input_u 已對齊)")
        return best
    # 有問題才印整張表, 方便判斷
    print("  命令延遲檢查 (用 cmd_u 做一步預測的殘差 RMS, 越小越對):")
    for d, r in res.items():
        mark = " <- 最佳" if d == best else ""
        mark += "  (config)" if d == cfg.command_delay_steps else ""
        print(f"    延遲 {d} 步: {r:.2e}{mark}")
    if best != cfg.command_delay_steps:
        print(f"  警告: 量到的延遲是 {best} 步, 但 config 是 {cfg.command_delay_steps} 步, "
              f"input_u 欄位會對不齊。")
        print("        可能是 Isaac 跑得比即時快太多, 或 ROS 來回太慢; 見 README「命令延遲」。")
    elif res[best] * 5 > sorted(res.values())[1]:
        print("  警告: 最佳延遲跟次佳的差距不明顯, 時序可能不穩定 (有時 1 步有時 2 步)。")
    return best
