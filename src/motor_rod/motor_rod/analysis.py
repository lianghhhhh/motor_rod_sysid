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


def _delay_features(x: np.ndarray, u: np.ndarray, delay: int):
    """一步預測的特徵 [theta, omega, sin(theta) - theta, u[k - delay]] 與目標 x[k+1]。

    多一項 sin(theta) - theta: 大振幅時線性模型本身就有誤差 (sin theta != theta),
    不加的話那些誤差會被誤判成「命令晚了一步」。小角度時這一項約為 0, 不影響。
    """
    ud = np.concatenate([np.zeros(delay), u])[:len(u)]
    feats = np.column_stack([x[:-1], np.sin(x[:-1, 0]) - x[:-1, 0], ud[:-1]])
    return feats, x[1:], ud


def _delay_fit(df: pd.DataFrame, delay: int, input_col: str = "cmd_u"):
    """用 _delay_features 做最小平方, 回傳 (係數 W, 殘差 RMS)。"""
    pairs = [_delay_features(x, u, delay)[:2] for x, u in episode_arrays(df, input_col=input_col)]
    Z, Y = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
    W, *_ = np.linalg.lstsq(Z, Y, rcond=None)
    return W, float(np.sqrt(np.mean((Y - Z @ W) ** 2)))


def late_steps(df: pd.DataFrame, delay: int, input_col: str = "cmd_u"):
    """逐步找「命令晚了一步才生效」的步數。回傳 (晚一步的步數, 看得出來的步數)。

    先用 delay 擬合一步預測。若第 k 步實際作用的是 u[k-delay-1] (晚一步), 殘差會正好被 delay + 1 解釋掉。
    只看輸入有明顯變化的步 (PRBS 維持同一準位時, 晚一步也看不出差別)。
    「早一步」不算: 命令一定是收到這一步的狀態之後才送, 不可能提早生效。
    """
    W, _ = _delay_fit(df, delay, input_col)
    b_norm = np.linalg.norm(W[-1])
    late = informative = 0
    for x, u in episode_arrays(df, input_col=input_col):
        f_now, y, ud = _delay_features(x, u, delay)
        f_late = _delay_features(x, u, delay + 1)[0]
        r_now = np.linalg.norm(y - f_now @ W, axis=1)
        r_late = np.linalg.norm(y - f_late @ W, axis=1)
        change = np.abs(b_norm * np.diff(np.concatenate([[0.0], ud])))[:-1]
        seen = change > 1e-3
        informative += int(seen.sum())
        late += int((seen & (r_late < 0.3 * r_now) & (r_now > 0.5 * change)).sum())
    return late, informative


def report_delay(df: pd.DataFrame, cfg) -> int:
    """比較不同命令延遲的一步預測殘差, 印出結果並回傳最佳延遲。

    用的是 cmd_u (送出的命令): 延遲對了, 一步預測幾乎完美; 錯一步殘差就大好幾倍。
    另外逐步檢查有沒有「偶爾晚一步」(時序不穩定), 見 late_steps。
    """
    if "cmd_u" not in df.columns or df["cmd_u"].abs().max() == 0:
        return cfg.command_delay_steps
    res = {d: _delay_fit(df, d)[1] for d in range(4)}
    best = min(res, key=res.get)
    late, seen = late_steps(df, best)
    unstable = seen > 0 and late > 0.01 * seen
    if best == cfg.command_delay_steps and not unstable:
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
    if unstable:
        print(f"  警告: 輸入有變化的 {seen} 步裡, 有 {late} 步 ({late / seen * 100:.1f}%) 的命令晚了一步才生效,"
              f" 時序不穩定 (電腦太忙?), 建議重收。")
    return best
