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


def measure_delay(df: pd.DataFrame, input_col: str = "cmd_u"):
    """量命令延遲 d (u[k] 用來積分出 x[k+d], d = 1 是最小值)。沒有輸入、看不出來時回傳 None。"""
    if input_col not in df.columns or df[input_col].abs().max() == 0:
        return None
    return 1 + min(range(4), key=lambda lag: _delay_fit(df, lag, input_col)[1])


def bad_steps(df: pd.DataFrame, lag: int, input_col: str = "cmd_u"):
    """逐步找命令沒有準時生效的步數: 晚了一步, 或 Isaac 沒等到命令、那一步力矩給 0。

    回傳 (沒準時的步數, 看得出來的步數)。lag = d - 1。
    先用 lag 擬合一步預測。若第 k 步實際作用的是 u[k-lag-1] (晚一步) 或 0 (沒等到), 殘差會正好被它解釋掉。
    只看輸入有明顯變化、或電壓不是 0 的步 (其他步沒準時也看不出差別, 也不影響資料)。
    「早一步」不算: 命令一定是收到這一步的狀態之後才送, 不可能提早生效。
    """
    W, _ = _delay_fit(df, lag, input_col)
    b_norm = np.linalg.norm(W[-1])
    bad = informative = 0
    for x, u in episode_arrays(df, input_col=input_col):
        f_now, y, ud = _delay_features(x, u, lag)
        r_now = np.linalg.norm(y - f_now @ W, axis=1)
        is_bad, seen = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        for actual in (np.concatenate([[0.0], ud[:-1]]), np.zeros(len(ud))):
            f = f_now.copy()
            f[:, -1] = actual[:-1]
            r = np.linalg.norm(y - f @ W, axis=1)
            change = b_norm * np.abs(ud - actual)[:-1]
            visible = change > 1e-3
            seen |= visible
            is_bad |= visible & (r < 0.3 * r_now) & (r_now > 0.5 * change)
        informative += int(seen.sum())
        bad += int(is_bad.sum())
    return bad, informative


def report_delay(df: pd.DataFrame, cfg):
    """比較不同命令延遲的一步預測殘差, 印出結果並回傳量到的延遲 d。

    用的是 cmd_u (送出的命令): 延遲對了, 一步預測幾乎完美; 錯一步殘差就大好幾倍。
    另外逐步檢查有沒有命令沒準時生效, 見 bad_steps。
    """
    d = measure_delay(df)
    if d is None:
        return cfg.command_delay
    bad, seen = bad_steps(df, d - 1)
    if d == cfg.command_delay:
        print(f"  命令延遲: d = {d} (x[k+{d}] 用 u[k] 算), 跟 config 一致")
    elif measure_delay(df, "input_u") == 1:
        print(f"  命令延遲: d = {d}, 是舊接法 (改用 pre-step 之前) 收的資料。input_u 已經對齊, 仍然可以訓練")
    else:
        print(f"  警告: 命令延遲是 d = {d}, 但 config 是 {cfg.command_delay}, input_u 欄位沒有對齊, 不要用這份資料。")
        print("        重跑 build_scene.py, 在 Isaac 重新開啟 motor_rod.usd 再重收; 見 README「命令延遲」。")
        for lag in range(4):
            print(f"        d = {lag + 1}: 一步預測殘差 RMS {_delay_fit(df, lag)[1]:.2e}" + (" <- 最佳" if lag + 1 == d else ""))
    if bad:
        print(f"  警告: 看得出來的 {seen} 步裡, 有 {bad} 步的命令沒有準時生效 (電腦太忙?), 建議重收。")
    return d
