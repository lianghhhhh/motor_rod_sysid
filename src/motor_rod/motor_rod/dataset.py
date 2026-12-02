"""回合資料集: 一個樣本 = 一整個回合 (從靜止開始, 所以初始狀態 x0 = 0)。"""

import numpy as np
import pandas as pd
import torch


def load_episodes(path: str, cfg):
    """讀 CSV, 回傳 u [N, T, m], y [N, T, p] (物理單位) 與每回合的 signal_type。"""
    df = pd.read_csv(path)
    missing = [c for c in cfg.input_cols + cfg.target_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} 沒有欄位 {missing}")
    us, ys, kinds, dropped = [], [], [], 0
    for _, g in df.groupby("episode_id"):
        if len(g) != cfg.seq_len:
            dropped += 1
            continue
        us.append(g[list(cfg.input_cols)].to_numpy(dtype=np.float32))
        ys.append(g[list(cfg.target_cols)].to_numpy(dtype=np.float32))
        kinds.append(g["signal_type"].iloc[0] if "signal_type" in g else "?")
    if dropped:
        print(f"注意: {dropped} 個回合長度不是 {cfg.seq_len}, 已略過")
    if not us:
        raise ValueError(f"{path} 沒有長度為 {cfg.seq_len} 的回合 (episode_len + reset_len)")
    return torch.tensor(np.array(us)), torch.tensor(np.array(ys)), kinds


def stratified_split(kinds, val_ratio: float):
    """每種訊號各自固定間隔抽驗證回合, 讓驗證集裡每種訊號都有。"""
    stride = max(2, round(1.0 / val_ratio))
    buckets = {}
    for i, k in enumerate(kinds):
        buckets.setdefault(k, []).append(i)
    train, val = [], []
    for idx in buckets.values():
        held = set(idx[stride // 2::stride]) or {idx[-1]}
        val += sorted(held)
        train += [i for i in idx if i not in held]
    if not train:       # 回合太少時至少留一個訓練
        train, val = val[:1], val[1:]
    return sorted(train), sorted(val)
