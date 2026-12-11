"""每台馬達的 config, 以及讀「實驗資料夾底下所有馬達」的資料。不依賴 ROS。

結果的資料夾 (experiment = experiment.py 的 EXPERIMENT):
    results/<experiment>/experiment.py      收資料時用的設定 (最後一次 collect.py 存的副本)
    results/<experiment>/motor1/train.csv   第 1 台的訓練集
    results/<experiment>/motor1/test.csv    第 1 台的測試集
    results/<experiment>/motor2/...
    results/<experiment>/models/            用全部馬達的資料訓練的模型 (train.py)
    results/<experiment>/plots/             圖
    results/<experiment>/abcd_*.npz         學到的 ABCD (extract_abcd.py)

收資料 (collect.py) 照 experiment.py 的台數; 訓練、驗證 (train.py, validate.py ...) 讀這個實驗資料夾底下
「所有」motor<n>/ 的資料, 不管 experiment.py 現在寫幾台。
Isaac 的 run_headless.py 也 import 這裡, 所以 pandas 只在函式裡 import (Isaac 的 Python 沒有 pandas)。
"""

import glob
import os
import re
import sys
from dataclasses import replace

from .config import DEFAULT_CONFIG, USER
from .signals import check_signal_config


def name(cfg) -> str:
    return f"motor{cfg.motor}"


def motor_configs() -> list:
    """experiment.py 每台馬達一個 config。另外試算每個訊號, 自訂訊號有錯就在送出電壓之前停下。"""
    cfgs, errors = [], []
    for spec in USER["motors"]:
        cfg = replace(DEFAULT_CONFIG, motor=spec["motor"], amplitude=spec["amplitude"],
                      train_signals=spec["train"], test_signals=spec["test"])
        try:
            check_signal_config(cfg)
        except ValueError as e:
            errors.append(f"motor{cfg.motor}: {e}")
        cfgs.append(cfg)
    if errors:
        sys.exit("\n訊號設定有錯 (experiment.py 或 my_signals.py), 改好再執行:\n"
                 + "\n".join(f"  - {e}" for e in errors) + "\n")
    return cfgs


def motor_dirs(cfg=DEFAULT_CONFIG) -> list:
    """實驗資料夾底下所有的 motor<n>/, 依編號排序: [("motor1", 路徑), ...]。"""
    found = []
    for path in glob.glob(os.path.join(cfg.experiment_dir, "motor*")):
        m = re.fullmatch(r"motor([0-9]+)", os.path.basename(path))
        if m and os.path.isdir(path):
            found.append((int(m.group(1)), path))
    return [(f"motor{i}", path) for i, path in sorted(found)]


def data_files(kind: str, cfg=DEFAULT_CONFIG) -> list:
    """所有馬達的 <kind>.csv (kind = "train" 或 "test"), 有檔案的才列: [("motor1", 路徑), ...]。"""
    out = []
    for motor, path in motor_dirs(cfg):
        f = os.path.join(path, f"{kind}.csv")
        if os.path.exists(f):
            out.append((motor, f))
    return out


def read_all(kind: str, cfg=DEFAULT_CONFIG, verbose: bool = True):
    """讀所有馬達的 <kind>.csv 接成一個 DataFrame, 多一欄 motor; episode_id 重新編號 (0, 1, 2, ...)。

    沒有任何檔案時回傳 None。
    """
    import pandas as pd

    files = data_files(kind, cfg)
    if not files:
        return None
    frames, next_id = [], 0
    for motor, path in files:
        df = pd.read_csv(path)
        old_ids = sorted(df["episode_id"].unique())
        df["episode_id"] = df["episode_id"].map({old: next_id + i for i, old in enumerate(old_ids)})
        df.insert(1, "motor", motor)
        next_id += len(old_ids)
        frames.append(df)
        if verbose:
            kinds = df.groupby("episode_id")["signal_type"].first().value_counts()
            print(f"  {motor}: {len(old_ids):3d} 回合 ({', '.join(f'{k} x{v}' for k, v in kinds.items())})"
                  f"  {os.path.relpath(path, cfg.experiment_dir)}")
    if verbose and len(files) > 1:
        print(f"  合計 {next_id} 回合")
    return pd.concat(frames, ignore_index=True)


def extra_motor_dirs(cfgs) -> list:
    """實驗資料夾裡有、但 experiment.py 現在沒有的馬達 (以前收的, 訓練時一樣會被用到)。"""
    current = {name(c) for c in cfgs}
    return [m for m, _ in motor_dirs(cfgs[0]) if m not in current]


def preview_all() -> None:
    """python3 preview.py: 檢查設定, 每台畫一張波形與頻譜。"""
    from . import plots
    from .signals import preview

    cfgs = motor_configs()
    for cfg in cfgs:
        print(f"\n===== {name(cfg)} =====")
        preview(cfg)
    longest = max(sum(n for _, n in c.train_signals) for c in cfgs)
    minutes = longest * (DEFAULT_CONFIG.seq_len * DEFAULT_CONFIG.dt + 3) / 60
    print(f"\n設定沒有問題: 實驗 {DEFAULT_CONFIG.experiment}, {len(cfgs)} 台馬達, "
          f"訓練集同時收約 {minutes:.0f} 分鐘 (看回合最多的那台)。")
    print(f"結果會放在 {os.path.relpath(DEFAULT_CONFIG.experiment_dir)}/motor1 ~ motor{len(cfgs)}/"
          if len(cfgs) > 1 else f"結果會放在 {os.path.relpath(DEFAULT_CONFIG.experiment_dir)}/motor1/")
    extra = extra_motor_dirs(cfgs)
    if extra:
        print(f"注意: 這個實驗資料夾裡已經有 {', '.join(extra)} 的舊資料, 訓練時也會用到 "
              f"(不要的話把資料夾刪掉, 或換一個 EXPERIMENT 名稱)")
    print(f"圖: {os.path.relpath(DEFAULT_CONFIG.plot_dir)}/signals_preview_motor<n>.png")
    plots.show()
