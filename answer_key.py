"""印出「正確答案」: 由物理參數推導的連續/離散 ABCD、傳遞函數、極點。

    python3 answer_key.py

傳遞函數與直流增益要在 config.py 設 detailed_report = True 才會印。
推導過程寫在 src/motor_rod/motor_rod/plant.py 的開頭。
結果也會存到 results/<experiment>/answer_key.npz。
"""

import os
import sys

# 放在最前面: 永遠用 src/ 裡的 config.py, 不會用到 install/ 裡舊的副本
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402

from motor_rod import plant  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402


def main():
    print(plant.describe(cfg))
    A, B, C, D = plant.discrete_abcd(cfg)
    if cfg.detailed_report:
        transfer_functions(A, B, C, D)

    os.makedirs(cfg.experiment_dir, exist_ok=True)
    path = os.path.join(cfg.experiment_dir, "answer_key.npz")
    A_c, B_c, _, _ = plant.continuous_abcd(cfg)
    np.savez(path, A=A, B=B, C=C, D=D, A_c=A_c, B_c=B_c, dt=np.array(cfg.dt))
    print(f"\n已存到 {os.path.abspath(path)}")


def transfer_functions(A, B, C, D):
    """傳遞函數與直流增益 (config.py 的 detailed_report = True 才印)。"""
    try:
        import control as ct
        print("\n離散傳遞函數 G(z) = C (zI - A)^-1 B + D (每個輸出一個):")
        for i, name in enumerate(cfg.target_cols):
            tf = ct.ss2tf(ct.ss(A, B, C[i:i + 1], D[i:i + 1], cfg.dt))
            num = np.trim_zeros(np.ravel(tf.num[0][0]), "f")
            den = np.ravel(tf.den[0][0])
            print(f"  u -> {name}:  num = {num}   den = {den}")
        print(f"直流增益 (u -> y): {np.ravel(ct.dcgain(ct.ss(A, B, C, D, cfg.dt)))}")
    except ImportError:
        print("\n(沒有安裝 python-control, 略過傳遞函數)")


if __name__ == "__main__":
    main()
