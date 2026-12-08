"""輸入訊號設定 —— 只需要改這個檔案。

    python3 my_signals.py      # 預覽每種訊號的波形與頻譜 (不用開 Isaac), 也會檢查設定有沒有錯

預覽滿意後收資料、訓練、比對:
    ros2 run motor_rod data_collector train
    ros2 run motor_rod data_collector test
    python3 train.py && python3 extract_abcd.py && python3 validate.py

每換一組訊號就換一個 EXPERIMENT 名稱, 結果放在 results/<EXPERIMENT>/, 不會蓋掉之前的。
"""

import numpy as np

EXPERIMENT = "lab1_linear" # 這一輪的名稱, 結果放在 results/<EXPERIMENT>/ 

# 振幅 (V): 每個訊號都是 -1 ~ 1 的波形, 乘上 AMPLITUDE 變成電壓。
#   0.3 V -> 最大擺角約 0.27 rad, 答案的線性模型誤差 < 1%
#   0.6 V 以上 -> sin(theta) ~ theta 越來越不準, 學到的 ABCD 會跟答案越差越多
AMPLITUDE = 0.3

# 訓練集: (訊號名稱, 回合數)。每回合 = 10 s 激勵 + 5 s 歸零, 40 回合約 15 分鐘。
TRAIN = [
    ("PRBS", 16),
    ("CHIRP", 8),
    ("MULTISINE", 8),
    ("RAMPS", 8),
]

# 測試集: 拿來驗證模型, 用訓練時沒看過的訊號最能看出模型好不好。
TEST = [
    ("MULTISINE", 5),
]

# ----------------------------------------------------------------------
# 內建訊號與參數 (改參數就好, 名稱不要改)
#   PRBS       隨機正負方波, 每個準位維持 (最少, 最多) 步 (1 步 = 1/60 s)
#   CHIRP      線性掃頻, (起始, 結束) Hz
#   MULTISINE  (最低, 最高) Hz 之間 10 個正弦相加
#   RAMPS      斜坡 + 保持, 每段的頻率範圍 (Hz)
#   NOISE      白雜訊 (參數沒有用到)
# 系統的共振頻率約 0.95 Hz: 訊號的頻率範圍要涵蓋它, 才學得到共振 (極點)。
# ----------------------------------------------------------------------
BUILTIN = {
    "PRBS": (6, 60),
    "CHIRP": (0.1, 3.0),
    "MULTISINE": (0.1, 3.0),
    "RAMPS": (0.2, 1.5),
    "NOISE": (0, 0),
}


# ----------------------------------------------------------------------
# 自訂訊號: 寫一個函式, 加進下面的 CUSTOM, 就能在 TRAIN / TEST 裡用它的名字。
#   t   : 時間陣列 (s), 0 ~ 10 s, 間隔 1/60 s
#   rng : 亂數產生器 (每回合不同、但每次執行都一樣), 例如 rng.uniform(0.5, 2.0)
#   回傳: 跟 t 一樣長的陣列, 值在 -1 ~ 1 之間 (開頭 0.2 s 會自動淡入, 避免突然的衝擊)
# ----------------------------------------------------------------------
def sine(t, rng):
    """單一頻率的正弦波, 每回合隨機挑 0.3 ~ 2 Hz。"""
    f = rng.uniform(0.3, 2.0)
    return np.sin(2 * np.pi * f * t)


def steps(t, rng):
    """每 2 秒跳到一個隨機電壓。"""
    levels = rng.uniform(-1, 1, size=int(t[-1] // 2) + 1)
    return levels[(t // 2).astype(int)]


def square_1hz(t, rng):
    """1 Hz 方波 (很接近共振頻率)。"""
    return np.sign(np.sin(2 * np.pi * 1.0 * t))


CUSTOM = {
    "SINE": sine,
    "STEPS": steps,
    "SQUARE_1HZ": square_1hz,
}


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))
    from motor_rod.signals import preview
    preview()
