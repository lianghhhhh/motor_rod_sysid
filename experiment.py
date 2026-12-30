"""實驗設定 —— 要改的兩個檔案之一 (另一個是 my_signals.py: 自訂訊號)。

改完先預覽 (會檢查這個檔案和 my_signals.py, 畫出每台馬達的波形與頻譜, 不用開 Isaac):
    python3 preview.py

完整步驟見 README。結果放在 results/<EXPERIMENT>/:
    motor1/train.csv, motor1/test.csv, motor2/..., models/, plots/
訓練 (train.py) 和驗證 (validate.py) 會用這個實驗資料夾底下「所有馬達」的資料, 訓練出一個模型。
"""

# 實驗名稱 = 結果的資料夾 results/<EXPERIMENT>/。
# 每換一組設定就換一個名字, 才不會跟之前的資料混在一起 (英文、數字、中文、_ - ., 不能有空白)。
EXPERIMENT = "lab1"

# 一次跑幾台馬達 (1 ~ 8)。Isaac 場景就蓋幾台, 全部同時收資料。
# 要跟下面 MOTORS 的台數一樣。改了之後要重新產生 Isaac 場景 (build_scene.py),
# 再在 Isaac 重新開啟 isaac_usd/motor_rod.usd (見 README 步驟 2)。
NUM_MOTORS = 3

# 電壓振幅 (V): 每個訊號都是 -1 ~ 1 的波形, 乘上振幅變成電壓。
#   0.3 V -> 最大擺角約 0.27 rad, 答案的線性模型誤差 < 1%
#   0.6 V 以上 -> sin(theta) ~ theta 越來越不準, 學到的 ABCD 會跟答案越差越多
#   1.5 V -> 階段二用 (見 README「階段二」), 最大擺角約 1.5 rad; 再大會觸發安全停止 (1.6 rad)
AMPLITUDE = 0.3

# 模型 (可省略, 預設 "linear"): "linear" 線性, "nonlinear" 非線性 (階段二用)。
# 只影響訓練與驗證, 改了不用重收資料, 直接重跑 train.py、extract_abcd.py、validate.py。
MODEL = "linear"

# 訓練 (可省略): 每種模型各一個數字, 訓練時用 MODEL 那一種。改了一樣不用重收資料, 重跑 train.py 就好。
#   EPOCHS         整份訓練資料看幾遍。loss 曲線 (results/<EXPERIMENT>/models/loss_*.png) 到最後還在下降 -> 調大
#   LEARNING_RATE  每一步調整多少。loss 劇烈跳動或變大 -> 調小; 下降太慢 -> 調大。訓練中會自動慢慢變小
EPOCHS = {"linear": 300, "nonlinear": 800}
LEARNING_RATE = {"linear": 0.01, "nonlinear": 0.003}

# 每台馬達的訊號: {"訊號名稱": 回合數, ...}, 可以混用好幾種。
#   train      訓練集。每回合 = 10 s 激勵 + 5 s 歸零
#   test       測試集, 拿來驗證模型。用訓練時沒看過的訊號最能看出模型好不好
#   amplitude  (可省略) 這台自己的振幅 (V), 沒寫就用上面的 AMPLITUDE
# 訊號名稱: 內建的 PRBS, CHIRP, MULTISINE, RAMPS, NOISE, 或 my_signals.py 裡 CUSTOM 的名字。
# 每台的波形都不一樣 (就算設定一樣): 例如 4 台都寫 {"PRBS": 10}, 等於同時收 40 個不同的回合。
MOTORS = {
    "motor1": {"train": {"PRBS": 2, "SINE": 1}, "test": {"MULTISINE": 2}},
    "motor2": {"train": {"CHIRP": 3}, "test": {"MULTISINE": 2}},
    "motor3": {"train": {"RAMPS": 2}, "test": {"PRBS": 2}},
}
