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

# 一次跑幾台馬達 (1 ~ 5)。Isaac 場景就蓋幾台, 全部同時收資料。
# 要跟下面 MOTORS 的台數一樣。改了之後要重新產生 Isaac 場景 (build_scene.py),
# 再在 Isaac 重新開啟 isaac_usd/motor_rod.usd (見 README 步驟 2)。
NUM_MOTORS = 2

# 電壓振幅 (V): 每個訊號都是 -1 ~ 1 的波形, 乘上振幅變成電壓。
#   0.3 V -> 最大擺角約 0.27 rad, 答案的線性模型誤差 < 1%
#   0.6 V 以上 -> sin(theta) ~ theta 越來越不準, 學到的 ABCD 會跟答案越差越多
AMPLITUDE = 0.3

# 每台馬達的訊號: {"訊號名稱": 回合數, ...}, 可以混用好幾種。
#   train      訓練集。每回合 = 10 s 激勵 + 5 s 歸零
#   test       測試集, 拿來驗證模型。用訓練時沒看過的訊號最能看出模型好不好
#   amplitude  (可省略) 這台自己的振幅 (V), 沒寫就用上面的 AMPLITUDE
# 訊號名稱: 內建的 PRBS, CHIRP, MULTISINE, RAMPS, NOISE, 或 my_signals.py 裡 CUSTOM 的名字。
# 每台的波形都不一樣 (就算設定一樣): 例如 4 台都寫 {"PRBS": 10}, 等於同時收 40 個不同的回合。
MOTORS = {
    "motor1": {"train": {"PRBS": 2, "SINE": 1}, "test": {"MULTISINE": 2}},
    "motor2": {"train": {"CHIRP": 3}, "test": {"MULTISINE": 2}},
}
