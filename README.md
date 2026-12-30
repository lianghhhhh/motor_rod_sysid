# 馬達連桿系統辨識：用 Isaac Sim 收資料、訓練模型、比對 ABCD 矩陣

Isaac Sim 裡有好幾台一模一樣的馬達，每台轉軸上固定一根連桿，受重力下垂，像一個單擺。操作步驟：

1. **改兩個檔案並確認**：在 `experiment.py`、`my_signals.py` 決定實驗名稱、幾台馬達、每台送什麼電壓訊號幾回合，用 `preview.py` 檢查
2. **畫 Isaac 場景**：照台數產生場景，在 Isaac 打開並按 Play
3. **收資料**：透過 ROS 2 把電壓送進 Isaac，所有馬達同時記錄連桿的角度 θ 與角速度 ω
4. **訓練**：用這個實驗所有馬達的資料，訓練一個狀態空間模型 `x[k+1] = A x[k] + B u[k]`、`y = C x + D u`
5. **驗證**：把學到的 A、B、C、D 跟物理公式推導的正確答案比較，再在測試資料上做預測 (inference)

```
 1 改檔案並確認                     2 畫 Isaac 場景
 experiment.py ─┬─► preview.py      build_scene.py ──► isaac_usd/motor_rod.usd ──► Isaac GUI 打開, Play
 my_signals.py ─┘                                                                     ▲
                                                                                      │ ROS 2
 3 收資料        python3 collect.py train / test ◄────────────────────────────────────┘
                           │  /motor<n>/joint_command, /motor<n>/joint_states (每台自己的 topic)
                           ▼
                 results/<實驗名稱>/motor1/train.csv, test.csv, motor2/...
                           ▼  (讀這個實驗底下所有馬達的資料)
 4 訓練          train.py                    訓練一個模型
                           ▼
 5 驗證          answer_key.py ──► extract_abcd.py ──► validate.py
                 正確答案          比對 ABCD           在所有測試資料上預測
```

**只需要改兩個檔案：**

| 檔案 | 改什麼 |
|---|---|
| [experiment.py](experiment.py) | 實驗名稱、幾台馬達、每台的訓練/測試訊號與回合數、振幅、模型與訓練參數 |
| [my_signals.py](my_signals.py) | 自己設計新的訊號、改內建訊號的參數 (不需要時可以不動) |

其他設定 (機構尺寸、馬達參數、模型) 使用預設值即可。

---

## 目錄

1. [環境](#1-環境)
2. [執行步驟](#2-執行步驟)
3. [設計實驗 (experiment.py 與 my_signals.py)](#3-設計實驗-experimentpy-與-my_signalspy)
4. [正確答案怎麼來的](#4-正確答案怎麼來的)
5. [怎麼看結果](#5-怎麼看結果)
6. [可以做的實驗](#6-可以做的實驗)
7. [常見問題](#7-常見問題)
8. [檔案說明](#8-檔案說明)
9. [附錄](#9-附錄)

---

## 1. 環境

需要兩個東西，都已經準備好了：

| | 做什麼 | 在哪裡 |
|---|---|---|
| **Isaac Sim 5.1** | 物理模擬，馬達和連桿在這裡動 | 雲端主機 (或自己電腦) 上，需要 NVIDIA GPU |
| **ROS 2 容器** | 收資料、訓練、比對 (ROS 2 Humble、PyTorch 等都裝好了) | 同一台主機上，用 `./run_docker.sh` 進入 |

### 在 glows.ai 上 (課堂用)

1. 用 **VS Code Remote-SSH** 連進去 (改程式、看圖、開終端機比較方便)
2. 用 **TurboVNC** 連進桌面 (開 Isaac 的畫面用)
3. 專案在 `~/motor_rod_sysid`

### 在自己電腦上

需要 Isaac Sim 5.1 (裝在 `~/isaac-sim`) 和 Docker (使用者在 `docker` 群組)。
同一個網路上有其他人也在跑時，每個人要用不同的 `ROS_DOMAIN_ID` (0–101)，Isaac 和容器要設一樣的數字，
例如兩邊都在指令前加 `ROS_DOMAIN_ID=12`。預設是 30。

---

## 2. 執行步驟

所有指令都在專案資料夾 `motor_rod_sysid/` 執行。

### 步驟 1：改兩個檔案並確認

改 [experiment.py](experiment.py) (需要自訂訊號時再改 [my_signals.py](my_signals.py))，說明見[第 3 節](#3-設計實驗-experimentpy-與-my_signalspy)。然後預覽：

```bash
cd ~/motor_rod_sysid
python3 preview.py
```

會檢查兩個檔案有沒有寫錯 (有錯會一次列出全部的錯誤和位置)，並畫出每台訊號的波形與頻譜，
圖在 `results/<實驗名稱>/plots/signals_preview_motor<n>.png`。這一步在容器或主機上跑都可以，不用開 Isaac。

### 步驟 2：畫 Isaac 場景

收資料時開著 Isaac 的畫面，可以看到每台馬達的連桿跟著電壓擺動。

**(a) 照 `NUM_MOTORS` 產生場景檔**：在主機的終端機 (**不是**容器裡)

```bash
isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py
```

```
[build_scene] 已寫入 .../motor_rod_sysid/isaac_usd/motor_rod.usd
[build_scene] 2 台馬達, ... topic /motor1 ~ /motor2
```

**(b) 開 Isaac Sim**：
- glows.ai：在 VNC 桌面開 terminal，`cd ~/isaacsim && ./isaac-sim.selector.sh`，選 rosbridge & humble
- 自己電腦：`cd ~/isaac-sim && ./isaac-sim.selector.sh`，一樣選 rosbridge & humble

**(c) 打開場景並按 Play**：File → Open → `~/motor_rod_sysid/isaac_usd/motor_rod.usd`，按左邊工具列的 **Play** (▶)。
畫面會從斜前方看到所有馬達。Isaac 開著不要關，接著收資料。

> **開檔時跳出 `ScriptNode Warning`，要按 Yes** (每次重開 Isaac 會問一次)。場景用 Script Node 讓 Isaac
> 「等到命令才走下一步」；按 No 的話所有 Action Graph 都會停用，收不到 `/motor<n>/joint_states`。

> **改了 `NUM_MOTORS` 之後一定要重新產生場景**，否則 Isaac 裡的馬達台數不對
> (`collect.py` 會一直顯示 `還沒收到 /motor3/joint_states`)：
> 1. Isaac 按 **Stop** (■)
> 2. 重跑 (a) 的 `build_scene.py` (Isaac 不用關)
> 3. Isaac 裡 File → Open 再開一次 `motor_rod.usd` (問要不要存目前的場景時選 **Don't Save**)，再按 Play
>
> 只改訊號、振幅或實驗名稱，不用重新產生場景。

- **Isaac 只能開一個**。兩個 Isaac 同時跑 (例如 GUI 加上無頭模式) 會發出兩份 `/motor<n>/joint_states`，資料會亂。
- **不要在 GUI 裡存檔** (Ctrl+S)。場景一律由 `build_scene.py` 產生，才會跟 `config.py`、`experiment.py` 一致。

> **不需要看畫面、想收快一點**：可以改用無頭模式。先關掉 GUI 的 Isaac，然後執行
> `isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py`。它會照 `NUM_MOTORS` 直接蓋場景、自動按 Play，
> 預設 1 倍即時 (加 `--rtf 0` 不限速，資料一樣，收得更快)，不需要 `build_scene.py`。看到 `[run_headless] Play.` 就可以收資料；改了 `NUM_MOTORS` 就 Ctrl+C 後重跑。

### 步驟 3：收資料

**(a) 進入 ROS 2 容器，確認看得到每台馬達** (另開一個終端機)

```bash
cd ~/motor_rod_sysid          # 自己電腦: 換成放專案的位置
./run_docker.sh               # 進入容器 (第一次會自動 build, 約 5-10 分鐘)
```

以下都在容器裡 (提示字元是 `(motor-rod)`)。確認每台的 topic 都在、有在發：

```bash
ros2 topic list | grep motor          # /motor1/joint_states、/motor1/joint_command、/motor2/... 每台一組
ros2 topic hz /motor1/joint_states    # 每秒幾步 (Ctrl+C 結束)
```

`average rate` 就是 Isaac 每秒走幾個物理步。1 倍即時是 60；GUI 要繪圖，通常比較少 (看電腦，glows.ai 上大約 8)，
有數字就表示連上了，只是收資料會比較久。沒有任何輸出時看[常見問題](#7-常見問題)。

> 想再開一個終端機進同一個容器：`./run_docker.sh shell`

**(b) 所有馬達同時收資料** (在容器裡)

```bash
python3 collect.py train      # 訓練集 -> results/<實驗名稱>/motor<n>/train.csv
python3 collect.py test       # 測試集 -> results/<實驗名稱>/motor<n>/test.csv
```

每回合 = 10 秒激勵 + 5 秒歸零，回合之間會等連桿靜止。Isaac 1 倍即時時 20 回合約 6 分鐘；
**GUI 比較慢時，開始幾秒後會印出實際的速度和預計時間**，例如：

```
Isaac 的速度約 0.13 倍即時 (每秒 8 步, 即時是 60 步), 預計約 47 分鐘
```

太久的話可以減少回合數 (先試 5 回合)，或改用無頭模式 (見步驟 2 最後)。資料一步一步記，Isaac 快或慢資料都一樣。

每台各自等靜止、各自計步，訊息前面會標是哪一台：

```
[motor1] 回合 1/20 (PRBS), 最大擺角 0.253 rad, 已存檔
[motor2] 回合 1/20 (CHIRP), 最大擺角 0.190 rad, 已存檔
...
[motor2] 收完: 18000 列 -> .../results/lab1/motor2/train.csv
  漏掉的步數: 0
  最大擺角: 0.190 rad
  命令延遲: d = 1 (x[k+1] 用 u[k] 算), 跟 config 一致
```

- **每台都要「漏掉的步數 0、命令延遲 d = 1」，而且沒有「沒有準時生效」的警告**，資料才可以用；否則重收 (見[常見問題](#7-常見問題))
- 回合數不同時，先收完的那台先印檢查結果，其他台繼續收；花的時間看回合最多的那台
- **可以提早結束**：每收完一回合就會存檔，按 **Ctrl+C**，每台已收完的回合都在檔案裡 (收到一半的那回合不存)
- 同一個實驗名稱重收時，收完第一回合就會蓋掉那台的舊資料 (開始前會提醒哪些檔案會被蓋掉)
- `experiment.py` 會複製一份到 `results/<實驗名稱>/experiment.py`，之後改設定也查得到這次用了什麼

可以再畫圖檢查 (選用)：

```bash
python3 plot_data.py          # 每台的波形與頻譜, 圖在 results/<實驗名稱>/plots/motor<n>_*.png
python3 plot_data.py motor2   # 只看某一台
```

### 步驟 4：訓練

```bash
python3 train.py
```

讀 `results/<實驗名稱>/` 底下**所有** `motor*/train.csv`，合在一起訓練**一個**模型。
開頭會列出用了哪幾台、各幾回合；線性模型 40 回合約 40 秒 (CPU)，非線性模型要幾分鐘。
最後印出驗證集 R² (階段一的線性模型應該 > 99.9%)。不夠高時可以調 `EPOCHS`、`LEARNING_RATE`，見[調整訓練](#調整訓練epochs-與-learning_rate)。

> 「所有」是指資料夾裡有的全部，不只 `experiment.py` 現在寫的台數：同一個實驗名稱以前收過 motor3，
> 這次改成 2 台，motor3 的舊資料一樣會被用到 (`preview.py`、`collect.py` 會提醒)。不要的話把那個資料夾刪掉，
> 或換一個實驗名稱。

### 步驟 5：驗證

**(a) 對答案**：先照[第 4 節](#4-正確答案怎麼來的)自己推出 A、B、C、D，再看正確答案

```bash
python3 answer_key.py
```

**(b) 比對 ABCD**

```bash
python3 extract_abcd.py
```

印一張「答案 vs 學到的」A、B、C、D 對照表，並畫 Bode 圖。A、C 誤差 < 1% 就是辨識成功，怎麼看見[第 5 節](#5-怎麼看結果)。

**(c) 在測試資料上預測 (inference)**

```bash
python3 validate.py
```

用所有馬達的 `test.csv`，從靜止開始只餵輸入電壓，一路預測角度與角速度，跟 Isaac 量到的比 R²。
印兩張表 (全部測試資料、每台各自) 並畫圖，越接近「答案 ABCD」那一列越好。

### 階段二：加大電壓

前面 (階段一) 用 0.3 V，擺角小，`sin θ ≈ θ` 成立，線性模型就夠了。階段二把電壓加大到 1.5 V，
看同一台馬達的線性模型會發生什麼事。

**(a) 換實驗名稱、加大振幅，`MODEL` 先維持 `"linear"`**

```python
EXPERIMENT = "stage2"   # 一定要換名字, 才不會跟階段一的資料混在一起
NUM_MOTORS = 4
AMPLITUDE = 1.5
MODEL = "linear"

MOTORS = {
    "motor1": {"train": {"PRBS": 5}, "test": {"PRBS": 1, "MULTISINE": 1}},
    "motor2": {"train": {"CHIRP": 5}, "test": {"PRBS": 1, "MULTISINE": 1}},
    "motor3": {"train": {"MULTISINE": 5}, "test": {"PRBS": 1, "MULTISINE": 1}},
    "motor4": {"train": {"PRBS": 5}, "test": {"PRBS": 1, "MULTISINE": 1}},
}
```

測試集要有 `PRBS`：`MULTISINE` 的擺角小，只用它看不出線性模型哪裡不準。

照步驟 1 ~ 5 再做一次 (`NUM_MOTORS` 有改時要重新產生場景)。
跟階段一比較：自然頻率變了多少？`validate.py` 的「答案 ABCD」還準嗎？為什麼同一台馬達會學到不同的 ABCD？

**(b) 用同一份資料改訓練非線性模型**：不用重收資料，把 `experiment.py` 改成 `MODEL = "nonlinear"`，然後
(訓練 20 回合、800 epochs 約 3 ~ 5 分鐘，看電腦速度；會顯示剩餘時間 ETA)

```bash
python3 train.py
python3 extract_abcd.py
python3 validate.py
```


- **階段二比的是 `validate.py` 的 R²**，看「整個 NSSM」那一列，不要用「ABCD 誤差 < 1%」判斷。
  非線性模型的 ABCD 是在靜止點線性化得到的，誤差會比階段一大
  (尤其是 B 的第一個元素，資料少時可能差 50% 以上)。
- **R² 不夠高時**，先看 `results/<實驗名稱>/models/loss_nonlinear_dim2.png`：曲線到最後還在下降，就把 `EPOCHS` 的 `"nonlinear"` 調大再訓練一次；
  已經平了才需要多收資料。詳細見[調整訓練](#調整訓練epochs-與-learning_rate)。
- 線性和非線性的模型分開存檔，不會互相覆蓋。

### 做下一個實驗

改 `experiment.py` (**記得換 `EXPERIMENT` 名稱**)，`python3 preview.py` 確認後：

- **`NUM_MOTORS` 有改**：從步驟 2 重來 (Isaac 按 Stop → 重跑 `build_scene.py` → 重新開啟 USD → Play)
- **只改訊號、回合數、振幅**：Isaac 不用動，直接從步驟 3 (b) 收資料開始

結束時：Isaac 按 Stop 後關掉，容器輸入 `exit`。

### 輸出

所有輸出 (資料、模型、圖) 都在 `results/<實驗名稱>/`：

```
results/lab1/
├── experiment.py           收資料時用的設定 (副本)
├── answer_key.npz          正確答案
├── motor1/                 第 1 台: train.csv, test.csv
├── motor2/                 第 2 台: train.csv, test.csv
├── models/                 模型 (nssm_*.pth)、縮放係數、訓練曲線 loss_*.png
├── plots/                  訊號預覽、資料檢查、bode_*.png、validate_*.png
└── abcd_linear_dim2.npz    學到的 ABCD
```

圖都存成 PNG，可以用 VS Code 點開。

---

## 3. 設計實驗 (experiment.py 與 my_signals.py)

### experiment.py：這次實驗要做什麼

```python
EXPERIMENT = "lab1"   # 實驗名稱 = 結果的資料夾 results/lab1/
NUM_MOTORS = 2        # 一次跑幾台馬達 (1 ~ 8), 要跟 MOTORS 的台數一樣
AMPLITUDE = 0.3       # 電壓振幅 (V)
MODEL = "linear"      # 模型: "linear" 或 "nonlinear"
EPOCHS = {"linear": 300, "nonlinear": 800}             # 訓練幾遍
LEARNING_RATE = {"linear": 0.01, "nonlinear": 0.003}   # 學習率

MOTORS = {
    "motor1": {"train": {"PRBS": 20}, "test": {"MULTISINE": 2}},
    "motor2": {"train": {"CHIRP": 20}, "test": {"MULTISINE": 2}},
}
```

| 變數 | 意思 |
|---|---|
| `EXPERIMENT` | 實驗名稱，結果放在 `results/<EXPERIMENT>/`。**每換一組設定就換名字**，才不會跟之前的資料混在一起 |
| `NUM_MOTORS` | 一次跑幾台馬達 (1 ~ 8)，Isaac 場景就蓋幾台。**改了要重新產生場景** (`build_scene.py`，見[步驟 2](#步驟-2畫-isaac-場景)) |
| `AMPLITUDE` | (可省略，預設 0.3) 電壓振幅 (V)，所有馬達共用 |
| `MODEL` | (可省略，預設 `"linear"`) 訓練哪種模型：`"linear"` 或 `"nonlinear"` ([階段二](#階段二加大電壓)用)。改了不用重收資料 |
| `EPOCHS` | (可省略) 整份訓練資料看幾遍，每種模型各一個數字。改了不用重收資料，怎麼調見[調整訓練](#調整訓練epochs-與-learning_rate) |
| `LEARNING_RATE` | (可省略) 學習率，每種模型各一個數字 (大於 0，最大 1)，怎麼調見[調整訓練](#調整訓練epochs-與-learning_rate) |
| `MOTORS` | 每台馬達一組設定，名稱是 `"motor1"`、`"motor2"`、…，**台數要跟 `NUM_MOTORS` 一樣** |

每台馬達 (`MOTORS` 裡的一項)：

| 欄位 | 意思 |
|---|---|
| `"train"` | 訓練集：`{"訊號名稱": 回合數, ...}`，可以混用好幾種，例如 `{"PRBS": 10, "RAMPS": 10}` |
| `"test"` | 測試集：拿來驗證模型，用訓練時沒用過的訊號最能看出模型是不是真的學會了 |
| `"amplitude"` | (可省略) 這台自己的振幅 (V)，例如 `"motor2": {..., "amplitude": 0.2}`；沒寫就用 `AMPLITUDE` |

- **每台的波形都不一樣**，就算設定一樣。例如 4 台都寫 `{"PRBS": 10}`，等於同時收 40 個不同的 PRBS 回合
- **訓練時用這個實驗所有馬達的資料訓練一個模型**，驗證時用所有馬達的測試集
- 同一台 (例如 motor1) 的設定一樣時，**不同實驗的波形完全一樣**，可以拿來公平比較
- 這是一般的 Python 檔，可以寫 `#` 註解，也可以先定義變數再用 (例如 `N = 10`，再寫 `{"PRBS": N}`)

寫錯時 `python3 preview.py` (還有其他每支程式) 會一次列出所有錯誤，語法錯誤會指出第幾行：

```
experiment.py 有 2 個錯誤, 改好再執行:
  - NUM_MOTORS 是 3, 但 MOTORS 裡沒有 motor3 (MOTORS 只寫了 2 台: 補上設定, 或把 NUM_MOTORS 改小)
  - MOTORS["motor2"]["train"] 的 'prbs' 不是內建訊號, 也不在 my_signals.py 的 CUSTOM 裡 (是不是 PRBS? 大小寫要一樣)。...
```

```
experiment.py 第 5 行有語法錯誤: invalid syntax. Perhaps you forgot a comma?
    5 |     "motor1": {"train": {"PRBS": 20}, "test": {"MULTISINE": 2}}
      |               ^
  提示: 少了逗號
```

### 調整訓練：EPOCHS 與 LEARNING_RATE

模型學得不夠好時，可以在 `experiment.py` 調這兩個數字：

```python
EPOCHS = {"linear": 300, "nonlinear": 800}
LEARNING_RATE = {"linear": 0.01, "nonlinear": 0.003}
```

- **`EPOCHS`**：整份訓練資料看幾遍。越多學得越久，訓練時間也等比例增加
- **`LEARNING_RATE`**：每一步調整多少。太大會不穩定，太小會學很慢；訓練中會自動慢慢變小

每種模型各一個數字，訓練時用 `MODEL` 選的那一種。只寫一個數字 (例如 `EPOCHS = 500`) 就是兩種模型都用它；
整行不寫就用上面的預設值。

**改了不用重收資料**，在容器裡重跑這三支：

```bash
python3 train.py
python3 extract_abcd.py
python3 validate.py
```

> 重新訓練會蓋掉同一個實驗、同一種模型上次的結果。要比較不同設定時，先把 `validate.py` 印出的 R² 記下來。

**怎麼決定要調哪一個？** 看 `results/<實驗名稱>/models/loss_<模型>_dim2.png` (越低越好；`train` 是訓練資料的誤差，`val` 是沒拿來訓練的驗證資料的誤差)：

| 曲線的樣子 | 意思 | 怎麼做 |
|---|---|---|
| 到最後兩條都還在明顯下降 | 還沒練完 | `EPOCHS` 調大 (例如 2 倍) |
| 兩條都平了，`val` 比 `train` 高很多 | 看過的資料太少 | 多收資料，再加 epochs 幫助不大 |
| 劇烈跳動，或越來越大 | 每一步太大 | `LEARNING_RATE` 調小 (例如除以 3) |
| 很平滑，但下降很慢 | 每一步太小 | `LEARNING_RATE` 調大 (例如乘 2)，或 `EPOCHS` 調大 |

一次只改一個數字，才知道是哪個有效。

實際的例子：同一份 1.5 V 的資料 (8 回合)，非線性模型只改 `EPOCHS`，測試資料的角度 R²：

| `EPOCHS` | 整個 NSSM |
|---|---|
| 200 | 92.3% (比線性模型的 97.9% 還差) |
| 800 | 99.5% |

### 內建訊號

| 名稱 | 波形 | 參數 (在 my_signals.py 的 `BUILTIN` 改，所有馬達共用) |
|---|---|---|
| `PRBS` | 隨機正負方波 | 每個準位維持 (最少, 最多) 步，1 步 = 1/60 s |
| `CHIRP` | 掃頻正弦 | (起始, 結束) Hz |
| `MULTISINE` | 多個頻率的正弦相加 | (最低, 最高) Hz |
| `RAMPS` | 斜坡 + 保持 | 每段的頻率範圍 (Hz) |
| `NOISE` | 白雜訊 | 無 |

### my_signals.py：自訂訊號

寫一個函式，加進 `CUSTOM`，就能在 `experiment.py` 任何一台的 `"train"` / `"test"` 裡用它的名字。

```python
def my_wave(t, rng):              # t: 時間陣列 (0 ~ 10 s), rng: 亂數產生器
    f = rng.uniform(0.5, 1.5)     # 每回合隨機一個頻率
    return np.sin(2 * np.pi * f * t)   # 回傳跟 t 一樣長、值在 -1 ~ 1 的陣列

CUSTOM = {..., "MY_WAVE": my_wave}          # 名字自己取 (不能跟內建訊號同名)
```

```python
# experiment.py
"motor1": {"train": {"MY_WAVE": 20}, "test": {"MULTISINE": 2}},
```

回傳值會乘上振幅變成電壓，開頭 0.2 秒會自動淡入。檔案裡有三個範例 (`SINE`、`STEPS`、`SQUARE_1HZ`) 可以參考。

內建訊號的參數 (`BUILTIN`) 是所有馬達共用的。想讓每台用**同一種訊號、不同參數**，
寫一個「產生訊號函式的函式」，在 `CUSTOM` 裡做出好幾個版本：

```python
def make_sine(freq):
    def f(t, rng):
        return np.sin(2 * np.pi * freq * t)
    return f

CUSTOM = {
    ...
    "SINE_0.5HZ": make_sine(0.5),
    "SINE_1HZ":   make_sine(1.0),
    "SINE_2HZ":   make_sine(2.0),
}
```

```python
# experiment.py
NUM_MOTORS = 3
MOTORS = {
    "motor1": {"train": {"SINE_0.5HZ": 10}, "test": {"MULTISINE": 2}},
    "motor2": {"train": {"SINE_1HZ": 10},   "test": {"MULTISINE": 2}},
    "motor3": {"train": {"SINE_2HZ": 10},   "test": {"MULTISINE": 2}},
}
```

### 設計時要注意

- **振幅**：0.3 V 時最大擺角約 0.27 rad。振幅越大，擺角越大，`sin θ ≈ θ` 越不成立，
  答案 (線性模型) 就越不準；0.6 V 以上差異就很明顯。
- **頻率**：這個系統的共振頻率約 **0.95 Hz** (是什麼、為什麼重要，見[第 4 節](#共振頻率-095-hz-是什麼))。
  訊號要在這附近有能量，模型才學得到共振 (極點)。`python3 preview.py` 會印出每台每種訊號、
  以及整個訓練集「共振頻率附近的能量比例」，太少時會提醒。

---

## 4. 正確答案怎麼來的

### 機構

| 零件 | 預設值 |
|---|---|
| 轉子 (實心圓柱，轉軸水平) | 0.3 kg，半徑 5 cm，厚 4 cm |
| 連桿 (方形截面，一端在轉軸上) | 0.2 kg，長 40 cm，寬 2 cm |
| DC 馬達 | R = 1.5 Ω，Kt = 0.2 N·m/A，Ke = 0.2 V·s/rad，軸承摩擦 B = 0.005 N·m·s/rad |

### 推導

狀態 x = [θ, ω] (連桿角度與角速度，下垂靜止為 0)，輸入 u = 馬達電壓 V。

```
J θ'' = τ_motor − m_rod g d sin θ                    (d = L/2, 連桿質心到轉軸)
τ_motor = (Kt/R) V − (B + Kt Ke / R) ω               (電感很小, 電流 = (V − Ke ω)/R)
```

令 **k = m_rod g d** (重力剛性)、**c = B + Kt Ke/R** (阻尼；反電動勢也是一種阻尼)、
**b = Kt/R** (電壓 → 力矩)，小角度 sin θ ≈ θ：

```
 d  [θ]   [  0     1  ] [θ]   [  0  ]
 -- [ω] = [ −k/J  −c/J ] [ω] + [ b/J ] V          y = C x,  C = I (量角度與角速度),  D = 0
 dt
```

J 是轉子加連桿對轉軸的轉動慣量 (連桿用平行軸定理)。

**離散化**：每一列資料就是 Isaac 的物理引擎 (PhysX) 走一步，h = dt = 1/60 秒，電壓在這一步內不變。
所以答案就是 PhysX 這一步實際做的計算。PhysX 的 TGS 求解器把一步分成兩段 (N = 32，PhysX 預設)：

```
1. 重力和馬達力矩一次加到角速度上：  ω' = ω + h (−k θ + b V) / J
2. 阻尼分 N 小段隱式求解，每段 h/N：  ωᵢ = r ωᵢ₋₁,   θᵢ = θᵢ₋₁ + (h/N) ωᵢ,   r = 1 / (1 + h c / (N J))
```

整理成矩陣 (s = r (1 − rᴺ) / (N (1 − r))，是 N 段平均下來的角速度比例)：

```
A = [[1 − h s · h k/J,   h s],      B = [[h s · h b/J],      C 不變,  D = 0
     [   − rᴺ h k/J,     rᴺ ]]           [  rᴺ h b/J ]]
```

`python3 answer_key.py` 的結果：

```
J = 0.011048 kg·m²   k = 0.3924 N·m/rad   c = 0.031667 N·m·s/rad   b = 0.13333 N·m/V
自然頻率 5.96 rad/s (0.948 Hz), 阻尼比 0.240

A = [[ 0.990373  0.016263]      B = [[0.003271]      C = I,  D = 0
     [-0.564352  0.953387]]          [0.191761]]
```

> 對照：理想的零階保持 (ZOH) 離散化 A = e^{A_c dt}、B = ∫₀^dt e^{A_c s} ds · B_c 跟上面很接近，
> 但 B 的第一個元素只有一半左右 (0.0016)，因為 PhysX 用「這一步結束時」的角速度去積角度。
> `answer_key.py` 會把兩者並列。

完整推導也寫在 [plant.py](src/motor_rod/motor_rod/plant.py) 的開頭。

### 共振頻率 0.95 Hz 是什麼

把連桿推離下垂位置再放手，它會自己來回擺動，大約**每秒擺一次**。這個「自己想擺的頻率」就是
自然頻率 (共振頻率)。它由上面推導裡的兩個量決定：

```
ωn = √(k / J) = √(0.3924 / 0.011048) = 5.96 rad/s
fn = ωn / 2π  = 0.95 Hz                      (週期約 1.05 秒)
ζ  = c / (2 √(k J)) = 0.24                   (阻尼比: 每擺一次縮小多少)
```

- **k 大** (重力把連桿拉回來的力道大)：擺得快
- **J 大** (轉子加連桿越重、越不容易轉)：擺得慢

> 嚴格來說 0.95 Hz 是「沒有阻尼時」的自然頻率。有阻尼時放手後實際擺動的頻率稍低 (約 0.92 Hz)，
> Bode 圖上角度的共振峰也略低於 0.95 Hz。這個 lab 統稱為共振頻率。

**在結果圖上看得到它**

- `train_episodes.png`：10 秒後電壓歸零，連桿自由擺動到停下，大約每 1 秒一個週期；每個週期擺幅縮小多少反映阻尼比
- `bode_*.png`：1 Hz 附近的尖峰。在這個頻率推它，擺動會被放大約 2 倍，就像盪鞦韆時順著節奏推
- 收資料時的最大擺角：切換節奏接近 1 Hz 的 PRBS 擺得最大，能量分散在 0.1–3 Hz 的 MULTISINE 擺得小

**為什麼系統辨識要在意它**

A 矩陣的特徵值 (極點) 就是由 ωn 和 ζ 決定的：

```
連續時間極點 s = −ζ ωn ± j ωn √(1 − ζ²)        離散時間極點 z = e^{s dt}
```

所以學到的 A 對不對，很大一部分取決於模型有沒有學到 ωn 和 ζ。要學到它們，輸入訊號就必須在
0.95 Hz 附近有能量，讓系統真的共振起來：

- 只送很慢的訊號 (例如 `RAMPS`、`STEPS`)：模型只看到靜態的反應，猜不出它會怎麼擺
- 只送很快的訊號 (例如 `NOISE`)：能量大多在系統跟不上的高頻，連桿幾乎不動 (擺角只有約 0.03 rad)

`extract_abcd.py` 印出的「自然頻率 答案 vs 學到的」(例如 5.960 vs 5.944 rad/s) 就是在比這件事。

---

## 5. 怎麼看結果

### extract_abcd.py：答案 vs 學到的

下面是 4 台馬達、每台 5 回合 (PRBS、CHIRP、SINE + MULTISINE、PRBS，共 20 回合) 跑出來的，只是示意：

```
A   答案                      學到的                    誤差 (%)
    [  0.990373   0.016263]   [  0.990374   0.016241]   [  0.00   0.14]
    [ -0.564352   0.953387]   [ -0.561714   0.953422]   [  0.47   0.00]

B   答案           學到的         誤差 (%)
    [  0.003271]   [  0.003309]   [  1.16]
    [  0.191761]   [  0.191837]   [  0.04]
...
自然頻率  答案 5.9598 rad/s   學到的 5.9425 rad/s
阻尼比    答案 0.2403         學到的 0.2411

最大誤差: A 0.47%, B 1.16%, C 0.13%
```

判斷標準：

| 項目 | 辨識成功 |
|---|---|
| A、C 的每個元素 | < 1% |
| B 的第二個元素 | < 1% |
| **B 的第一個元素** | 通常比其他元素大一些 (見下方) |
| 自然頻率、阻尼比 | < 0.5% |

**為什麼 B 的第一個元素差比較多？** 它很小 (約 0.003)，代表「電壓在一步之內對角度的影響」，
在資料裡的訊號最弱，對雜訊最敏感。其他元素在 1% 以內，就代表辨識成功。

### validate.py：在所有測試資料上預測

同一次的結果 (每台的測試訊號都不一樣)：

```
全部測試資料 (4 回合)
模型          R2 pos_motor    RMSE pos_motor    R2 vel_motor    RMSE vel_motor
學到的 ABCD   99.997%         2.750e-04         99.997%         1.423e-03
答案 ABCD     99.997%         2.923e-04         99.997%         1.500e-03

每台馬達的測試集 (R2 = 各輸出的平均)
馬達      回合    訊號                    R2 學到的 ABCD  R2 答案 ABCD
motor1    1       MULTISINE               99.995%         100.000%
motor2    1       MULTISINE               99.995%         100.000%
motor3    1       PRBS                    99.997%         99.997%
motor4    1       CHIRP                   99.999%         99.995%
```

模型從靜止開始、只看輸入電壓，一路預測整個回合，**越接近「答案 ABCD」越好**。
答案也到不了 100%：它是 `sin θ ≈ θ` 線性化的模型，振幅越大差越多。
第二張表看模型在每台 (每種測試訊號) 上準不準。`plots/validate_*_motor<n>_ep0.png` 畫出量到的、答案的、學到的三條曲線。

### 為什麼要「轉座標」才能比

同一個系統可以用很多組 (A, B, C, D) 描述：對任何可逆矩陣 T，令新狀態 x' = T⁻¹x，

```
A' = T⁻¹ A T,   B' = T⁻¹ B,   C' = C T,   D' = D
```

輸入到輸出的行為完全一樣。模型學到的狀態是它自己選的座標，所以原始的 A、B、C 長得不像答案是正常的。
`extract_abcd.py` 會先算出 T，把學到的模型轉到答案的座標 (θ, ω)，再逐個元素比。
另外也比**不隨座標改變**的量：極點 (自然頻率、阻尼比)。

> 想看模型原始的 ABCD、脈衝響應、從 ABCD 反推轉動慣量 J 等更多內容：可以把 `config.py` 的
> `detailed_report` 設成 `True`。

---

## 6. 可以做的實驗

每個實驗訓練一個模型，所以**要比較不同設定，就做好幾個實驗** (每次改 `experiment.py` 的 `EXPERIMENT`)，
再比 `extract_abcd.py` 的誤差和 `validate.py` 的 R²。多台馬達同時收，可以把一個實驗的資料量一次收齊。

| 實驗 | experiment.py 怎麼設 | 觀察什麼 |
|---|---|---|
| **訊號比較** | 實驗 A 全部用 `PRBS`、實驗 B 全部用 `CHIRP`、C 用 `MULTISINE`、D 用 `RAMPS`，`test` 都一樣 | 哪種訊號學得最準？ |
| **激勵不足** | 實驗只用 `RAMPS` 或 `STEPS` | 共振附近沒能量時，自然頻率、阻尼比學得準不準？ |
| **單一頻率** | 實驗只用 `SQUARE_1HZ` | 只在一個頻率有資訊，Bode 圖在其他頻率還準嗎？ |
| **振幅與線性** | 幾個實驗，`AMPLITUDE` 分別 0.1、0.3、0.6、1.0 | 振幅越大，學到的 ABCD 跟答案差多少？為什麼？ |
| **資料量** | 幾個實驗，總回合數 5、10、20、40 | 需要多少資料才夠？ |
| **混合訊號** | 一台 `RAMPS`、一台 `SQUARE_1HZ` (各自都激勵不足) | 兩種不夠好的資料合在一起，會不會變好？ |
| **平行收資料** | 4 台都寫 `{"PRBS": 10}` | 等於 40 回合的 PRBS，只花 10 回合的時間 |
| **測試訊號** | 每台的 `test` 用不同訊號 | `validate.py` 的每台表格：模型在哪種訊號上預測得比較差？ |
| **自己設計** | 寫一個自訂訊號 | 跟內建訊號比，誤差是變大還變小？ |

---

## 7. 常見問題

| 狀況 | 解法 |
|---|---|
| `experiment.py 第 N 行有語法錯誤` | 照提示改：少了逗號、括號沒配對、縮排不對 (錯誤有時在上一行) |
| `experiment.py 有 N 個錯誤` | 照每一條改 (台數跟 `MOTORS` 對不上、訊號名稱打錯、回合數不是正整數 …)，再跑 `python3 preview.py` |
| `my_signals.py 執行時出錯` / `訊號設定有錯` | 自訂訊號的函式有錯、回傳值超過 ±1、長度跟 `t` 不一樣等，照訊息改 |
| 每一台都 `還沒收到` / `ros2 topic hz` 沒有反應 | Isaac 有打開 `motor_rod.usd` 並按 Play 嗎？`ScriptNode Warning` 有按 Yes 嗎？開 Isaac 時有選 rosbridge 嗎？兩邊的 `ROS_DOMAIN_ID` 一樣嗎？ |
| 只有某幾台 `還沒收到` (例如 `/motor3/joint_states`) | 改過 `NUM_MOTORS`，但沒重新產生場景：照[步驟 2](#步驟-2畫-isaac-場景) 的框框重跑 `build_scene.py`、重新開啟 USD |
| 重新開啟 USD 後馬達台數還是舊的 | 關掉 Isaac 重開，再 File → Open |
| 出現 `sequence size exceeds remaining buffer` | 無害，不用理它 |
| 收資料時 `漏掉的步數` 不是 0，或有命令 `沒有準時生效` | 電腦太忙，某一步超過 50 ms 沒等到命令。關掉其他程式，重收這一份資料 |
| `命令延遲是 d = 2` | Isaac 開的是舊場景：重跑 `build_scene.py`，在 Isaac 重新開啟 `motor_rod.usd` 再重收。(`plot_data.py` 說是舊接法收的資料時，仍然可以訓練) |
| `Isaac 沒有訂閱 /motor1/joint_command` | 重跑 `build_scene.py`、重新開啟 USD，跳出 `ScriptNode Warning` 時按 Yes，看啟動 Isaac 的終端機有沒有印出 `[prestep] 已註冊` |
| 第一次按 Play 後畫面卡住幾十秒 | 正常。Isaac 第一次要編譯繪圖用的 shader，不要關掉，等畫面開始動再收資料。先開始收也沒關係，資料不受影響，只是印出的「Isaac 的速度」會偏慢 |
| 收完資料後 Isaac 停頓約 1 秒 | 正常。Isaac 在等命令，連續 20 步沒等到就不再等，模擬繼續跑 |
| `擺角 ... 超過 1.6 rad, 剩下的激勵改送 0 V` | 振幅太大，把那台的 `"amplitude"` (或全部的 `AMPLITUDE`) 調小 |
| `底下沒有任何 motor*/train.csv` | 還沒收資料，或 `EXPERIMENT` 跟收資料時不一樣 |
| 非線性模型的 R² 比線性模型還差 | 通常是訓練不夠：把 `EPOCHS` 的 `"nonlinear"` 調大，見[調整訓練](#調整訓練epochs-與-learning_rate) |
| 訓練時列出的馬達比 `NUM_MOTORS` 多 | 同一個實驗名稱以前收過更多台，舊資料還在資料夾裡。刪掉不要的 `motor<n>/`，或換實驗名稱 |
| `時戳間隔是 ... config 的 dt 是 ...` | Isaac 開的場景跟 `config.py` 不一致：重跑 `build_scene.py`，在 Isaac 重新開啟 `motor_rod.usd` |
| `沒有靜止` 的錯誤 | 在 Isaac 按 Stop 再按 Play (無頭模式：Ctrl+C 後重跑 `run_headless.py`)，再重跑收集器 |
| 收資料很慢 (`ros2 topic hz /motor1/joint_states` 遠低於 60) | GUI 要繪圖，正常。減少回合數，或改用無頭模式 (步驟 2 最後) |
| 兩個 Isaac 同時開 | 會收到兩份 `/motor<n>/joint_states`，資料會亂。只留一個 |
| 圖沒有跳出視窗 | 正常，圖都存成 PNG 在 `results/<實驗名稱>/plots/` 和 `models/`，可用 VS Code 點開 |

---

## 8. 檔案說明

```
motor_rod_sysid/
├── experiment.py           ★ 要改的: 實驗名稱、幾台馬達、每台的訊號與回合數
├── my_signals.py           ★ 要改的: 自訂訊號、內建訊號的參數
├── preview.py              檢查上面兩個檔案, 預覽每台的訊號
├── collect.py              所有馬達同時收資料 (容器裡)
├── plot_data.py            畫圖檢查收到的資料
├── answer_key.py           印出正確答案
├── train.py                用實驗裡所有馬達的資料訓練一個模型
├── extract_abcd.py         比對 ABCD
├── validate.py             在所有測試資料上預測 (inference) 並比較
├── run_docker.sh           進入 ROS 2 容器
├── results/<實驗名稱>/      資料 (motor<n>/)、模型、圖 (執行後產生)
├── isaac_scripts/          build_scene.py (照 NUM_MOTORS 寫出場景 USD)、scene.py (場景內容)、
│                           prestep.py (積分前等命令, 放進場景的 Script Node)、
│                           run_headless.py (無頭模式)、isaac_python.sh
├── isaac_usd/motor_rod.usd Isaac GUI 打開的場景 (build_scene.py 產生, 台數 = NUM_MOTORS)
├── src/motor_rod/          共用程式: 讀user設定 (user_config.py)、預設參數 (config.py)、
│                           正確答案推導、訊號、模型、多台馬達 (motors.py)
└── docker/                 容器設定
```

---

## 9. 附錄
### config.py

[src/motor_rod/motor_rod/config.py](src/motor_rod/motor_rod/config.py) 是預設的參數 (機構、馬達、時序、模型、訓練)，
實驗名稱、台數與訊號從 `experiment.py`、`my_signals.py` 讀入。常用的：

| 參數 | 說明 |
|---|---|
| `FINAL_LR_RATIO` | 訓練結束時的學習率是開始時的幾倍 (依 `EPOCHS` 平均下降) |
| `state_dim`, `target_cols` | 模型階數、量測輸出 (改成 `("pos_motor",)` 只量角度) |
| `detailed_report` | `True` 時 `extract_abcd.py` 印完整報告 |
| `abort_angle` | 擺角超過就停止激勵 |
| `command_timeout`, `command_max_missed` | Isaac 每步最多等命令多久、連續幾步沒等到就不再等 (改了要重新產生場景) |
| 機構、馬達、`physics_hz`、`solver_position_iterations` | 改了之後重跑 `build_scene.py`，在 Isaac 重新開啟 USD (無頭模式：重開 `run_headless.py`) |

### Isaac 場景

場景內容在 [isaac_scripts/scene.py](isaac_scripts/scene.py)，參數都從 `config.py` 讀。`build_scene.py` 把它寫成
USD 檔給 GUI 開 (台數 = `NUM_MOTORS`，並存好打開時的視角)；`run_headless.py` 每次啟動都直接在記憶體裡蓋，不需要 USD 檔。

```bash
isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py                # 台數 = NUM_MOTORS, 寫到 isaac_usd/motor_rod.usd
isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py --motors 4     # 指定台數
```

質量、慣量由 `plant.mass_properties()` 算，跟答案用同一份公式。各台 (`/World/Motor<n>`) 沿轉軸排成一排，沒有碰撞體，互不影響。

### 技術備註

- **時序**：物理 60 Hz，Isaac 每個 frame 正好走一個物理步 (1/60 s)，GUI 和無頭模式都一樣；GUI 繪圖慢只是 frame 變少、
  模擬變慢，每一步的資料不變。狀態用 **OnPhysicsStep** 觸發 (graph 設成 on-demand)，每走一個物理步、
  積分完發布一次 → 一列資料 = 一個物理步，dt = 1/60 s。
- **答案 = PhysX 一步的公式**：見第 4 節。場景寫死 TGS 求解器、articulation position iterations =
  `config.solver_position_iterations` (32)，答案用同一個值。實測 A、B 跟公式差 < 0.1%。
  iterations 設成 1 時 TGS 的位置更新不是單純的 θ + hω，公式會差約 6%，所以不要改小。
  因為資料不是 ZOH 產生的，`extract_abcd.py` 反推物理常數用的是這個公式的反運算 (`plant.physx_step_inverse`)，
  不是矩陣對數 (用矩陣對數 c/J 會偏差約 10%)。
- **命令延遲 d = 1 (pre-step 接法)**：d 的意思是「收到 x[k] 後送出的 u[k]，用來積分出 x[k+d]」，d = 1 是最小值。
  每個物理步照這個順序做 ([prestep.py](isaac_scripts/prestep.py))：

  ```
  pre-step 回呼             PhysX 積分              OnPhysicsStep           collect.py
  等到 u[k] 才寫入力矩  ->  x[k], u[k] → x[k+1]  ->  發布 x[k+1] 和時戳  ->  回 u[k+1], 時戳照抄 ─┐
        ▲                                                                                       │
        └───────────────────────────── 下一個物理步 ────────────────────────────────────────────┘
  ```

  - Isaac 用**時戳**認出命令是回覆哪一步的，沒收到就停下來等，所以延遲跟電腦快慢、ROS 來回時間都無關；
    `input_u` 就等於 `cmd_u`。收命令的 queue 設 1，舊命令不會排隊。
  - 以前命令也接 OnPhysicsStep：收命令和發狀態在同一個時間點，u[k] 一定趕不上，要多等一步 (d = 2)。
    那時存檔的 `input_u` 已經往後移一步對齊，所以舊的 CSV 仍然可以訓練。
  - 保護機制：還沒收過命令時力矩 0、不等；每步最多等 50 ms，沒等到那一步力矩給 0；連續 20 步沒等到就不再等，
    收集器結束或斷線時模擬不會卡住 (`config.py` 的 `command_timeout`、`command_max_missed`)。
  - 自己寫控制節點時：每個狀態都要回一個命令，而且 `cmd.header.stamp = state.header.stamp`。
    時戳不對的命令不會被採用，所以 `ros2 topic pub` 直接送命令沒有作用。
  - 收集器會用最小平方法驗證 d，也逐步檢查有沒有命令沒準時生效；第一回合收完發現 d 不對就會停下來。
- **ROS 2 通訊**：容器用 `--network host`，並用 [docker/fastdds_udp.xml](docker/fastdds_udp.xml) 強制 Fast DDS 只走 UDP；
  否則會走共享記憶體，出現「`ros2 topic list` 看得到、`echo` 收不到」。
- **多台馬達**：所有馬達共用一個 OnPhysicsStep，同一個物理步一起發狀態，積分前也等到每一台的命令都到了才走；收集器是一個 ROS node，每台掛自己的 topic、各自計步。
  訓練與測試波形的亂數種子都含台號，所以每台都不一樣；同一台號、同樣設定的波形在不同實驗裡完全一樣。
  `train.py`、`validate.py` 把各台的 CSV 接起來，`episode_id` 依序重新編號，並多一欄 `motor`。
- **無頭模式**：`run_headless.py` 關掉 viewport 繪圖，並用牆上時鐘節流在 1 倍即時。
  每一步都等命令，所以不限速 (`--rtf 0`) 也不影響資料。
  不關繪圖的話，即使沒有視窗，RTX 每個 frame 都在繪圖，也會比即時慢。
- **場景設定**：重力明確寫在場景裡；關節阻尼 = B + Kt·Ke/R (USD 單位是每度，寫入 c·π/180)；
  連桿的 PhysX 預設阻尼 (0.05) 設為 0；沒有碰撞體。電壓 → 力矩的 Kt/R 在收集器裡乘。
- **進階 (需改 config.py)**：只量角度 (`target_cols`)；階數錯誤 (`state_dim = 1` 或 `3`)。
