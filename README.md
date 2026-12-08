# 馬達連桿系統辨識：用 Isaac Sim 收資料、訓練模型、比對 ABCD 矩陣

Isaac Sim 裡有一顆馬達，轉軸上固定一根連桿，受重力下垂，像一個單擺。操作步驟：

1. **設計輸入訊號**：決定要送什麼樣的電壓給馬達
2. **收資料**：透過 ROS 2 把電壓送進 Isaac，記錄連桿的角度 θ 與角速度 ω
3. **訓練動態模型**：用資料訓練一個狀態空間模型 `x[k+1] = A x[k] + B u[k]`、`y = C x + D u`
4. **比對答案**：把模型學到的 A、B、C、D，跟用物理公式推導出來的正確答案比較

```
 my_signals.py ──► ros2 run motor_rod data_collector ◄──ROS 2──► Isaac Sim (motor_rod.usd)
 (設計的訊號)               │ 送電壓、收角度
                           ▼
                results/<實驗名稱>/data/*.csv
                           ▼
          train.py ──► extract_abcd.py ──► validate.py
          訓練模型      比對 ABCD 與答案     在測試資料上驗證
```

**只需要改一個檔案：[my_signals.py](my_signals.py)。** 其他設定 (機構尺寸、馬達參數、模型) 使用預設值即可。

---

## 目錄

1. [環境](#1-環境)
2. [執行步驟](#2-執行步驟)
3. [設計輸入訊號 (my_signals.py)](#3-設計輸入訊號-my_signalspy)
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

### 步驟 1：開 Isaac，按 Play

- **glows.ai**：在 VNC 桌面打開 terminal，執行 `cd ~/isaacsim && ./isaac-sim.selector.sh`，選擇 rosbridge & humble
- **自己電腦**：`~/isaac-sim/isaac-sim.sh`

開好後 File → Open → `isaac_usd/motor_rod.usd`，按左邊的 **Play ▶**。連桿應該靜止下垂。

> GUI 是用來**看**場景的。真正收資料 (步驟 4) 要改用無頭模式，不然會很慢。

### 步驟 2：進入 ROS 2 容器

```bash
cd ~/motor_rod_sysid          # 自己電腦: 換成放專案的位置
./run_docker.sh               # 進入容器 (第一次會自動 build, 約 5-10 分鐘)
```

以下都在容器裡 (提示字元是 `(motor-rod)`)。**第一次**要先建置 ROS package：

```bash
colcon build --symlink-install && source install/setup.bash
```

確認看得到 Isaac ROS2 topic：

```bash
ros2 topic echo /joint_states --once   # 會印出 name: motor、position、velocity
```

可透過 ROS2 指令控制馬達：

```bash
ros2 topic pub --rate 30 /joint_command sensor_msgs/msg/JointState "{name: [motor], effort: [0.2]}"
```

> 想再開一個終端機進同一個容器：`./run_docker.sh shell`

### 步驟 3：設計並預覽輸入訊號

改 [my_signals.py](my_signals.py) (說明見[第 3 節](#3-設計輸入訊號-my_signalspy))，然後預覽：

```bash
python3 my_signals.py
```

會檢查設定有沒有錯，並畫出每種訊號的波形與頻譜。

### 步驟 4：收資料

**收資料要用無頭模式 (不開 Isaac 畫面)。** Isaac 每一個 frame 才前進 1/60 秒，GUI 每個 frame 都要繪圖、
再經過 VNC 傳到你的螢幕，在 glows.ai 上只剩每秒 7~8 個 frame，4 回合就要跑 8 分鐘。
無頭模式不繪圖，固定跟牆上時鐘一樣快 (1 倍即時)。

1. 把 GUI 的 Isaac **關掉** (兩個 Isaac 同時開，會收到兩份 `/joint_states`)
2. 在主機的終端機 (**不是**容器裡) 開無頭 Isaac，看到 `[run_headless] Play.` 就好，這個終端機不要關：
   ```bash
   cd ~/motor_rod_sysid
   isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py
   ```
3. 在容器裡確認速度，`average rate` 要接近 **60** (按 Ctrl+C 結束)：
   ```bash
   ros2 topic hz /joint_states
   ```
4. 收資料：

```bash
ros2 run motor_rod data_collector train     # 訓練集, 預設 40 回合約 15 分鐘
ros2 run motor_rod data_collector test      # 測試集, 預設 5 回合約 1.5 分鐘
```

每回合 = 10 秒激勵 + 5 秒歸零，回合之間會等連桿靜止。收完會印出：

```
  漏掉的步數: 0
  最大擺角: 0.266 rad
  命令延遲: 1 步, 跟 config 一致 (input_u 已對齊)
```

**漏掉的步數要是 0、命令延遲要是 1 步**，資料才可以用；否則重收 (見[常見問題](#7-常見問題))。

可以再畫圖檢查 (選用)：

```bash
python3 plot_data.py      # 波形與頻譜, 圖在 results/<實驗名稱>/plots/
```

### 步驟 5：先自己推導答案，再對答案

照[第 4 節](#4-正確答案怎麼來的)推出 A、B、C、D，然後：

```bash
python3 answer_key.py
```

### 步驟 6：訓練

```bash
python3 train.py          # CPU 約 40 秒, 最後的驗證集 R² 應該 > 99.9%
```

### 步驟 7：比對 ABCD

```bash
python3 extract_abcd.py
```

印出「答案 vs 學到的」A、B、C、D 對照表與每個元素的誤差。怎麼看見[第 5 節](#5-怎麼看結果)。

### 步驟 8：在測試資料上驗證

```bash
python3 validate.py
```

用測試集的輸入電壓，分別讓「答案的 ABCD」和「學到的 ABCD」預測角度，跟 Isaac 量到的比 R²，並畫圖。

所有輸出 (資料、模型、圖) 都在 `results/<實驗名稱>/`。

---

## 3. 設計輸入訊號 (my_signals.py)

```python
EXPERIMENT = "lab1_linear"     # 實驗名稱; 結果放在 results/<EXPERIMENT>/。每換一組訊號就換名字, 才不會蓋掉之前的
AMPLITUDE = 0.3                # 電壓振幅 (V)

TRAIN = [("PRBS", 16), ("CHIRP", 8), ("MULTISINE", 8), ("RAMPS", 8)]   # (訊號, 回合數)
TEST  = [("MULTISINE", 5)]

BUILTIN = {"PRBS": (6, 60), "CHIRP": (0.1, 3.0), ...}                  # 內建訊號的參數
CUSTOM  = {"SINE": sine, "STEPS": steps, "SQUARE_1HZ": square_1hz}     # 自訂訊號
```

**內建訊號**

| 名稱 | 波形 | 參數 |
|---|---|---|
| `PRBS` | 隨機正負方波 | 每個準位維持 (最少, 最多) 步，1 步 = 1/60 s |
| `CHIRP` | 掃頻正弦 | (起始, 結束) Hz |
| `MULTISINE` | 多個頻率的正弦相加 | (最低, 最高) Hz |
| `RAMPS` | 斜坡 + 保持 | 每段的頻率範圍 (Hz) |
| `NOISE` | 白雜訊 | 無 |

**自訂訊號**：寫一個函式，加進 `CUSTOM`，就能在 `TRAIN` / `TEST` 裡用它的名字。

```python
def my_wave(t, rng):              # t: 時間陣列 (0 ~ 10 s), rng: 亂數產生器
    f = rng.uniform(0.5, 1.5)     # 每回合隨機一個頻率
    return np.sin(2 * np.pi * f * t)   # 回傳跟 t 一樣長、值在 -1 ~ 1 的陣列

CUSTOM = {..., "MY_WAVE": my_wave}
TRAIN = [("MY_WAVE", 20), ("PRBS", 20)]
```

回傳值會乘上 `AMPLITUDE` 變成電壓，開頭 0.2 秒會自動淡入。檔案裡有三個範例可以參考。

**設計時要注意**

- **振幅**：0.3 V 時最大擺角約 0.27 rad。振幅越大，擺角越大，`sin θ ≈ θ` 越不成立，
  答案 (線性模型) 就越不準；0.6 V 以上差異就很明顯。
- **頻率**：這個系統的共振頻率約 **0.95 Hz** (是什麼、為什麼重要，見[第 4 節](#共振頻率-095-hz-是什麼))。
  訊號要在這附近有能量，模型才學得到共振 (極點)。`python3 my_signals.py` 會印出每種訊號、
  以及整個訓練集「共振頻率附近的能量比例」，太少時會提醒。
- **測試集**：用訓練時沒用過的訊號，最能看出模型是不是真的學會了。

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

J 是轉子加連桿對轉軸的轉動慣量 (連桿用平行軸定理)。電腦每 dt = 1/60 秒送一次電壓並保持不變
(零階保持，ZOH)，所以離散模型是

```
A = e^{A_c dt},   B = ∫₀^dt e^{A_c s} ds · B_c,   C 不變,   D = 0
```

可以用 `scipy.linalg.expm`，或 `control.ss(A_c, B_c, C, D).sample(dt)` 計算。`python3 answer_key.py` 的結果：

```
J = 0.011048 kg·m²   k = 0.3924 N·m/rad   c = 0.031667 N·m·s/rad   b = 0.13333 N·m/V
自然頻率 5.96 rad/s (0.948 Hz), 阻尼比 0.240

A = [[ 0.995149  0.016248]      B = [[0.001648]      C = I,  D = 0
     [-0.577078  0.948579]]          [0.196085]]
```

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

### extract_abcd.py 的對照表

```
A   答案                      學到的                    誤差 (%)
    [  0.995149   0.016248]   [  0.994909   0.016224]   [  0.02   0.15]
    [ -0.577078   0.948579]   [ -0.574130   0.948862]   [  0.51   0.03]
B   ...
自然頻率  答案 5.9596 rad/s   學到的 5.9438 rad/s
最大誤差: A 0.51%, B 6.39%, C 0.15%
```

預設設定下的正常結果：

| 項目 | 誤差 |
|---|---|
| A、C 的每個元素 | < 1% |
| B 的第二個元素 | < 1% |
| **B 的第一個元素** | **約 5–7%** (正常，見下方) |
| 自然頻率、阻尼比 | < 0.5% |
| validate.py 的 R² | > 99.9% |

**為什麼 B 的第一個元素差比較多？** 它很小 (0.0016)，代表「電壓在一步之內對角度的影響」。
Isaac 的物理引擎 (PhysX) 計算方式跟理想的零階保持有一點不同，這個小數字對它特別敏感。
其他元素在 1% 以內，就代表辨識成功。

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

只要改 `my_signals.py` (記得每次換 `EXPERIMENT` 名稱)：

| 實驗 | 怎麼改 | 觀察什麼 |
|---|---|---|
| **激勵不足** | `TRAIN = [("RAMPS", 40)]` 或 `[("STEPS", 40)]` | 共振附近沒能量時，自然頻率、阻尼比學得準不準？ |
| **單一頻率** | `TRAIN = [("SQUARE_1HZ", 40)]` | 只在一個頻率有資訊，Bode 圖在其他頻率還準嗎？ |
| **振幅與線性** | `AMPLITUDE = 0.1 / 0.3 / 0.6 / 1.0` | 振幅越大，學到的 ABCD 跟答案差多少？為什麼？ |
| **資料量** | 把 `TRAIN` 的回合數減半、再減半 | 需要多少資料才夠？ |
| **測試訊號** | `TEST` 換成自己設計、訓練沒用過的訊號 | 模型能不能預測沒看過的輸入？ |
| **自己設計** | 寫一個自訂訊號，只用它訓練 | 跟預設組合比，誤差是變大還變小？ |

---

## 7. 常見問題

| 狀況 | 解法 |
|---|---|
| `ros2 topic echo /joint_states` 沒有反應 | Isaac 有沒有在跑？(GUI 要按 Play；無頭模式要看到 `[run_headless] Play.`) 兩邊的 `ROS_DOMAIN_ID` 一樣嗎？ |
| 出現 `sequence size exceeds remaining buffer` | 無害，不用理它 |
| 收資料時 `漏掉的步數` 不是 0，或延遲不是 1 步 | 電腦太忙或 Isaac 卡住。關掉其他程式，重收這一份資料 |
| `擺角 ... 超過 1.2 rad, 剩下的激勵改送 0 V` | 振幅太大，把 `AMPLITUDE` 調小 |
| `my_signals.py 設定有錯: ...` | 照訊息修改 `my_signals.py` (名稱打錯、值超過 ±1 等)，先用 `python3 my_signals.py` 檢查 |
| `找不到 .../train.csv` | 還沒收資料，或 `EXPERIMENT` 名稱跟收資料時不一樣 |
| `沒有靜止` 的錯誤 | 重開 Isaac：在無頭 Isaac 的終端機按 Ctrl+C，重跑 `run_headless.py`，再重跑收集器 |
| 收資料很慢 (`ros2 topic hz /joint_states` 遠低於 60) | 用的是 GUI 的 Isaac。關掉它，改用無頭模式 (步驟 4) |
| 改了 `config.py` 沒生效 | 第一次 build 沒加 `--symlink-install`；`rm -rf build install log` 後重新 `colcon build --symlink-install` |
| 圖沒有跳出視窗 | 正常，圖都存成 PNG 在 `results/<實驗名稱>/plots/`，可用 VS Code 點開 |

---

## 8. 檔案說明

```
motor_rod_sysid/
├── my_signals.py           ★ 要改的: 輸入訊號 (python3 my_signals.py 預覽)
├── answer_key.py           印出正確答案
├── plot_data.py            畫圖檢查收到的資料
├── train.py                訓練模型
├── extract_abcd.py         比對 ABCD
├── validate.py             在測試資料上驗證
├── run_docker.sh           進入 ROS 2 容器
├── results/<實驗名稱>/      資料、模型、圖 (執行後產生)
├── isaac_usd/motor_rod.usd Isaac 場景
├── src/motor_rod/          ROS 2 package: 收資料 node、模型、正確答案推導、設定 (config.py)
├── isaac_scripts/          產生場景、isaac 無頭模式
└── docker/                 容器設定
```

---

## 9. 附錄
### config.py

[src/motor_rod/motor_rod/config.py](src/motor_rod/motor_rod/config.py) 是預設的參數 (機構、馬達、時序、模型、訓練)，
訊號相關設定從 `my_signals.py` 讀入。常用的：

| 參數 | 說明 |
|---|---|
| `model_type` | `"linear"` 或 `"nonlinear"` (大振幅時用) |
| `state_dim`, `target_cols` | 模型階數、量測輸出 (改成 `("pos_motor",)` 只量角度) |
| `detailed_report` | `True` 時 `extract_abcd.py` 印完整報告 |
| `abort_angle` | 擺角超過就停止激勵 |
| 機構、馬達、`physics_hz` | **改了要重新產生場景** (下一節)，否則 Isaac 和答案會對不上 |

### 重新產生 Isaac 場景

```bash
isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py     # 依 config.py 寫出 isaac_usd/motor_rod.usd
```

質量、慣量由 `plant.mass_properties()` 算，跟答案用同一份公式。

### 技術備註

- **時序**：Isaac 每個 frame 固定前進 1/60 s，Action Graph 每 frame 收命令、發狀態一次 → dt = 1/60 s。
  每個 frame 內 PhysX 走 20 個小步 (1200 Hz)。只走 1 步時 B[0] 會差 97%，步數越多越接近 ZOH 答案 (誤差約與步數成反比)。
- **命令延遲 1 步**：命令要到下一個 frame 才生效，所以收集器存的 `input_u` = 上一步送出的 `cmd_u`，模型用 `input_u`。
  存檔時會用最小平方法驗證延遲。
- **ROS 2 通訊**：容器用 `--network host`，並用 [docker/fastdds_udp.xml](docker/fastdds_udp.xml) 強制 Fast DDS 只走 UDP；
  否則會走共享記憶體，出現「`ros2 topic list` 看得到、`echo` 收不到」。
- **無頭模式**：`run_headless.py` 關掉 viewport 繪圖 (場景沒有相機，不需要畫面)，並用牆上時鐘節流在 1 倍即時。
  不關的話，即使沒有視窗，RTX 每個 frame 都在繪圖，也會比即時慢。
- **場景設定**：重力明確寫在場景裡；關節阻尼 = B + Kt·Ke/R (USD 單位是每度，寫入 c·π/180)；
  連桿的 PhysX 預設阻尼 (0.05) 設為 0；沒有碰撞體。電壓 → 力矩的 Kt/R 在收集器裡乘。
- **進階 (需改 config.py)**：大振幅非線性 (`AMPLITUDE = 1.5`、`abort_angle = 1.6`、`model_type = "nonlinear"`、
  `learning_rate = 3e-3`、`epochs = 200`)；只量角度 (`target_cols`)；階數錯誤 (`state_dim = 1` 或 `3`)。
