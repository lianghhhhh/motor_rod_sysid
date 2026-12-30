"""實驗設定。

場景 (isaac_scripts/scene.py)、答案 (plant.py)、收資料 (collect.py)、
訓練與比對腳本全部 import 這一份, 所以「Isaac 裡的機構」和「正確答案的 ABCD」
永遠用同一組物理參數。要改設定就改這個檔案再重跑。
user的設定在專案根目錄的 experiment.py (實驗名稱、幾台馬達、每台的訊號) 與 my_signals.py (訊號),
由 user_config.py 讀進來並檢查, 這裡不用改。

單位一律 SI: 公尺、公斤、秒、弧度、伏特、安培、牛頓米。
"""

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

from . import user_config


def _repo_root() -> str:
    """專案根目錄 (有 isaac_usd/ 和 src/ 的那層)。

    results/ 一律放在這裡, 不管在哪個目錄執行 (例如在 results/ 裡跑收集器)。
    colcon --symlink-install 時 realpath 會指回 src/; 沒加的話從 install/ 往上找也找得到。
    """
    d = os.path.dirname(os.path.realpath(__file__))
    for _ in range(10):
        if os.path.isdir(os.path.join(d, "isaac_usd")) and os.path.isdir(os.path.join(d, "src")):
            return d
        d = os.path.dirname(d)
    return os.getcwd()


REPO_ROOT = _repo_root()


# experiment.py + my_signals.py, 已檢查過 (有錯在這裡就結束)。motors.py 把每台馬達換成自己的 config。
USER = user_config.load(REPO_ROOT)

# 訓練結束時的學習率 = 開始時的幾倍 (每個 epoch 乘同一個比例, 平均分配到所有 epochs)。
# 所以把 EPOCHS 調大時學習率會降得比較慢, 後面的 epochs 才有作用。
FINAL_LR_RATIO = {"linear": 0.05, "nonlinear": 0.135}


@dataclass(frozen=True)
class ExperimentConfig:
    # ------------------------------------------------------------------
    # 輸入訊號: 從 experiment.py 與 my_signals.py 讀, 不要在這裡改。
    # experiment = 輸出資料夾 results/<experiment>/ (experiment.py 的 EXPERIMENT)。
    # motor = 第幾台馬達 (1, 2, ...), 資料在 results/<experiment>/motor<n>/; 0 = 整個實驗 (模型、圖)。
    # 每台馬達的 config 由 motors.py 產生。亂數種子含 motor: 每台的波形都不一樣。
    # ------------------------------------------------------------------
    experiment: str = USER["experiment"]
    motor: int = 0
    amplitude: float = USER["amplitude"]
    train_signals: Tuple[Tuple[str, int], ...] = ()
    test_signals: Tuple[Tuple[str, int], ...] = ()
    builtin_signals: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(USER["builtin"]))
    custom_signals: Dict[str, Callable] = field(default_factory=lambda: dict(USER["custom"]))
    fade_in_steps: int = 12         # 激勵開頭的升餘弦淡入 0.2 s (0 = 關閉)

    # ------------------------------------------------------------------
    # 機構 (場景產生器照這些數字蓋 USD, plant.py 照這些數字算答案)
    #
    #   轉子: 實心圓柱, 轉軸 = 圓柱軸 = 馬達軸 (水平, 世界 X 軸)
    #   連桿: 長方體, 一端固定在轉子上, 靜止時垂直向下
    # 連桿受重力 -> 系統是一個「馬達驅動的單擺」, 小角度時是線性二階系統。
    # ------------------------------------------------------------------
    rotor_mass: float = 0.30        # kg
    rotor_radius: float = 0.05      # m
    rotor_length: float = 0.04      # m (沿轉軸方向的厚度)
    rod_mass: float = 0.20          # kg
    rod_length: float = 0.40        # m (從轉軸量到末端)
    rod_width: float = 0.02         # m (方形截面邊長)
    pivot_height: float = 0.80      # m, 轉軸離地高度 (只影響外觀)
    gravity: float = 9.81           # m/s^2

    # ------------------------------------------------------------------
    # DC 馬達 (電壓驅動)
    #
    #   L di/dt = V - R i - Ke w      電感很小 (L/R << dt) -> i = (V - Ke w) / R
    #   tau     = Kt i - B w        = (Kt/R) V - (B + Kt Ke / R) w
    #
    # 所以「電壓 -> 力矩」是一個常數增益 Kt/R, 反電動勢變成黏滯阻尼 Kt Ke / R。
    # 增益由收集器 (collect.py) 乘上去; 阻尼 B + Kt Ke/R 寫進 USD 的關節阻尼,
    # 由 PhysX 在每個物理步內隱式積分。
    # ------------------------------------------------------------------
    motor_R: float = 1.5            # 電樞電阻 (ohm)
    motor_Kt: float = 0.2           # 力矩常數 (N*m/A)
    motor_Ke: float = 0.2           # 反電動勢常數 (V*s/rad), SI 制下等於 Kt
    motor_B: float = 0.005          # 軸承黏滯摩擦 (N*m*s/rad)
    max_voltage: float = 6.0        # 驅動器電壓上限 (V)

    # ------------------------------------------------------------------
    # 時序 (詳見 README 第 9 節「技術備註」)。一列資料 = 一個 PhysX 物理步 = dt = 1/60 s。
    # 每個物理步: 積分前等命令 (pre-step 回呼, isaac_scripts/prestep.py), 積分後發狀態 (OnPhysicsStep)。
    # 正確答案是 PhysX 這一步的離散公式 (plant.py 的 physx_step), 不是 ZOH。
    # 命令延遲 d: 收到 x[k] 後送出的 u[k] 用來積分出 x[k+d]。Isaac 等到 u[k] 才積分, 所以 d = 1 (最小值),
    # 收集器存檔時會自動驗證。(改用 pre-step 之前命令也接 OnPhysicsStep, d = 2。)
    # 改這裡要重新產生場景 (isaac_scripts/build_scene.py)。physics_hz 跟 graph_hz 要相等。
    # ------------------------------------------------------------------
    physics_hz: int = 60
    graph_hz: int = 60
    dt: float = 1.0 / 60.0
    # PhysX TGS 求解器每個物理步裡解關節阻尼的次數 (articulation 的 solverPositionIterationCount)。
    # 32 = PhysX 預設值, plant.physx_step 的公式在 32 實測誤差約 0.02%。場景和答案都讀這個值。
    # (設成 1 時 TGS 的位置更新不是單純的 theta + h omega, 公式會差約 6%, 不要用。)
    solver_position_iterations: int = 32
    command_delay: int = 1
    command_timeout: float = 0.05   # s (現實時間), 每步最多等命令多久, 沒等到這一步力矩給 0
    command_max_missed: int = 20    # 連續幾步沒等到就不再等 (收集器結束或斷線時模擬不會卡住)

    # ------------------------------------------------------------------
    # ROS 2
    # ------------------------------------------------------------------
    joint_name: str = "motor"       # USD 裡關節 prim 的名字 = /joint_states 裡的名字
    ros_domain_id: int = 30         # 寫進場景的預設值; Isaac 的環境變數 ROS_DOMAIN_ID 會覆蓋它

    # ------------------------------------------------------------------
    # 回合結構
    #   每回合 = episode_len 步激勵 + reset_len 步電壓為 0 (自由衰減)。
    #   收集開始前與每回合結束時都會等機構靜止, 所以每回合都從 x = 0 開始,
    #   跟訓練時的初始狀態一致。
    # ------------------------------------------------------------------
    episode_len: int = 600          # 10 s
    reset_len: int = 300            # 5 s

    # ------------------------------------------------------------------
    # 安全
    # ------------------------------------------------------------------
    # 擺角超過這個值就把電壓歸零, 讓阻尼把它停下來, 等靜止後再接回激勵
    # 1.5 V 時最大擺角約 1.5 rad, 所以設 1.6
    abort_angle: float = 1.6        # rad (92 度)
    settled_pos_tol: float = 0.01   # rad
    settled_vel_tol: float = 0.02   # rad/s
    settle_timeout: float = 30.0    # s (模擬時間)

    # ------------------------------------------------------------------
    # 模型 (model_type 從 experiment.py 的 MODEL 讀, 不要在這裡改)
    # ------------------------------------------------------------------
    # "linear":    x[k+1] = A x[k] + B u[k],  y[k] = C x[k] + D u[k]   (Dynamics-model/train_linear.py)
    # "nonlinear": x[k+1] = f(x[k], u[k]),    y[k] = g(x[k])          (Dynamics-model/train_nonlinear.py)
    #              ABCD 由 f, g 在平衡點的 Jacobian 得到
    model_type: str = USER["model"]
    state_dim: int = 2
    input_cols: Tuple[str, ...] = ("input_u",)
    # 量測輸出: 兩個都量 -> 答案的 C = I; 改成 ("pos_motor",) 只量角度 -> C = [1, 0]。
    target_cols: Tuple[str, ...] = ("pos_motor", "vel_motor")
    nonlinear_hidden: int = 64

    # ------------------------------------------------------------------
    # 訓練 (learning_rate、epochs 從 experiment.py 的 LEARNING_RATE、EPOCHS 讀, 不要在這裡改)
    # ------------------------------------------------------------------
    batch_size: int = 8
    learning_rate: float = USER["learning_rate"]
    epochs: int = USER["epochs"]
    final_lr_ratio: float = FINAL_LR_RATIO[USER["model"]]
    val_ratio: float = 0.2
    seed: int = 42
    log_every: int = 50             # 每幾個 epoch 印一行

    # ------------------------------------------------------------------
    # 比對與可視化
    # ------------------------------------------------------------------
    # False: extract_abcd.py / answer_key.py 只印「答案 vs 學到的 ABCD」對照表。
    # True:  另外印原始 ABCD、極點、馬可夫參數、反推物理常數、最小平方對照組、傳遞函數 (進階討論用)。
    detailed_report: bool = False
    markov_steps: int = 6           # 印出幾個馬可夫參數 (脈衝響應) 比較 (detailed_report)
    viz_test_episodes: Tuple[int, ...] = (0,)   # validate.py 每台馬達畫哪幾個測試回合

    # ------------------------------------------------------------------
    # 衍生值
    # ------------------------------------------------------------------
    @property
    def lr_decay_gamma(self) -> float:
        """每個 epoch 學習率乘上的比例。"""
        return self.final_lr_ratio ** (1.0 / self.epochs)

    @property
    def seq_len(self) -> int:
        return self.episode_len + self.reset_len

    @property
    def input_dim(self) -> int:
        return len(self.input_cols)

    @property
    def output_dim(self) -> int:
        return len(self.target_cols)

    @property
    def experiment_dir(self) -> str:
        return os.path.join(REPO_ROOT, "results", self.experiment)

    @property
    def motor_dir(self) -> str:
        """results/<experiment>/motor<n>/: 這台馬達的 train.csv 與 test.csv。"""
        if self.motor < 1:
            raise ValueError("motor_dir 只有單台馬達的 config 才有 (motors.motor_configs())")
        return os.path.join(self.experiment_dir, f"motor{self.motor}")

    @property
    def model_dir(self) -> str:
        return os.path.join(self.experiment_dir, "models")

    @property
    def plot_dir(self) -> str:
        return os.path.join(self.experiment_dir, "plots")

    @property
    def train_file(self) -> str:
        return os.path.join(self.motor_dir, "train.csv")

    @property
    def test_file(self) -> str:
        return os.path.join(self.motor_dir, "test.csv")

    @property
    def model_path(self) -> str:
        return os.path.join(self.model_dir, f"nssm_{self.model_type}_dim{self.state_dim}.pth")

    @property
    def scaler_path(self) -> str:
        return os.path.join(self.model_dir, f"scaler_{self.model_type}_dim{self.state_dim}.json")

    @property
    def matrix_path(self) -> str:
        return os.path.join(self.experiment_dir, f"abcd_{self.model_type}_dim{self.state_dim}.npz")


DEFAULT_CONFIG = ExperimentConfig()
