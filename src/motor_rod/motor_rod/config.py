"""實驗設定。

場景產生器 (isaac_scripts/build_scene.py)、答案 (plant.py)、ROS 收資料 node、
訓練與比對腳本全部 import 這一份, 所以「Isaac 裡的機構」和「正確答案的 ABCD」
永遠用同一組物理參數。所有腳本都不吃命令列參數, 要改設定就改這個檔案再重跑。

單位一律 SI: 公尺、公斤、秒、弧度、伏特、安培、牛頓米。
"""

import importlib.util
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple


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


def _load_student_signals():
    """讀專案根目錄的 my_signals.py。"""
    path = os.path.join(REPO_ROOT, "my_signals.py")
    spec = importlib.util.spec_from_file_location("my_signals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_SIGNALS = _load_student_signals()


@dataclass(frozen=True)
class ExperimentConfig:
    # ------------------------------------------------------------------
    # 輸入訊號: 從 my_signals.py 讀, 不要在這裡改。
    # 一輪實驗的所有輸出 (資料、模型、矩陣、圖) 都放在 results/<experiment>/。
    # ------------------------------------------------------------------
    experiment: str = _SIGNALS.EXPERIMENT
    amplitude: float = _SIGNALS.AMPLITUDE
    train_signals: Tuple[Tuple[str, int], ...] = tuple(tuple(x) for x in _SIGNALS.TRAIN)
    test_signals: Tuple[Tuple[str, int], ...] = tuple(tuple(x) for x in _SIGNALS.TEST)
    builtin_signals: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(_SIGNALS.BUILTIN))
    custom_signals: Dict[str, Callable] = field(default_factory=lambda: dict(_SIGNALS.CUSTOM))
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
    # 增益由收集器 (data_collection.py) 乘上去; 阻尼 B + Kt Ke/R 寫進 USD 的關節阻尼,
    # 由 PhysX 在每個物理步內隱式積分。
    # ------------------------------------------------------------------
    motor_R: float = 1.5            # 電樞電阻 (ohm)
    motor_Kt: float = 0.2           # 力矩常數 (N*m/A)
    motor_Ke: float = 0.2           # 反電動勢常數 (V*s/rad), SI 制下等於 Kt
    motor_B: float = 0.005          # 軸承黏滯摩擦 (N*m*s/rad)
    max_voltage: float = 6.0        # 驅動器電壓上限 (V)

    # ------------------------------------------------------------------
    # 時序 (詳見 README 第 9 節「技術備註」)。一列資料 = 一個 Isaac frame = dt = 1/60 s。
    # 每個 frame 內 PhysX 走 physics_hz / graph_hz = 20 個小步 (細分才會接近 ZOH 答案)。
    # 命令晚一個 frame 才生效 -> command_delay_steps = 1, 收集器存檔時會自動驗證。
    # 改這裡要重新產生場景 (isaac_scripts/build_scene.py)。
    # ------------------------------------------------------------------
    physics_hz: int = 1200
    graph_hz: int = 60
    dt: float = 1.0 / 60.0
    command_delay_steps: int = 1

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
    abort_angle: float = 1.2        # rad (69 度)
    settled_pos_tol: float = 0.01   # rad
    settled_vel_tol: float = 0.02   # rad/s
    settle_timeout: float = 30.0    # s (模擬時間)

    # ------------------------------------------------------------------
    # 模型
    # ------------------------------------------------------------------
    # "linear":    x[k+1] = A x[k] + B u[k],  y[k] = C x[k] + D u[k]   (Dynamics-model/train_linear.py)
    # "nonlinear": x[k+1] = f(x[k], u[k]),    y[k] = g(x[k])          (Dynamics-model/train_nonlinear.py)
    #              ABCD 由 f, g 在平衡點的 Jacobian 得到
    model_type: str = "linear"
    state_dim: int = 2
    input_cols: Tuple[str, ...] = ("input_u",)
    # 量測輸出: 兩個都量 -> 答案的 C = I; 改成 ("pos_motor",) 只量角度 -> C = [1, 0]。
    target_cols: Tuple[str, ...] = ("pos_motor", "vel_motor")
    nonlinear_hidden: int = 64

    # ------------------------------------------------------------------
    # 訓練
    # ------------------------------------------------------------------
    batch_size: int = 8
    learning_rate: float = 1e-2
    epochs: int = 300
    lr_decay_gamma: float = 0.99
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
    viz_test_episodes: Tuple[int, ...] = (0, 1)

    # ------------------------------------------------------------------
    # 衍生值
    # ------------------------------------------------------------------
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
    def data_dir(self) -> str:
        return os.path.join(self.experiment_dir, "data")

    @property
    def model_dir(self) -> str:
        return os.path.join(self.experiment_dir, "models")

    @property
    def plot_dir(self) -> str:
        return os.path.join(self.experiment_dir, "plots")

    @property
    def data_file(self) -> str:
        return os.path.join(self.data_dir, "train.csv")

    @property
    def test_file(self) -> str:
        return os.path.join(self.data_dir, "test.csv")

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
