"""正確答案: 從物理參數推導「馬達 + 連桿」的 ABCD 矩陣。

推導
-----------------------------------
狀態 x = [theta, omega] (連桿角度, 角速度), 輸入 u = 馬達電壓 V。

    J theta'' = tau_motor - m_rod g d sin(theta)
    tau_motor = (Kt/R) V - (B + Kt Ke / R) omega          (電感忽略, 見 config.py)

令 k = m_rod g d (重力剛性), c = B + Kt Ke / R (阻尼), b = Kt / R (電壓->力矩),
小角度 sin(theta) ~ theta:

    d/dt [theta]   [   0      1  ] [theta]   [  0  ]
         [omega] = [ -k/J   -c/J ] [omega] + [ b/J ] V

    y = C x,  C = I (量角度和角速度) 或 [1, 0] (只量角度),  D = 0

離散化: 一列資料 = PhysX 走一個物理步 (h = dt), 所以答案是 PhysX 這一步實際做的計算,
不是 ZOH。PhysX 的 TGS 求解器一步分兩段 (N = config.solver_position_iterations):

    1. 重力力矩、馬達力矩一次加到角速度上:   omega' = omega + h (-k theta + b V) / J
    2. 關節阻尼 c 分 N 個小段隱式求解, 每段 h/N:
           omega_i = r omega_{i-1},   theta_i = theta_{i-1} + (h/N) omega_i,   r = 1 / (1 + h c / (N J))

整理成矩陣 (s = r (1 - r^N) / (N (1 - r)), 是 N 段平均下來的角速度比例):

    A_d = [[1 - h s h k/J,   h s],      B_d = [[h s h b/J],
           [  - r^N h k/J,   r^N]]             [  r^N h b/J]]

N = 32 (PhysX 預設) 時實測 A、B 跟這個公式差約 0.02%。N 很小 (例如 1) 時 TGS 的細節
不完全照這個模型, 公式會差幾 %, 所以 config 固定用 32。

對照: 理想的零階保持 (ZOH) 離散化是 A = e^{A_c h}, B = (integral_0^h e^{A_c s} ds) B_c (zoh())。
PhysX 的公式和 ZOH 很接近, 但 B 的第一個元素 (電壓 -> 角度) 約是 ZOH 的 2 倍,
因為角度是用「這一步結束時」的角速度積出來的。describe() 會把兩者並列。


J 是轉動部分對轉軸的轉動慣量, 由轉子 (實心圓柱) 與連桿 (長方體, 平行軸定理) 相加。
mass_properties() 算出的質心與慣量也是場景產生器寫進 USD 的值, 兩邊保證一致。
(numpy/scipy 只在函式內 import, 讓 Isaac 的 Python 也能只拿 mass_properties()。)
"""

import math
from typing import Dict

from .config import ExperimentConfig

OUTPUT_ROW = {"pos_motor": 0, "vel_motor": 1}


def mass_properties(cfg: ExperimentConfig) -> Dict[str, object]:
    """轉動部分 (轉子 + 連桿) 的質量性質, 座標原點在轉軸上。

    連桿座標系: X = 轉軸, 連桿靜止時沿 -Z 方向。兩個零件都對 X=0、Y=0 平面對稱,
    所以慣性積為 0, 主軸就是座標軸。
    """
    m_m, r, h = cfg.rotor_mass, cfg.rotor_radius, cfg.rotor_length
    m_r, length, w = cfg.rod_mass, cfg.rod_length, cfg.rod_width

    # 轉子: 實心圓柱, 軸沿 X
    rotor_ixx = 0.5 * m_m * r ** 2
    rotor_iyy = m_m * (3 * r ** 2 + h ** 2) / 12.0
    # 連桿: 長方體 (X: w, Y: w, Z: length), 質心在 (0, 0, -length/2)
    rod_ixx = m_r * (w ** 2 + length ** 2) / 12.0
    rod_iyy = rod_ixx
    rod_izz = m_r * (w ** 2 + w ** 2) / 12.0
    rod_z = -length / 2.0

    mass = m_m + m_r
    com_z = m_r * rod_z / mass
    # 對合成質心的慣量 (平行軸定理; X、Y 軸的偏移量都是 z 方向距離)
    ixx = rotor_ixx + m_m * com_z ** 2 + rod_ixx + m_r * (rod_z - com_z) ** 2
    iyy = rotor_iyy + m_m * com_z ** 2 + rod_iyy + m_r * (rod_z - com_z) ** 2
    izz = rotor_iyy + rod_izz
    # 對轉軸 (通過原點的 X 軸) 的轉動慣量
    j_pivot = rotor_ixx + rod_ixx + m_r * rod_z ** 2

    return {
        "mass": mass,
        "com": (0.0, 0.0, com_z),
        "inertia_com": (ixx, iyy, izz),
        "J": j_pivot,
        # 重力剛性 k = M g |com_z| = m_rod g (L/2)
        "k": mass * cfg.gravity * abs(com_z),
    }


def physical_constants(cfg: ExperimentConfig) -> Dict[str, float]:
    """J, k, c, b 與由它們導出的自然頻率、阻尼比、靜態增益。"""
    props = mass_properties(cfg)
    J, k = props["J"], props["k"]
    c = cfg.motor_B + cfg.motor_Kt * cfg.motor_Ke / cfg.motor_R
    b = cfg.motor_Kt / cfg.motor_R
    wn = math.sqrt(k / J)
    return {
        "J": J, "k": k, "c": c, "b": b,
        "wn": wn,
        "fn_hz": wn / (2 * math.pi),
        "zeta": c / (2 * math.sqrt(k * J)),
        "static_gain": b / k,        # rad/V
    }


def output_matrix(cfg: ExperimentConfig):
    """依 target_cols 選出 C 的列。"""
    import numpy as np
    rows = []
    for name in cfg.target_cols:
        if name not in OUTPUT_ROW:
            raise ValueError(f"答案只定義了 {sorted(OUTPUT_ROW)} 這兩種輸出, 收到 {name!r}")
        row = np.zeros(2)
        row[OUTPUT_ROW[name]] = 1.0
        rows.append(row)
    return np.array(rows)


def continuous_abcd(cfg: ExperimentConfig):
    """連續時間 (A_c, B_c, C, D)。"""
    import numpy as np
    p = physical_constants(cfg)
    A = np.array([[0.0, 1.0],
                  [-p["k"] / p["J"], -p["c"] / p["J"]]])
    B = np.array([[0.0],
                  [p["b"] / p["J"]]])
    C = output_matrix(cfg)
    D = np.zeros((C.shape[0], 1))
    return A, B, C, D


def zoh(A_c, B_c, dt: float):
    """零階保持離散化: 對 [[A, B], [0, 0]] dt 取矩陣指數。"""
    import numpy as np
    from scipy.linalg import expm
    n, m = B_c.shape
    block = np.zeros((n + m, n + m))
    block[:n, :n] = A_c
    block[:n, n:] = B_c
    phi = expm(block * dt)
    return phi[:n, :n], phi[:n, n:]


def physx_step(cfg: ExperimentConfig):
    """PhysX (TGS) 走一個物理步的 (A_d, B_d), 推導見檔案開頭。"""
    import numpy as np
    p = physical_constants(cfg)
    J, k, c, b = p["J"], p["k"], p["c"], p["b"]
    h, n = cfg.dt, cfg.solver_position_iterations
    r = 1.0 / (1.0 + h * c / (n * J))
    rn = r ** n
    s = r * (1.0 - rn) / (n * (1.0 - r))
    A = np.array([[1.0 - h * s * h * k / J, h * s],
                  [-rn * h * k / J, rn]])
    B = np.array([[h * s * h * b / J],
                  [rn * h * b / J]])
    return A, B


def physx_step_inverse(A, B, cfg: ExperimentConfig):
    """physx_step 的反運算: 從 (真實座標下的) 離散 A、B 反推 k/J, c/J, b/J。

    只用第二列: A[1,1] = r^N, A[1,0] = -r^N h k/J, B[1,0] = r^N h b/J。
    不能用 ZOH 的反運算 (矩陣對數), 資料不是 ZOH 產生的, c/J 會偏差約 10%。
    """
    h, n = cfg.dt, cfg.solver_position_iterations
    rn = float(A[1, 1])
    r = rn ** (1.0 / n)
    return {
        "k/J": -float(A[1, 0]) / (rn * h),
        "c/J": n * (1.0 / r - 1.0) / h,
        "b/J": float(B[1, 0]) / (rn * h),
    }


def discrete_abcd(cfg: ExperimentConfig):
    """離散時間 (A_d, B_d, C_d, D_d), 取樣週期 cfg.dt。這就是要對的答案 (PhysX 一個物理步)。"""
    _, _, C, D = continuous_abcd(cfg)
    A_d, B_d = physx_step(cfg)
    return A_d, B_d, C, D


def describe(cfg: ExperimentConfig) -> str:
    """答案的文字摘要。"""
    import numpy as np
    np.set_printoptions(precision=6, suppress=True)
    p = physical_constants(cfg)
    A_c, B_c, C, D = continuous_abcd(cfg)
    A_d, B_d, _, _ = discrete_abcd(cfg)
    A_z, B_z = zoh(A_c, B_c, cfg.dt)
    lines = [
        "物理常數",
        f"  J (轉動慣量)        = {p['J']:.6f} kg*m^2",
        f"  k (重力剛性 m g d)  = {p['k']:.6f} N*m/rad",
        f"  c (阻尼 B+KtKe/R)   = {p['c']:.6f} N*m*s/rad",
        f"  b (電壓->力矩 Kt/R) = {p['b']:.6f} N*m/V",
        f"  自然頻率 wn = {p['wn']:.4f} rad/s ({p['fn_hz']:.3f} Hz), "
        f"阻尼比 zeta = {p['zeta']:.4f}, 靜態增益 = {p['static_gain']:.4f} rad/V",
        "",
        "連續時間  x' = A_c x + B_c u",
        f"A_c =\n{A_c}",
        f"B_c =\n{B_c}",
        "",
        f"離散時間 (PhysX 一個物理步, dt = {cfg.dt:.6f} s, TGS N = {cfg.solver_position_iterations})"
        f"  x[k+1] = A x[k] + B u[k],  y = C x + D u",
        f"A =\n{A_d}",
        f"B =\n{B_d}",
        f"C =\n{C}",
        f"D =\n{D}",
        f"離散極點 = {np.linalg.eigvals(A_d)}",
        "",
        "對照: 理想 ZOH 離散化 (不是答案, 只是比較; B 的第一個元素差約 2 倍)",
        f"A_zoh =\n{A_z}",
        f"B_zoh =\n{B_z}",
    ]
    return "\n".join(lines)
