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

離散化: 控制器每 dt 秒送一次電壓並保持不變 (零階保持, ZOH), 所以

    A_d = e^{A_c dt},   B_d = (integral_0^dt e^{A_c s} ds) B_c,   C_d = C,   D_d = D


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


def discrete_abcd(cfg: ExperimentConfig):
    """離散時間 (A_d, B_d, C_d, D_d), 取樣週期 cfg.dt。這就是要對的答案。"""
    A_c, B_c, C, D = continuous_abcd(cfg)
    A_d, B_d = zoh(A_c, B_c, cfg.dt)
    return A_d, B_d, C, D


def describe(cfg: ExperimentConfig) -> str:
    """答案的文字摘要。"""
    import numpy as np
    np.set_printoptions(precision=6, suppress=True)
    p = physical_constants(cfg)
    A_c, B_c, C, D = continuous_abcd(cfg)
    A_d, B_d, _, _ = discrete_abcd(cfg)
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
        f"離散時間 (ZOH, dt = {cfg.dt:.6f} s)  x[k+1] = A x[k] + B u[k],  y = C x + D u",
        f"A =\n{A_d}",
        f"B =\n{B_d}",
        f"C =\n{C}",
        f"D =\n{D}",
        f"離散極點 = {np.linalg.eigvals(A_d)}",
    ]
    return "\n".join(lines)
