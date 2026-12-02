"""狀態空間模型的比對工具 (純 NumPy/SciPy)。

為什麼不能直接逐元素比 A, B, C?
--------------------------------
同一個輸入輸出關係有無限多組 (A, B, C, D): 對任何可逆矩陣 T, 令 x' = T^-1 x,

    A' = T^-1 A T,   B' = T^-1 B,   C' = C T,   D' = D

輸入到輸出的行為完全一樣。神經網路學到的狀態 x 只是「某一組」座標, 所以要比對,
有兩條路:

1. 比「不隨座標改變的量」(invariants):
   - A 的特徵值 = 系統極點 -> 自然頻率、阻尼比
   - 馬可夫參數 (脈衝響應) h[0] = D, h[k] = C A^(k-1) B
   - 傳遞函數、Bode 圖
2. 把學到的模型「轉到答案的座標」再逐元素比:
   兩個模型的可觀測矩陣 O = [C; CA; ...] 滿足 O_learned T = O_true,
   解出 T 後代入上面的公式。只有在兩者階數相同且可觀測時才做得到。
"""

import numpy as np


def observability(A, C):
    n = A.shape[0]
    blocks, M = [], C
    for _ in range(n):
        blocks.append(M)
        M = M @ A
    return np.vstack(blocks)


def similarity_to(A, B, C, D, A_ref, C_ref):
    """把 (A, B, C, D) 轉到 (A_ref, C_ref) 的座標。回傳 (A', B', C', D', T) 或 None。

    T 由 O(A, C) T = O(A_ref, C_ref) 的最小平方解得到, 所以參考模型只需要 A_ref, C_ref。
    階數不同, 或任一方不可觀測時回傳 None。
    """
    if A.shape != A_ref.shape:
        return None
    O = observability(A, C)
    O_ref = observability(A_ref, C_ref)
    n = A.shape[0]
    if np.linalg.matrix_rank(O) < n or np.linalg.matrix_rank(O_ref) < n:
        return None
    T = np.linalg.lstsq(O, O_ref, rcond=None)[0]
    Ti = np.linalg.inv(T)
    return Ti @ A @ T, Ti @ B, C @ T, D, T


def markov_parameters(A, B, C, D, count: int):
    """h[0] = D, h[k] = C A^(k-1) B。回傳 [count, p, m]。"""
    out = [D]
    M = B
    for _ in range(count - 1):
        out.append(C @ M)
        M = A @ M
    return np.array(out)


def to_continuous(A, B, dt):
    """ZOH 的反運算: 對 [[A, B], [0, I]] 取矩陣對數再除以 dt。"""
    from scipy.linalg import logm
    n, m = B.shape
    blk = np.zeros((n + m, n + m))
    blk[:n, :n], blk[:n, n:] = A, B
    blk[n:, n:] = np.eye(m)
    L = np.real(logm(blk)) / dt
    return L[:n, :n], L[:n, n:]


def pole_summary(A, dt):
    """離散極點 -> 連續極點 s = ln(z)/dt -> 自然頻率與阻尼比。"""
    z = np.linalg.eigvals(A)
    s = np.log(z.astype(complex)) / dt
    wn = np.abs(s)
    zeta = -np.real(s) / np.where(wn > 0, wn, 1)
    return z, s, wn, zeta


def simulate(A, B, C, D, u, x0=None):
    """離散時間模擬: u [T, m] -> y [T, p], x 從 x0 (預設 0) 開始。"""
    u = np.asarray(u, dtype=float).reshape(len(u), -1)
    x = np.zeros(A.shape[0]) if x0 is None else np.asarray(x0, dtype=float)
    y = np.zeros((len(u), C.shape[0]))
    for k in range(len(u)):
        y[k] = C @ x + D @ u[k]
        x = A @ x + B @ u[k]
    return y


def relative_error(est, ref):
    """逐元素相對誤差, 答案為 0 的元素改用絕對誤差。"""
    est, ref = np.asarray(est), np.asarray(ref)
    scale = np.where(np.abs(ref) > 1e-12, np.abs(ref), 1.0)
    return np.abs(est - ref) / scale
