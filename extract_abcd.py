"""從訓練好的模型取出 ABCD, 跟正確答案比對。

    python3 extract_abcd.py

預設只印「答案 vs 學到的 ABCD」對照表 (學到的已轉到答案的座標 theta, omega)。
config.py 設 detailed_report = True 會印完整的六個部分:
  1. 取出 ABCD
       linear:    直接讀權重 f_net = [A | B], g_net = C
       nonlinear: 找 u = 0 的平衡點, 對 f, g 取 Jacobian (線性化)
     再換回物理單位: B / u_scale, diag(y_scale) C
  2. 不隨座標改變的量: 極點 (自然頻率、阻尼比)、直流增益、馬可夫參數 (脈衝響應)
  3. 座標轉換: 把學到的模型轉到答案的座標 (theta, omega), 逐元素比 A, B, C, D
  4. 反推物理常數: 由離散 (A, B) 求連續 (A_c, B_c), 讀出 k/J, c/J, b/J
  5. 對照組: 狀態全量測時, 直接最小平方法解 x[k+1] = A x[k] + B u[k]
  6. Bode 圖 (答案 vs 學到的)

結果存到 results/<experiment>/abcd_<type>_dim<n>.npz, 給 validate.py 用。
"""

import os
import sys
import unicodedata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from motor_rod import plant, ss_tools  # noqa: E402
from motor_rod.analysis import least_squares_ab  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.model import Scaler, load_model  # noqa: E402
from motor_rod.motors import read_all  # noqa: E402
from motor_rod.plots import plt, save  # noqa: E402

np.set_printoptions(precision=6, suppress=True, linewidth=120)
LINE = "=" * 64


def section(title):
    print(f"\n{LINE}\n  {title}\n{LINE}")


def side_by_side(name, est, ref, label_est="學到的"):
    err = ss_tools.relative_error(est, ref)
    print(f"\n{name}  答案:\n{ref}\n{name}  {label_est}:\n{est}\n{name}  相對誤差 (%):\n{err * 100}")


def _width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text, width):
    return text + " " * max(0, width - _width(text))


def compare_table(name, ref, est):
    """一個矩陣一張表: 答案 | 學到的 | 誤差 (%)。"""
    err = ss_tools.relative_error(est, ref) * 100
    cols = [["[" + " ".join(f"{v:10.6f}" for v in row) + "]" for row in m] for m in (ref, est)]
    cols.append(["[" + " ".join(f"{v:6.2f}" for v in row) + "]" for row in err])
    widths = [max(len(c) for c in col) + 3 for col in cols]
    print("\n" + _pad(name, 4) + "".join(_pad(h, w) for h, w in zip(("答案", "學到的", "誤差 (%)"), widths)))
    for r in range(ref.shape[0]):
        print("    " + "".join(_pad(col[r], w) for col, w in zip(cols, widths)))
    return err


def frequency_response(A, B, C, D, freqs_hz, dt):
    """H(e^{j w dt}) = C (zI - A)^-1 B + D, 回傳 [F, p, m] 複數。"""
    z = np.exp(1j * 2 * np.pi * freqs_hz * dt)
    n = A.shape[0]
    return np.array([C @ np.linalg.solve(zk * np.eye(n) - A, B) + D for zk in z])


def learned_abcd(model, scaler):
    if cfg.model_type == "nonlinear":
        x_eq, iters = model.equilibrium(torch.zeros(1, cfg.input_dim))
        with torch.no_grad():
            y_eq = model.output(x_eq).numpy().ravel() * scaler.y_scale.numpy()
        An, Bn, Cn, Dn = model.abcd(x_eq=x_eq)
        return scaler.to_physical(An, Bn, Cn, Dn), (x_eq, iters, y_eq)
    return scaler.to_physical(*model.abcd()), None


def concise_report(learned, answer, transformed, eq_info):
    A, B, C, D = learned
    A_t, B_t, C_t, D_t = answer
    dt = cfg.dt
    how = "在平衡點線性化" if cfg.model_type == "nonlinear" else "直接讀權重"
    print(f"\n答案 vs 學到的 ABCD   ({cfg.model_type} NSSM, state_dim = {cfg.state_dim}, {how})")
    if eq_info is not None:
        print(f"  平衡點的輸出 y_eq = {eq_info[2]}  (應接近 0)")

    if transformed is None:
        print(f"\n學到的模型是 {A.shape[0]} 階, 答案是 {A_t.shape[0]} 階, 不能轉座標逐元素比。")
        print("只比不隨座標改變的量 (極點); 要逐元素比請把 state_dim 改成 2 重新訓練。")
    else:
        A_p, B_p, C_p, D_p, _ = transformed
        print("(學到的狀態座標是模型自己選的, 這裡已經轉到答案的座標 theta, omega 再比)")
        errs = {}
        for name, ref, est in (("A", A_t, A_p), ("B", B_t, B_p), ("C", C_t, C_p), ("D", D_t, D_p)):
            errs[name] = compare_table(name, ref, est)

    _, _, wn_t, zeta_t = ss_tools.pole_summary(A_t, dt)
    _, _, wn_l, zeta_l = ss_tools.pole_summary(A, dt)
    print(f"\n自然頻率  答案 {np.max(wn_t):.4f} rad/s   學到的 {np.max(wn_l):.4f} rad/s")
    print(f"阻尼比    答案 {np.min(zeta_t):.4f}         學到的 {np.min(zeta_l):.4f}")

    if transformed is not None:
        print("\n最大誤差: " + ", ".join(f"{k} {v.max():.2f}%" for k, v in errs.items() if k != "D"))
        if "pos_motor" in cfg.target_cols and errs["B"][0, 0] > 2:
            print("  B 的第一個元素很小 (一步之內角度的變化), 在資料裡的訊號最弱, 誤差通常比其他元素大;")
            print("  其他元素在 1% 以內就代表辨識成功 (見 README 第 5 節)。")
    print("\n完整報告 (原始 ABCD、脈衝響應、反推 J/k/c、最小平方對照組): config.py 設 detailed_report = True")


def detailed_report(learned, answer, transformed, eq_info):
    A, B, C, D = learned
    A_t, B_t, C_t, D_t = answer
    dt = cfg.dt

    # ------------------------------------------------------------------
    section(f"1. 取出 ABCD  ({cfg.model_type} NSSM, state_dim = {cfg.state_dim})")
    if eq_info is not None:
        x_eq, iters, y_eq = eq_info
        print(f"u = 0 的平衡點 (迭代 {iters} 次): x_eq = {x_eq.numpy().ravel()}")
        print(f"平衡點的輸出 (物理單位) y_eq = {y_eq}  (應該接近 0: 連桿靜止下垂)")
    print("物理單位 (輸入 V, 輸出 " + ", ".join(cfg.target_cols) + "):")
    print(f"A =\n{A}\nB =\n{B}\nC =\n{C}\nD =\n{D}")
    print("\n注意: 學到的狀態只是「某一組」座標, 這組 A, B, C 不必長得像答案;")
    print("      要比對請看下面第 2 (不變量) 與第 3 (轉座標後) 部分。")

    # ------------------------------------------------------------------
    section("2. 不隨座標改變的量")
    z_t, s_t, wn_t, zeta_t = ss_tools.pole_summary(A_t, dt)
    z_l, s_l, wn_l, zeta_l = ss_tools.pole_summary(A, dt)
    print(f"離散極點  答案   {np.sort_complex(z_t)}")
    print(f"          學到的 {np.sort_complex(z_l)}")
    print(f"自然頻率  答案   {np.sort(wn_t)} rad/s   學到的 {np.sort(wn_l)} rad/s")
    print(f"阻尼比    答案   {np.sort(zeta_t)}            學到的 {np.sort(zeta_l)}")
    try:
        dc_t = C_t @ np.linalg.solve(np.eye(len(A_t)) - A_t, B_t) + D_t
        dc_l = C @ np.linalg.solve(np.eye(len(A)) - A, B) + D
        print(f"直流增益  答案   {dc_t.ravel()}   學到的 {dc_l.ravel()}   (rad/V, rad/s/V)")
    except np.linalg.LinAlgError:
        print("直流增益: (I - A) 不可逆, 略過")

    h_t = ss_tools.markov_parameters(A_t, B_t, C_t, D_t, cfg.markov_steps)
    h_l = ss_tools.markov_parameters(A, B, C, D, cfg.markov_steps)
    print("\n馬可夫參數 (脈衝響應) h[k] = C A^(k-1) B:")
    for i, name in enumerate(cfg.target_cols):
        print(f"  輸出 {name}:")
        for k in range(cfg.markov_steps):
            ref, est = h_t[k, i, 0], h_l[k, i, 0]
            err = abs(est - ref) / abs(ref) * 100 if abs(ref) > 1e-12 else float("nan")
            print(f"    h[{k}]  答案 {ref:+.6e}  學到的 {est:+.6e}  誤差 {err:6.2f}%")

    # ------------------------------------------------------------------
    section("3. 轉到答案的座標 (theta, omega) 後逐元素比較")
    if transformed is None:
        print(f"做不到: 學到的模型是 {A.shape[0]} 階, 答案是 {A_t.shape[0]} 階 (或不可觀測)。")
        print("        請只看第 2 部分的不變量, 或把 state_dim 改成 2 重新訓練。")
    else:
        A_p, B_p, C_p, D_p, T = transformed
        print(f"座標轉換 x_learned = T x_true,  T =\n{T}")
        side_by_side("A", A_p, A_t)
        side_by_side("B", B_p, B_t)
        side_by_side("C", C_p, C_t)

    # ------------------------------------------------------------------
    section("4. 反推物理常數")
    consts = plant.physical_constants(cfg)
    if transformed is None:
        print("需要第 3 部分的座標轉換, 略過")
    else:
        # 資料是 PhysX 一個物理步產生的, 用 plant.physx_step 的反運算 (不是 ZOH 的矩陣對數)
        inv = plant.physx_step_inverse(transformed[0], transformed[1], cfg)
        kJ, cJ, bJ = inv["k/J"], inv["c/J"], inv["b/J"]
        Ac = np.array([[0.0, 1.0], [-kJ, -cJ]])
        Bc = np.array([[0.0], [bJ]])
        print(f"連續時間 A_c =\n{Ac}\n連續時間 B_c =\n{Bc}")
        A_ct, B_ct, _, _ = plant.continuous_abcd(cfg)
        print(f"答案     A_c =\n{A_ct}\n答案     B_c =\n{B_ct}")
        J = consts["b"] / bJ
        print(f"\n  k/J = {kJ:9.4f}   (答案 {consts['k'] / consts['J']:.4f})")
        print(f"  c/J = {cJ:9.4f}   (答案 {consts['c'] / consts['J']:.4f})")
        print(f"  b/J = {bJ:9.4f}   (答案 {consts['b'] / consts['J']:.4f})")
        print(f"  假設馬達規格 b = Kt/R = {consts['b']:.4f} N*m/V 已知:")
        print(f"    J = {J:.6f} kg*m^2 (答案 {consts['J']:.6f})")
        print(f"    k = {kJ * J:.5f} N*m/rad (答案 {consts['k']:.5f})   -> 連桿 m g d")
        print(f"    c = {cJ * J:.5f} N*m*s/rad (答案 {consts['c']:.5f})   -> 軸承 + 反電動勢阻尼")

    # ------------------------------------------------------------------
    section("5. 對照組: 直接最小平方法 (狀態 theta, omega 都量得到時的捷徑)")
    ls = None
    df = read_all("train", cfg, verbose=False) if set(cfg.target_cols) >= {"pos_motor", "vel_motor"} else None
    if df is not None:
        A_ls, B_ls, rms = least_squares_ab(df, cfg.input_cols[0])
        ls = (A_ls, B_ls)
        print(f"x[k+1] = A x[k] + B u[k] 一步預測殘差 RMS {rms:.2e}")
        side_by_side("A", A_ls, A_t, "最小平方")
        side_by_side("B", B_ls, B_t, "最小平方")
        print("\n最小平方法只要一行就解完, 但它需要「所有狀態都量得到」且模型是線性的;")
        print("NSSM 不需要知道狀態是什麼 (例如 target_cols 只放角度), 也能學非線性。")
    else:
        print("target_cols 沒有同時包含角度與角速度, 狀態沒有全部量到, 不能直接用最小平方。")
    section("6. Bode 圖")
    return ls


def bode_plot(learned, answer):
    A, B, C, D = learned
    A_t, B_t, C_t, D_t = answer
    dt = cfg.dt
    consts = plant.physical_constants(cfg)
    freqs = np.logspace(-2, np.log10(0.5 / dt * 0.98), 400)
    H_t = frequency_response(A_t, B_t, C_t, D_t, freqs, dt)
    H_l = frequency_response(A, B, C, D, freqs, dt)
    p = C_t.shape[0]
    fig, axes = plt.subplots(2, p, figsize=(6 * p, 7), squeeze=False)
    for i, name in enumerate(cfg.target_cols):
        for H, style, legend in ((H_t, "b-", "answer (PhysX step of physics model)"), (H_l, "r--", "learned NSSM")):
            axes[0, i].semilogx(freqs, 20 * np.log10(np.abs(H[:, i, 0])), style, label=legend)
            axes[1, i].semilogx(freqs, np.degrees(np.unwrap(np.angle(H[:, i, 0]))), style)
        axes[0, i].axvline(consts["fn_hz"], color="gray", ls=":")
        axes[1, i].axvline(consts["fn_hz"], color="gray", ls=":")
        axes[0, i].set_title(f"input_u -> {name}")
        axes[0, i].set_ylabel("magnitude [dB]")
        axes[1, i].set_ylabel("phase [deg]")
        axes[1, i].set_xlabel("frequency [Hz]")
        axes[0, i].grid(True, which="both")
        axes[1, i].grid(True, which="both")
    axes[0, 0].legend()
    fig.suptitle(f"{cfg.experiment} Bode: answer vs learned ({cfg.model_type}, dim {cfg.state_dim}); gray dotted = natural freq")
    save(fig, os.path.join(cfg.plot_dir, f"bode_{cfg.model_type}_dim{cfg.state_dim}.png"))


def main():
    if not os.path.exists(cfg.model_path):
        sys.exit(f"找不到模型 {os.path.abspath(cfg.model_path)}, 先跑 python3 train.py")
    print(f"實驗 {cfg.experiment}: {os.path.abspath(cfg.model_path)}")
    model = load_model(cfg)
    scaler = Scaler.load(cfg.scaler_path)

    learned, eq_info = learned_abcd(model, scaler)
    answer = plant.discrete_abcd(cfg)
    transformed = ss_tools.similarity_to(*learned, answer[0], answer[2])

    ls = None
    if cfg.detailed_report:
        ls = detailed_report(learned, answer, transformed, eq_info)
    else:
        concise_report(learned, answer, transformed, eq_info)
    bode_plot(learned, answer)

    A, B, C, D = learned
    A_t, B_t, C_t, D_t = answer
    extra = {}
    if transformed is not None:
        extra.update(A_phys=transformed[0], B_phys=transformed[1], C_phys=transformed[2])
    if ls is not None:
        extra.update(A_ls=ls[0], B_ls=ls[1])
    np.savez(cfg.matrix_path, A=A, B=B, C=C, D=D, dt=np.array(cfg.dt),
             A_true=A_t, B_true=B_t, C_true=C_t, D_true=D_t, **extra)
    print(f"矩陣已存到 {os.path.abspath(cfg.matrix_path)}")
    print("下一步: python3 validate.py")


if __name__ == "__main__":
    main()
