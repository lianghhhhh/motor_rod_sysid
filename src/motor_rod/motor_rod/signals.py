"""激勵訊號產生、檢查、預覽與回合排程 (訊號參數與自訂訊號在專案根目錄的 my_signals.py)。

內建產生器移植自 Dynamics-model/data_generate.py (PRBS, CHIRP, MULTISINE, RAMPS, NOISE),
排程沿用 isaac_motor_control (各種訊號交錯排列)。每個產生器產生 -1 ~ 1 的波形,
render_signal() 再乘上振幅並淡入。

教學重點: 系統辨識的資料要「激發」系統的所有模態。
  - PRBS (方波): 頻譜寬, 最常用; 維持步數決定主要頻率
  - CHIRP (掃頻): 由低到高掃過共振頻率, 頻率響應看得最清楚
  - MULTISINE: 多個正弦相加, 能量集中在指定頻段
  - RAMPS: 慢速斜坡與保持, 主要提供靜態增益 (DC) 的資訊
  - NOISE: 白雜訊, 頻譜最寬但振幅分布難控制
"""

import math
import os
from typing import List, NamedTuple, Optional, Tuple

import numpy as np
from scipy.signal import chirp

from .config import ExperimentConfig
from .user_config import BUILTIN_NAMES


class EpisodePlan(NamedTuple):
    signal_type: str
    seed: int                   # 每回合自己的亂數種子 -> 可重現
    param_range: Optional[Tuple[float, float]] = None


def generate_prbs(length, rng, min_hold, max_hold):
    """正負交替的方波, 每個準位維持 [min_hold, max_hold] 步 (同 data_generate.generate_prbs)。"""
    u = np.zeros(length)
    value = 1.0 if rng.random() < 0.5 else -1.0
    index = 0
    while index < length:
        hold = int(rng.integers(max(1, int(min_hold)), max(int(min_hold), int(max_hold)) + 1))
        u[index:index + hold] = value
        value = -value
        index += hold
    return u


def generate_chirp(length, dt, rng, f_start, f_end):
    """線性掃頻 (同 data_generate.generate_chirp), 隨機決定往上或往下掃。"""
    t = np.arange(length) * dt
    if rng.random() < 0.5:
        f_start, f_end = f_end, f_start
    return chirp(t, f0=f_start, t1=t[-1], f1=f_end, method="linear")


def generate_multisine(length, dt, rng, f_low, f_high, tones=10):
    """在 [f_low, f_high] 均勻取 tones 個頻率, 隨機相位相加 (同 data_generate.generate_multisine)。"""
    t = np.arange(length) * dt
    freqs = np.linspace(f_low, f_high, tones)
    phases = rng.random(tones) * 2 * np.pi
    u = np.sin(2 * np.pi * t[:, None] * freqs + phases).sum(axis=1)
    return u / np.max(np.abs(u))


def generate_ramps(length, dt, rng, f_low, f_high):
    """斜坡上 -> 保持 -> 斜坡下 -> 保持 -> 回零, 一段一段接 (同 data_generate.generate_ramps)。

    每段的長度由 [f_low, f_high] 抽一個頻率決定, 準位隨機。
    """
    u = np.zeros(length)
    index, last = 0, 0.0
    while index < length:
        seg = max(2, int(1.0 / (2.0 * rng.uniform(f_low, f_high)) / dt))
        target = rng.uniform(0.3, 1.0) * (1 if rng.random() < 0.5 else -1)
        ramp = np.linspace(last, target, seg)
        hold = np.full(seg, target)
        piece = np.concatenate([ramp, hold])
        u[index:index + len(piece)] = piece[:length - index]
        index += len(piece)
        last = target
    return u


def generate_noise(length, rng):
    """白雜訊, 截在 3 倍標準差後正規化 (同 data_generate.generate_noise)。"""
    u = np.clip(rng.standard_normal(length), -3, 3)
    return u / 3.0


def fade_weight(index: int, steps: int) -> float:
    """升餘弦淡入權重: index 0 時為 0, index >= steps 時為 1。steps = 0 關閉。"""
    if steps <= 0 or index >= steps:
        return 1.0
    if index <= 0:
        return 0.0
    return 0.5 * (1.0 - math.cos(math.pi * index / steps))


def render_signal(cfg: ExperimentConfig, plan: EpisodePlan, length: int) -> np.ndarray:
    """產生一回合的電壓序列 (V)。自訂訊號回傳不合規定時丟 ValueError。"""
    rng = np.random.default_rng(plan.seed)
    kind = plan.signal_type
    if kind in cfg.custom_signals:
        t = np.arange(length) * cfg.dt
        shape = np.asarray(cfg.custom_signals[kind](t, rng), dtype=float)
        if shape.shape != t.shape:
            raise ValueError(f"自訂訊號 {kind} 回傳的形狀是 {shape.shape}, 應該跟 t 一樣是 {t.shape}")
        if not np.all(np.isfinite(shape)):
            raise ValueError(f"自訂訊號 {kind} 回傳了 NaN 或 inf")
        if np.max(np.abs(shape)) > 1.0 + 1e-9:
            raise ValueError(f"自訂訊號 {kind} 的值超過 ±1 (最大 {np.max(np.abs(shape)):.2f}), "
                             f"請除以最大值正規化; 電壓大小用 experiment.py 的 AMPLITUDE 調")
    else:
        low, high = plan.param_range
        if kind == "PRBS":
            shape = generate_prbs(length, rng, low, high)
        elif kind == "CHIRP":
            shape = generate_chirp(length, cfg.dt, rng, low, high)
        elif kind == "MULTISINE":
            shape = generate_multisine(length, cfg.dt, rng, low, high)
        elif kind == "RAMPS":
            shape = generate_ramps(length, cfg.dt, rng, low, high)
        else:
            shape = generate_noise(length, rng)
    fade = np.array([fade_weight(i, cfg.fade_in_steps) for i in range(length)])
    return cfg.amplitude * shape * fade


def check_signal_config(cfg: ExperimentConfig) -> None:
    """檢查一台馬達的訊號設定 (名稱、回合數在讀 experiment.py 時已檢查過), 有錯就丟 ValueError。"""
    if not 0 < cfg.amplitude <= cfg.max_voltage:
        raise ValueError(f"amplitude = {cfg.amplitude} V, 要在 0 ~ {cfg.max_voltage} V 之間 (驅動器上限)")
    for name in cfg.custom_signals:
        if name in BUILTIN_NAMES:
            raise ValueError(f"自訂訊號不能叫 {name} (跟內建訊號同名), 請換個名字")
    for label, items in (("train", cfg.train_signals), ("test", cfg.test_signals)):
        if not items:
            raise ValueError(f"{label} 是空的, 至少要有一種訊號")
        for name, count in items:
            if name not in BUILTIN_NAMES and name not in cfg.custom_signals:
                raise ValueError(f"{label} 裡的 {name!r} 不是內建訊號 {BUILTIN_NAMES}, 也不在 CUSTOM 裡")
            if not isinstance(count, int) or count < 1:
                raise ValueError(f"{label} 裡 {name} 的回合數要是正整數, 收到 {count!r}")
    for plan in build_training_schedule(cfg) + build_test_schedule(cfg):
        try:
            render_signal(cfg, plan, cfg.episode_len)
        except ValueError:
            raise
        except Exception as e:      # 自訂訊號的函式自己出錯
            raise ValueError(f"訊號 {plan.signal_type} 產生時出錯: {type(e).__name__}: {e}") from e


def _plan(cfg: ExperimentConfig, name: str, seed: int) -> EpisodePlan:
    return EpisodePlan(name, seed, None if name in cfg.custom_signals else tuple(cfg.builtin_signals[name]))


def build_training_schedule(cfg: ExperimentConfig) -> List[EpisodePlan]:
    """依 train 的回合數, 把各種訊號交錯排列成要錄的順序。種子含 cfg.motor: 每台馬達的波形都不一樣。"""
    counts = {}
    for name, count in cfg.train_signals:
        counts[name] = counts.get(name, 0) + count
    per_type = {name: [_plan(cfg, name, cfg.seed * 10007 + cfg.motor * 1000003 + hash_name(name) * 101 + i)
                     for i in range(n)]
                for name, n in counts.items()}
    schedule = []
    for i in range(max(counts.values())):
        for name in counts:
            if i < counts[name]:
                schedule.append(per_type[name][i])
    return schedule


def build_test_schedule(cfg: ExperimentConfig) -> List[EpisodePlan]:
    """依 test 排測試回合, 種子跟訓練不同; 也含 cfg.motor, 每台的測試波形都不一樣 (合起來就是更大的測試集)。

    同一台 (例如 motor1) 的測試設定一樣時, 不同實驗的測試波形完全一樣, 可以拿來比較。
    """
    names = [name for name, count in cfg.test_signals for _ in range(count)]
    return [_plan(cfg, name, cfg.seed * 7919 + 500000 + cfg.motor * 1000003 + i) for i, name in enumerate(names)]


def hash_name(name: str) -> int:
    """跨執行穩定的小整數 (Python 內建 hash 對字串每次執行都不同)。"""
    return sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 9973


def preview(cfg: ExperimentConfig) -> None:
    """一台馬達的預覽 (motors.preview_all 呼叫): 畫出每種訊號第一個回合的波形與頻譜。設定要先檢查過。"""
    from . import plant
    from .plots import plt, save

    train, test = build_training_schedule(cfg), build_test_schedule(cfg)
    print(f"振幅 {cfg.amplitude} V, 資料存到 {os.path.relpath(cfg.motor_dir)}/")
    print(f"訓練集 {len(train)} 回合 (約 {len(train) * (cfg.seq_len * cfg.dt + 3) / 60:.0f} 分鐘): "
          + ", ".join(f"{n} x{c}" for n, c in cfg.train_signals))
    print(f"測試集 {len(test)} 回合: " + ", ".join(f"{n} x{c}" for n, c in cfg.test_signals))

    firsts = {}
    for p in train + test:
        firsts.setdefault(p.signal_type, p)
    fn = plant.physical_constants(cfg)["fn_hz"]
    t = np.arange(cfg.episode_len) * cfg.dt
    freqs = np.fft.rfftfreq(cfg.episode_len, cfg.dt)
    band = (freqs > 0.5 * fn) & (freqs < 2 * fn)

    def near_resonance(power):
        return power[band].sum() / max(power[1:].sum(), 1e-12)

    fig, axes = plt.subplots(len(firsts), 2, figsize=(13, 2.2 * len(firsts)), squeeze=False)
    for row, (name, plan) in enumerate(firsts.items()):
        u = render_signal(cfg, plan, cfg.episode_len)
        power = np.abs(np.fft.rfft(u)) ** 2
        near = near_resonance(power)
        print(f"  {name:<12} 最大 {np.max(np.abs(u)):.2f} V, 共振頻率附近 (0.5 ~ 2 倍) 的能量 {near * 100:4.0f}%"
              + ("  (偏少)" if near < 0.2 else ""))
        axes[row, 0].plot(t, u)
        axes[row, 0].set_ylabel(f"{name}\n[V]")
        axes[row, 1].semilogy(freqs[1:], power[1:])
        axes[row, 1].axvline(fn, color="r", ls="--")
        axes[row, 1].set_xlim(0, 6)
        for ax in axes[row]:
            ax.grid(True)
    axes[-1, 0].set_xlabel("time [s]")
    axes[-1, 1].set_xlabel("frequency [Hz]  (red: natural frequency)")
    fig.suptitle(f"{cfg.experiment} motor{cfg.motor}: first episode of each signal")
    save(fig, os.path.join(cfg.plot_dir, f"signals_preview_motor{cfg.motor}.png"))

    total = sum(np.abs(np.fft.rfft(render_signal(cfg, p, cfg.episode_len))) ** 2 for p in train)
    overall = near_resonance(total)
    print(f"整個訓練集在共振頻率附近的能量: {overall * 100:.0f}%", end="")
    if overall < 0.2:
        print("  -> 太少, 學到的極點 (自然頻率、阻尼比) 可能不準; 加一些涵蓋共振頻率的訊號")
    else:
        print("  -> 足夠 (個別訊號偏少沒關係, 看整體)")
