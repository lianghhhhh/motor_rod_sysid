"""所有馬達同時收資料: 每台送 experiment.py 裡自己的訊號, 存到 results/<experiment>/motor<n>/。

    python3 collect.py train    # 訓練集 -> motor<n>/train.csv (容器裡執行)
    python3 collect.py test     # 測試集 -> motor<n>/test.csv (不加參數會問)

Isaac 先在主機開好並按 Play (場景台數要等於 experiment.py 的 NUM_MOTORS):
    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py    # 照 NUM_MOTORS 寫 isaac_usd/motor_rod.usd
    再用 Isaac GUI 打開 motor_rod.usd 按 Play (不看畫面時可改用 run_headless.py, 見 README)
收完之後: python3 train.py
experiment.py 會複製一份到 results/<experiment>/experiment.py, 記錄這次實驗用的設定。

每台馬達的流程: 等靜止 -> 激勵 episode_len 步 + 0 V reset_len 步 -> 等靜止 -> ...
第 n 台走 /motor<n>/joint_states 與 /motor<n>/joint_command。控制迴圈掛在 /joint_states 上:
每收到一個新的模擬時戳就是一步。每台各自等靜止、各自計步, 彼此不需要同步; 一台收完 (或出錯) 不影響其他台。
每收完一回合就存檔, 可以隨時 Ctrl+C 中斷: 每台已收完的回合都在檔案裡, 收到一半的回合不存。

命令延遲: 收到 x[k] 後送出 u[k], 時戳照抄 x[k] 的。Isaac 在積分前等到時戳相同的命令才走下一步
(isaac_scripts/prestep.py), 所以 x[k+1] 一定是用 u[k] 算的 (d = 1), input_u 就等於 cmd_u。
因此每個狀態都要回一個命令, 收完的馬達也要繼續回 0 V, 否則 Isaac 會一直等。

CSV 欄位: time, episode_id, signal_type, cmd_u (送出的電壓), input_u (實際作用的電壓, 模型輸入),
          pos_motor (theta, rad), vel_motor (omega, rad/s)
"""

import math
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "motor_rod"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402

from motor_rod.analysis import measure_delay, report_delay  # noqa: E402
from motor_rod.config import DEFAULT_CONFIG, REPO_ROOT  # noqa: E402
from motor_rod.motors import extra_motor_dirs, motor_configs, name  # noqa: E402
from motor_rod.signals import build_test_schedule, build_training_schedule, render_signal  # noqa: E402

COLUMNS = ["time", "episode_id", "signal_type", "cmd_u", "input_u", "pos_motor", "vel_motor"]


def voltage_to_torque(voltage: float, cfg) -> float:
    """DC 馬達驅動器: 力矩 = (Kt/R) V。

    反電動勢與軸承摩擦 (-(B + Kt Ke/R) w) 是黏滯阻尼, 已寫進場景的關節阻尼由 PhysX 積分,
    所以這裡只乘 Kt/R。
    """
    return cfg.motor_Kt / cfg.motor_R * voltage


class Motor:
    """一台馬達的收資料狀態機。所有馬達共用一個 ROS node, 各自掛自己的 topic。"""

    estimate_min = 0.0          # 1 倍即時下的預計時間 (分鐘), main() 設定
    speed_checked = False       # Isaac 的速度只量一次 (所有馬達在同一個場景, 速度一樣)

    def __init__(self, node: Node, cfg, mode: str):
        self.node = node
        self.name = name(cfg)
        self.cfg = cfg
        if mode == "test":
            self.schedule, self.output_path = build_test_schedule(cfg), cfg.test_file
        else:
            self.schedule, self.output_path = build_training_schedule(cfg), cfg.train_file

        self.pos = self.vel = 0.0
        self.last_stamp = None
        self.stamp_msg = None       # 最近一筆狀態的時戳, 命令要帶回去
        self.connected_at = None    # Isaac 開始訂閱命令的時間 (現實時間)
        self.t0 = None
        self.stamps = []
        self.phase = "SETTLE"       # SETTLE -> EXCITE -> RESET -> SETTLE -> ...
        self.settle_t0 = None
        self.settled_count = 0
        self.episode = 0
        self.step_in_phase = 0
        self.aborted = False
        self.signal = None
        self.rows = []
        self.cmd_history = []
        self.saved_rows = 0
        self.saved_episodes = 0
        self.finished = False       # 整份排程收完
        self.done = False           # 收完或出錯, 不再控制

        node.create_subscription(JointState, f"/{self.name}/joint_states", self.on_joint_states, 10)
        self.publisher = node.create_publisher(JointState, f"/{self.name}/joint_command", 10)

    def log(self, text: str) -> None:
        print(f"[{self.name}] {text}", flush=True)

    # ------------------------------------------------------------------
    def send_voltage(self, voltage: float) -> float:
        voltage = float(np.clip(voltage, -self.cfg.max_voltage, self.cfg.max_voltage))
        msg = JointState()
        if self.stamp_msg is not None:
            msg.header.stamp = self.stamp_msg       # Isaac 用時戳認出這是回覆哪一步的命令
        msg.name = [self.cfg.joint_name]
        msg.effort = [voltage_to_torque(voltage, self.cfg)]
        self.publisher.publish(msg)
        return voltage

    def stop(self, message: str = "") -> None:
        """這台停止控制 (馬達歸零), 其他台照常。呼叫後要直接 return。"""
        if message:
            self.log(message)
        self.send_voltage(0.0)
        self.done = True

    def on_joint_states(self, msg: JointState) -> None:
        if self.cfg.joint_name not in msg.name:
            return
        self.stamp_msg = msg.header.stamp
        if self.done:               # 其他台還在收: 繼續回 0 V, Isaac 才不會等這台
            self.send_voltage(0.0)
            return
        i = msg.name.index(self.cfg.joint_name)
        self.pos, self.vel = msg.position[i], msg.velocity[i]
        if not (math.isfinite(self.pos) and math.isfinite(self.vel)):
            self.stop("錯誤: joint_states 出現 NaN, 模擬發散了。在 Isaac 按 Stop 再按 Play (無頭模式: Ctrl+C 後重跑 run_headless.py), 再重跑收集器。")
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        if self.t0 is None:
            self.t0, self.wall0 = stamp, time.monotonic()
            self.log(f"收到 /{self.name}/joint_states, 角度 {self.pos:+.3f} rad")
        if not self.check_dt(stamp):
            return
        self.check_speed(stamp)

        if self.phase == "SETTLE":
            self.cmd_history.append(self.send_voltage(0.0))
            self.wait_until_settled(stamp)
        else:
            self.control_step(stamp)

    def check_dt(self, stamp: float) -> bool:
        if len(self.stamps) >= 30:
            return True
        self.stamps.append(stamp)
        if len(self.stamps) == 30:
            measured = float(np.median(np.diff(self.stamps)))
            if abs(measured - self.cfg.dt) > 0.1 * self.cfg.dt:
                self.stop(f"錯誤: 時戳間隔是 {measured:.4f} s, config 的 dt 是 {self.cfg.dt:.4f} s。"
                          f"Isaac 的場景跟 config.py 不一致: 重跑 build_scene.py, 在 Isaac 重新開啟 motor_rod.usd。")
                return False
        return True

    def check_speed(self, stamp: float) -> None:
        """收到 2 秒 (模擬時間) 後量一次 Isaac 的速度; 比即時慢很多 (例如 GUI) 時印出實際的預計時間。"""
        if Motor.speed_checked or stamp - self.t0 < 120 * self.cfg.dt:
            return
        Motor.speed_checked = True
        ratio = (stamp - self.t0) / max(time.monotonic() - self.wall0, 1e-6)
        if ratio < 0.8:
            print(f"Isaac 的速度約 {ratio:.2f} 倍即時 (每秒 {ratio / self.cfg.dt:.0f} 步, 即時是 {1 / self.cfg.dt:.0f} 步), "
                  f"預計約 {math.ceil(Motor.estimate_min / ratio)} 分鐘", flush=True)

    def command_ready(self) -> bool:
        """Isaac 收得到命令了嗎? DDS 配對要一點時間, 配對前送的命令會不見, 所以配對後再等 0.5 s 才開始激勵。"""
        if self.connected_at is None and self.publisher.get_subscription_count() > 0:
            self.connected_at = time.monotonic()
        return self.connected_at is not None and time.monotonic() - self.connected_at > 0.5

    def wait_until_settled(self, stamp: float) -> None:
        if self.settle_t0 is None:
            self.settle_t0 = stamp
        settled = (self.command_ready() and abs(self.pos) < self.cfg.settled_pos_tol
                   and abs(self.vel) < self.cfg.settled_vel_tol)
        self.settled_count = self.settled_count + 1 if settled else 0
        if self.settled_count >= 10:
            if self.episode >= len(self.schedule):
                self.finished = True
                self.stop()
                self.report()
                return
            self.signal = render_signal(self.cfg, self.schedule[self.episode], self.cfg.episode_len)
            self.phase, self.step_in_phase, self.aborted = "EXCITE", 0, False
            self.settle_t0, self.settled_count = None, 0
        elif stamp - self.settle_t0 > self.cfg.settle_timeout:
            if self.connected_at is None:
                self.stop(f"錯誤: Isaac 沒有訂閱 /{self.name}/joint_command, 命令送不進去。重跑 build_scene.py, "
                          f"在 Isaac 重新開啟 motor_rod.usd (跳出 ScriptNode Warning 時按 Yes) 再按 Play。")
                return
            self.stop(f"錯誤: {self.cfg.settle_timeout:.0f} s 內沒有靜止 (角度 {self.pos:+.3f} rad)。"
                      f"在 Isaac 按 Stop 再按 Play (無頭模式: Ctrl+C 後重跑 run_headless.py), 再重跑 collect.py。")

    def control_step(self, stamp: float) -> None:
        cfg = self.cfg
        plan = self.schedule[self.episode]
        command = 0.0
        if self.phase == "EXCITE":
            if abs(self.pos) > cfg.abort_angle and not self.aborted:
                self.aborted = True
                self.log(f"回合 {self.episode} 擺角 {self.pos:+.2f} rad 超過 {cfg.abort_angle} rad, "
                         f"剩下的激勵改送 0 V (振幅太大?)")
            if not self.aborted:
                command = float(self.signal[self.step_in_phase])
        command = self.send_voltage(command)
        self.cmd_history.append(command)
        self.rows.append([stamp - self.t0, self.episode, plan.signal_type, command,
                          self.pos, self.vel, len(self.cmd_history) - 1])

        self.step_in_phase += 1
        if self.phase == "EXCITE" and self.step_in_phase >= cfg.episode_len:
            self.phase, self.step_in_phase = "RESET", 0
        elif self.phase == "RESET" and self.step_in_phase >= cfg.reset_len:
            self.episode += 1
            swing = max(abs(r[4]) for r in self.rows[-cfg.seq_len:])
            self.append_episode()
            self.log(f"回合 {self.episode}/{len(self.schedule)} ({plan.signal_type}), "
                     f"最大擺角 {swing:.3f} rad, 已存檔")
            self.phase = "SETTLE"
            if self.episode == 1:       # 場景是舊的話第一回合就看得出來, 不用等全部收完
                delay = measure_delay(pd.read_csv(self.output_path))
                if delay not in (None, cfg.command_delay):
                    self.stop(f"錯誤: 命令延遲是 d = {delay}, 應該是 {cfg.command_delay}。Isaac 開的是舊場景? "
                              f"重跑 build_scene.py, 在 Isaac 重新開啟 motor_rod.usd 再按 Play, 然後重收。")

    def append_episode(self) -> None:
        """把剛收完的回合附加到 CSV (第一回合時新建檔案, 蓋掉舊的)。"""
        cfg = self.cfg
        cmd = self.cmd_history
        records = []
        for t, ep, kind, command, pos, vel, k in self.rows[self.saved_rows:]:
            src = k - (cfg.command_delay - 1)       # d = 1: 這一列的命令就是積分出下一列的電壓
            records.append([t, ep, kind, command, cmd[src] if src >= 0 else 0.0, pos, vel])
        first = self.saved_episodes == 0
        if first:
            os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        pd.DataFrame(records, columns=COLUMNS).to_csv(
            self.output_path, mode="w" if first else "a", header=first, index=False)
        self.saved_rows = len(self.rows)
        self.saved_episodes += 1

    def report(self) -> None:
        """檢查這台已存的資料 (收完或中斷時呼叫)。"""
        cfg = self.cfg
        print("")
        if self.saved_episodes == 0:
            self.log("還沒有收完任何一回合, 沒有存檔。")
            return
        df = pd.read_csv(self.output_path)
        state = "收完" if self.finished else f"中斷, 已存 {self.saved_episodes}/{len(self.schedule)} 回合"
        self.log(f"{state}: {len(df)} 列 -> {os.path.abspath(self.output_path)}")
        dts = np.concatenate([np.diff(g["time"].to_numpy()) for _, g in df.groupby("episode_id")])
        gaps = int((dts > 1.5 * cfg.dt).sum())
        print(f"  漏掉的步數: {gaps}" + ("  (警告: 電腦太忙或 Isaac 跑太快, 建議重收)" if gaps else ""))
        print(f"  最大擺角: {df['pos_motor'].abs().max():.3f} rad")
        report_delay(df, cfg)


def main() -> None:
    argv = sys.argv[1:]
    mode = next((a for a in argv if a in ("train", "test")), None)
    if mode is None:
        mode = "test" if input("要收哪一份資料? 1 訓練集 / 2 測試集 [1/2]: ").strip() == "2" else "train"
    cfgs = motor_configs()

    rclpy.init()
    node = Node("motor_rod_collector")
    motors = []
    try:
        motors = [Motor(node, cfg, mode) for cfg in cfgs]
        what = "測試集" if mode == "test" else "訓練集"
        print(f"\n實驗 {DEFAULT_CONFIG.experiment}: " + (f"{len(motors)} 台馬達同時收{what}" if len(motors) > 1 else f"收{what}"))
        for m in motors:
            kinds = {}
            for p in m.schedule:
                kinds[p.signal_type] = kinds.get(p.signal_type, 0) + 1
            print(f"  {m.name}: {len(m.schedule)} 回合, 振幅 {m.cfg.amplitude} V, 訊號 "
                  + ", ".join(f"{k} x{v}" for k, v in kinds.items()))
            print(f"          -> {os.path.abspath(m.output_path)}"
                  + ("  (已存在, 收完第一回合時覆蓋)" if os.path.exists(m.output_path) else ""))
        extra = extra_motor_dirs(cfgs)
        if extra:
            print(f"注意: {os.path.relpath(DEFAULT_CONFIG.experiment_dir)}/ 裡還有 {', '.join(extra)} 的舊資料, "
                  f"不在這次的 experiment.py 裡, 但訓練、驗證時一樣會用到 (不要的話把資料夾刪掉)")
        os.makedirs(DEFAULT_CONFIG.experiment_dir, exist_ok=True)
        shutil.copyfile(os.path.join(REPO_ROOT, "experiment.py"), os.path.join(DEFAULT_CONFIG.experiment_dir, "experiment.py"))
        longest = max(len(m.schedule) for m in motors)
        Motor.estimate_min = longest * (DEFAULT_CONFIG.seq_len * DEFAULT_CONFIG.dt + 3) / 60
        print(f"預計約 {math.ceil(Motor.estimate_min)} 分鐘 (最多回合的那台, Isaac 1 倍即時的話)")
        print("每收完一回合就存檔, 想提早結束可以按 Ctrl+C (收到一半的那回合不存)")
        topics = "/motor1/joint_states" + (f" ~ /motor{len(motors)}/joint_states" if len(motors) > 1 else "")
        print(f"等待 {topics} ... (ROS_DOMAIN_ID 要跟 Isaac 一致)")

        def warn_missing():
            missing = [f"/{m.name}/joint_states" for m in motors if m.t0 is None and not m.done]
            if not missing:
                return
            if all(m.t0 is None for m in motors):
                hint = ("Isaac 有開場景並按 Play 嗎? 開場景時 ScriptNode Warning 有按 Yes 嗎? "
                        "兩邊的 ROS_DOMAIN_ID 一樣嗎?")
            else:
                hint = ("Isaac 場景的台數比 experiment.py 的 NUM_MOTORS 少: 改過 NUM_MOTORS 之後要重跑 "
                        "build_scene.py, 在 Isaac 重新開啟 motor_rod.usd 再按 Play")
            print(f"  還沒收到: {', '.join(missing)} ({hint})", flush=True)

        node.create_timer(10.0, warn_missing)
        while rclpy.ok() and not all(m.done for m in motors):
            rclpy.spin_once(node, timeout_sec=0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for m in motors:
            if not m.finished:      # Ctrl+C 或出錯: 馬達歸零, 檢查已存的回合 (收完的台已經印過了)
                try:
                    m.send_voltage(0.0)
                except Exception:
                    pass
                m.report()
        saved = [m for m in motors if m.saved_episodes > 0]
        if saved:
            print(f"\n下一步: {'python3 collect.py test' if mode == 'train' else 'python3 train.py'}")
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
