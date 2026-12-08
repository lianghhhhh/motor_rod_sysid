"""收資料 node: 送電壓激勵給 Isaac 裡的馬達, 記錄連桿的反應, 存成 CSV。

    ros2 run motor_rod data_collector train    # 訓練集
    ros2 run motor_rod data_collector test     # 測試集 (不加參數會問)

流程: 等機構靜止 -> 每回合 episode_len 步激勵 + reset_len 步 0 V -> 再等靜止 -> ... -> 存 CSV。
控制迴圈掛在 /joint_states 上: 每收到一個新的模擬時戳就是一步。

命令延遲: 第 k 步送出的命令要到下一個 frame 才被 Isaac 收到, 所以第 k 列「實際作用的電壓」
input_u = cmd_u[k - command_delay_steps]。模型用 input_u 當輸入。

CSV 欄位: time, episode_id, signal_type, cmd_u (送出的電壓), input_u (實際作用的電壓, 模型輸入),
          pos_motor (theta, rad), vel_motor (omega, rad/s)
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .analysis import report_delay
from .config import DEFAULT_CONFIG
from .signals import build_test_schedule, build_training_schedule, check_signal_config, render_signal

COLUMNS = ["time", "episode_id", "signal_type", "cmd_u", "input_u", "pos_motor", "vel_motor"]


def voltage_to_torque(voltage: float, cfg) -> float:
    """DC 馬達驅動器: 力矩 = (Kt/R) V。

    反電動勢與軸承摩擦 (-(B + Kt Ke/R) w) 是黏滯阻尼, 已寫進場景的關節阻尼由 PhysX 積分,
    所以這裡只乘 Kt/R。
    """
    return cfg.motor_Kt / cfg.motor_R * voltage


class DataCollectorNode(Node):
    def __init__(self, cfg=DEFAULT_CONFIG, mode: str = "train"):
        super().__init__("motor_rod_data_collector")
        self.cfg = cfg
        try:
            check_signal_config(cfg)    # my_signals.py 有錯就在送出任何電壓前停下
        except ValueError as e:
            print(f"\nmy_signals.py 設定有錯: {e}\n(先用 python3 my_signals.py 預覽、檢查)")
            raise SystemExit
        if mode == "test":
            self.schedule, self.output_path = build_test_schedule(cfg), cfg.test_file
        else:
            self.schedule, self.output_path = build_training_schedule(cfg), cfg.data_file

        self.pos = self.vel = 0.0
        self.last_stamp = None
        self.t0 = None
        self.stamps = []            # 前 30 步的時戳, 用來確認 dt
        self.phase = "SETTLE"       # SETTLE -> EXCITE -> RESET -> SETTLE -> ...
        self.settle_t0 = None
        self.settled_count = 0
        self.episode = 0
        self.step_in_phase = 0
        self.aborted = False
        self.signal = None
        self.rows = []
        self.cmd_history = []       # 每一步送出的命令, 存檔時用來算 input_u

        self.create_subscription(JointState, "/joint_states", self.on_joint_states, 10)
        self.publisher = self.create_publisher(JointState, "/joint_command", 10)

        minutes = len(self.schedule) * (cfg.seq_len * cfg.dt + 3) / 60     # +3 s: 每回合等靜止
        kinds = {}
        for p in self.schedule:
            kinds[p.signal_type] = kinds.get(p.signal_type, 0) + 1
        print(f"\n實驗 {cfg.experiment}, {'測試集' if mode == 'test' else '訓練集'} {len(self.schedule)} 回合, "
              f"振幅 {cfg.amplitude} V, 訊號: " + ", ".join(f"{k} x{v}" for k, v in kinds.items()))
        print(f"預計約 {minutes:.0f} 分鐘, 輸出: {os.path.abspath(self.output_path)}")
        print("等待 /joint_states ... (Isaac 要在跑: 無頭模式看到 [run_headless] Play.; ROS_DOMAIN_ID 要一致)")

    # ------------------------------------------------------------------
    def send_voltage(self, voltage: float) -> float:
        voltage = float(np.clip(voltage, -self.cfg.max_voltage, self.cfg.max_voltage))
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = [self.cfg.joint_name]
        msg.effort = [voltage_to_torque(voltage, self.cfg)]
        self.publisher.publish(msg)
        return voltage

    def stop(self, message: str = "") -> None:
        if message:
            print(message)
        self.send_voltage(0.0)
        raise SystemExit

    def on_joint_states(self, msg: JointState) -> None:
        if self.cfg.joint_name not in msg.name:
            return
        i = msg.name.index(self.cfg.joint_name)
        self.pos, self.vel = msg.position[i], msg.velocity[i]
        if not (math.isfinite(self.pos) and math.isfinite(self.vel)):
            self.stop("\n錯誤: /joint_states 出現 NaN, 模擬發散了。重開 Isaac (無頭模式: Ctrl+C 後重跑 run_headless.py) 再重跑收集器。")
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp == self.last_stamp:    # 同一個物理狀態重複發送, 不算一步
            return
        self.last_stamp = stamp
        if self.t0 is None:
            self.t0 = stamp
            print(f"收到 /joint_states, 角度 {self.pos:+.3f} rad")
        self.check_dt(stamp)

        if self.phase == "SETTLE":
            self.cmd_history.append(self.send_voltage(0.0))
            self.wait_until_settled(stamp)
        else:
            self.control_step(stamp)

    def check_dt(self, stamp: float) -> None:
        """前 30 步確認 Isaac 的取樣週期就是 cfg.dt, 不對就停下來 (不會存到錯的資料)。"""
        if len(self.stamps) >= 30:
            return
        self.stamps.append(stamp)
        if len(self.stamps) == 30:
            measured = float(np.median(np.diff(self.stamps)))
            if abs(measured - self.cfg.dt) > 0.1 * self.cfg.dt:
                self.stop(f"\n錯誤: /joint_states 的時戳間隔是 {measured:.4f} s, config 的 dt 是 "
                          f"{self.cfg.dt:.4f} s。請用 isaac_scripts/build_scene.py 重新產生場景。")

    def wait_until_settled(self, stamp: float) -> None:
        if self.settle_t0 is None:
            self.settle_t0 = stamp
        settled = abs(self.pos) < self.cfg.settled_pos_tol and abs(self.vel) < self.cfg.settled_vel_tol
        # 連續 10 步都靜止才算數, 避免剛好擺過零點
        self.settled_count = self.settled_count + 1 if settled else 0
        if self.settled_count >= 10:
            if self.episode >= len(self.schedule):
                self.save()
                self.stop()
            self.signal = render_signal(self.cfg, self.schedule[self.episode], self.cfg.episode_len)
            self.phase, self.step_in_phase, self.aborted = "EXCITE", 0, False
            self.settle_t0, self.settled_count = None, 0
        elif stamp - self.settle_t0 > self.cfg.settle_timeout:
            self.stop(f"\n錯誤: {self.cfg.settle_timeout:.0f} s 內沒有靜止 (角度 {self.pos:+.3f} rad)。"
                      f"檢查場景的關節阻尼 (重跑 build_scene.py)。")

    def control_step(self, stamp: float) -> None:
        cfg = self.cfg
        plan = self.schedule[self.episode]
        command = 0.0
        if self.phase == "EXCITE":
            if abs(self.pos) > cfg.abort_angle and not self.aborted:
                self.aborted = True
                print(f"\n  回合 {self.episode} 擺角 {self.pos:+.2f} rad 超過 {cfg.abort_angle} rad, "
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
            print(f"  回合 {self.episode}/{len(self.schedule)} ({plan.signal_type}), 最大擺角 {swing:.3f} rad")
            self.phase = "SETTLE"

    def save(self) -> None:
        cfg = self.cfg
        cmd = self.cmd_history
        records = []
        for t, ep, kind, command, pos, vel, k in self.rows:
            src = k - cfg.command_delay_steps
            records.append([t, ep, kind, command, cmd[src] if src >= 0 else 0.0, pos, vel])
        df = pd.DataFrame(records, columns=COLUMNS)
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        df.to_csv(self.output_path, index=False)

        print(f"\n已存 {len(df)} 列到 {os.path.abspath(self.output_path)}")
        # 回合內少一格時戳 = 漏了一筆 /joint_states, 那裡的 input_u 會對不齊
        dts = np.concatenate([np.diff(g["time"].to_numpy()) for _, g in df.groupby("episode_id")])
        gaps = int((dts > 1.5 * cfg.dt).sum())
        print(f"  漏掉的步數: {gaps}" + ("  (警告: 電腦太忙或 Isaac 跑太快, 建議重收)" if gaps else ""))
        print(f"  最大擺角: {df['pos_motor'].abs().max():.3f} rad")
        report_delay(df, cfg)


def main(args=None) -> None:
    argv = sys.argv[1:] if args is None else args
    mode = next((a for a in argv if a in ("train", "test")), None)
    if mode is None:
        mode = "test" if input("要收哪一份資料? 1 訓練集 / 2 測試集 [1/2]: ").strip() == "2" else "train"

    rclpy.init()
    node = None
    try:
        node = DataCollectorNode(DEFAULT_CONFIG, mode)
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
