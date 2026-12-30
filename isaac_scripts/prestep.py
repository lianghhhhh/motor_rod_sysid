# pre-step 接法: 每個物理步「積分之前」等 ROS 的命令, 收到才寫入力矩、才積分。
#
# 這個檔案不是直接執行的: scene.py 把內容放進場景的 Script Node (/World/PreStepGraph/prestep),
# 前面加一行 PARAMS = {...}。所以改了這裡要重跑 build_scene.py, 在 Isaac 重新開啟 USD。
# pre-step 回呼沒有對應的 Action Graph 節點, 只能用程式註冊 (subscribe_physics_on_step_events)。
#
#   pre-step 回呼: 等到 stamp = x[k] 的命令 u[k], 寫入力矩
#   PhysX 積分:    由 x[k], u[k] 得到 x[k+1]
#   OnPhysicsStep: 發布 x[k+1] (stamp = 模擬時間, 見 scene.py 的 ActionGraph)
#   collect.py:    收到 x[k+1], 回 u[k+1], stamp 照抄
#
# 所以 x[k+1] 一定是用 u[k] 算的 (命令延遲 d = 1), 跟電腦快慢、ROS 來回多久無關。
#
# 保護機制 (每台馬達各自判斷):
#   1. 還沒收過命令: 力矩 0, 不等, 模擬照常跑
#   2. 每步最多等 timeout 秒, 沒等到這一步力矩給 0
#   3. 連續 max_missed 步沒等到 (collect.py 結束或斷線): 不再等, 再收到命令時重新開始等
import os
import time

import carb
import numpy as np
import omni.physx
import omni.timeline
import rclpy
from isaacsim.core.simulation_manager import SimulationManager, _simulation_manager
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import JointState


class PreStepMotor:
    """一台馬達: 最新的命令、力矩怎麼寫進 PhysX、現在要不要等。"""

    def __init__(self, node, sim_view, root, name):
        self.name = name
        self.view = sim_view.create_articulation_view(root)
        self.dof = self.view.shared_metatype.dof_names.index(PARAMS["joint_name"])
        self.forces = np.zeros((1, self.view.max_dofs), dtype=np.float32)
        self.index = np.zeros(1, dtype=np.int32)
        self.cmd_k, self.cmd_torque = None, 0.0
        self.waiting = False
        self.missed = self.missed_total = 0
        # queue 1: 只留最新的命令, 舊的直接蓋掉, 不會排隊
        self.sub = node.create_subscription(JointState, f"/{name}/joint_command", self.on_command, 1)

    def on_command(self, msg):
        if PARAMS["joint_name"] not in msg.name:
            return
        self.cmd_torque = float(msg.effort[msg.name.index(PARAMS["joint_name"])])
        self.cmd_k = round((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9) * PARAMS["hz"])
        if not self.waiting:
            self.waiting, self.missed = True, 0

    def apply(self, k):
        torque = 0.0
        if self.cmd_k == k:
            torque = self.cmd_torque
            if self.missed:     # 斷了又恢復才警告; 一直沒恢復是收集器正常結束
                self.missed_total += self.missed
                carb.log_warn(f"[prestep] {self.name}: 第 {k - self.missed} ~ {k - 1} 步沒等到命令, 力矩給 0 "
                              f"(這時正在收資料的話要重收)")
                self.missed = 0
        elif self.waiting:
            self.missed += 1
            if self.missed >= PARAMS["max_missed"]:
                self.waiting, self.missed = False, 0
                print(f"[prestep] {self.name}: 連續 {PARAMS['max_missed']} 步沒有命令, 不再等 (collect.py 結束了)", flush=True)
        self.forces[0, self.dof] = torque
        self.view.set_dof_actuation_forces(self.forces, self.index)


class PreStepLoop:
    """按 Play 後第一次 On Playback Tick 建立, 按 Stop 時關掉。"""

    def __init__(self, sim_view):
        self.clock = _simulation_manager.acquire_simulation_manager_interface()
        self.steps, self.wait_time = 0, 0.0
        # 自己的 context, 不影響 Isaac 其他的 rclpy。環境變數 ROS_DOMAIN_ID 優先, 跟 ROS2Context 節點一致
        self.context = rclpy.Context()
        rclpy.init(context=self.context,
                   domain_id=None if os.environ.get("ROS_DOMAIN_ID") else PARAMS["domain_id"])
        self.node = rclpy.create_node("motor_rod_prestep", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.motors = [PreStepMotor(self.node, sim_view, root, name) for root, name in PARAMS["motors"]]
        self.stop_sub = omni.timeline.get_timeline_interface().get_timeline_event_stream().create_subscription_to_pop_by_type(
            int(omni.timeline.TimelineEventType.STOP), lambda _event: self.close())
        # True = 積分之前呼叫
        self.step_sub = omni.physx.get_physx_interface().subscribe_physics_on_step_events(self.on_step, True, 0)
        print(f"[prestep] 已註冊: {len(self.motors)} 台馬達, 積分前等命令", flush=True)

    def on_step(self, _dt):
        # 跟 /joint_states 的 stamp 同一個時鐘 (IsaacReadSimulationTime, 按 Stop 不歸零)
        k = round(self.clock.get_simulation_time_monotonic() * PARAMS["hz"])
        for _ in self.motors:
            self.executor.spin_once(timeout_sec=0)
        t0 = time.monotonic()
        while any(m.waiting and m.cmd_k != k for m in self.motors):
            left = PARAMS["timeout"] - (time.monotonic() - t0)
            if left <= 0:
                break
            self.executor.spin_once(timeout_sec=left)
        if any(m.waiting for m in self.motors):
            self.steps += 1
            self.wait_time += time.monotonic() - t0
        for m in self.motors:
            m.apply(k)

    def close(self):
        if self.step_sub is None:
            return
        self.step_sub = self.stop_sub = None
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown(context=self.context)
        if self.steps:
            print(f"[prestep] 結束: {self.steps} 步, 每步平均等 {self.wait_time / self.steps * 1000:.2f} ms, 沒等到: "
                  + ", ".join(f"{m.name} {m.missed_total} 步" for m in self.motors), flush=True)


def setup(db):
    db.per_instance_state.loop = None


def compute(db):
    loop = db.per_instance_state.loop
    if loop is None or loop.step_sub is None:
        sim_view = SimulationManager.get_physics_sim_view()
        if sim_view is not None:
            db.per_instance_state.loop = PreStepLoop(sim_view)


def cleanup(db):
    if db.per_instance_state.loop is not None:
        db.per_instance_state.loop.close()
