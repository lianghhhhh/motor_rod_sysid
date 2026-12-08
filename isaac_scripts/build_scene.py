"""產生 Isaac Sim 場景: 馬達 + 連桿 (單擺), 附 ROS 2 Action Graph。

    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py            # 寫到 isaac_usd/motor_rod.usd
    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py out.usd    # 指定輸出位置

所有數字 (質量、尺寸、馬達常數、物理頻率) 都從 src/motor_rod/motor_rod/config.py 讀,
慣量用 plant.mass_properties() 算, 所以場景和「正確答案」用的是同一組參數。
改了 config.py 的機構或馬達參數之後要重跑這支, 再在 Isaac 裡重新開啟 USD。

場景內容
--------
/World/MotorRig/base          定子 (固定在世界上), 帶 ArticulationRootAPI
/World/MotorRig/rotor         轉動部分 = 轉子圓柱 + 連桿, 質量與慣量明確指定 (不靠碰撞體推算)
/World/MotorRig/base/motor    旋轉關節, 軸 = 世界 X 軸
/World/ActionGraph            OnPlaybackTick 驅動:
                                /joint_command (JointState.effort) -> 關節力矩
                                關節狀態 -> /joint_states (時戳 = 模擬時間)

物理設定 (理由見 README 第 9 節「技術備註」)
  - 物理 physics_hz (1200 Hz), timeCodesPerSecond = graph_hz (60)
  - 重力明確寫 9.81 m/s^2 往 -Z
  - 關節驅動: stiffness 0, damping = B + Kt Ke / R (反電動勢阻尼), 單位換成 N*m*s/deg
  - 連桿本身的 linear/angular damping 設 0 (PhysX 預設 0.05 會多出一個不在答案裡的阻尼)
  - 沒有碰撞體: 機構不會碰到任何東西, 也避免轉子和定子互相碰撞
"""

import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src", "motor_rod"))

from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.plant import mass_properties, physical_constants  # noqa: E402

out_path = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(REPO, "isaac_usd", "motor_rod.usd")

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.graph.core as og  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
enable_extension("isaacsim.core.nodes")
app.update()

ctx = omni.usd.get_context()
ctx.new_stage()
app.update()
stage = ctx.get_stage()

UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
stage.SetTimeCodesPerSecond(cfg.graph_hz)
stage.SetStartTimeCode(0)
stage.SetEndTimeCode(1e9)        # 時間軸不要在幾秒後停下來

world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())

# ----------------------------------------------------------------------
# 物理場景
# ----------------------------------------------------------------------
scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
scene.CreateGravityMagnitudeAttr(cfg.gravity)
physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
physx_scene.CreateTimeStepsPerSecondAttr(cfg.physics_hz)
physx_scene.CreateEnableCCDAttr(False)

# ----------------------------------------------------------------------
# 燈光與地板 (只有外觀)
# ----------------------------------------------------------------------
dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
dome.CreateIntensityAttr(800.0)
sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
sun.CreateIntensityAttr(2500.0)
UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 20.0, 0.0))

floor = UsdGeom.Cube.Define(stage, "/World/Floor")
floor.CreateSizeAttr(1.0)
floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.005))
floor.AddScaleOp().Set(Gf.Vec3f(3.0, 3.0, 0.01))
floor.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.55, 0.55)])


def box(path, size, translate, color):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*translate))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return cube


# ----------------------------------------------------------------------
# 機構
# ----------------------------------------------------------------------
h = cfg.pivot_height
props = mass_properties(cfg)
consts = physical_constants(cfg)

UsdGeom.Xform.Define(stage, "/World/MotorRig")

# 定子: 馬達外殼 + 支架, 固定在世界上。轉軸沿 X, 外殼在轉子的 -X 側。
base = UsdGeom.Xform.Define(stage, "/World/MotorRig/base")
base.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, h))
base_prim = base.GetPrim()
UsdPhysics.RigidBodyAPI.Apply(base_prim)
UsdPhysics.MassAPI.Apply(base_prim).CreateMassAttr(2.0)
UsdPhysics.ArticulationRootAPI.Apply(base_prim)
art_api = PhysxSchema.PhysxArticulationAPI.Apply(base_prim)
art_api.CreateEnabledSelfCollisionsAttr(False)
housing_len = 0.08
housing = UsdGeom.Cylinder.Define(stage, "/World/MotorRig/base/housing")
housing.CreateAxisAttr("X")
housing.CreateRadiusAttr(cfg.rotor_radius * 1.3)
housing.CreateHeightAttr(housing_len)
housing.AddTranslateOp().Set(Gf.Vec3d(-(cfg.rotor_length + housing_len) / 2 - 0.005, 0.0, 0.0))
housing.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.15, 0.18)])
box("/World/MotorRig/base/stand",
    (0.06, 0.12, h), (-(cfg.rotor_length + housing_len) / 2 - 0.005, 0.0, -h / 2), (0.3, 0.3, 0.35))

fix = UsdPhysics.FixedJoint.Define(stage, "/World/MotorRig/base/anchor")
fix.CreateBody1Rel().SetTargets([base_prim.GetPath()])
fix.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, h))
fix.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

# 轉動部分: 原點在轉軸上。轉子是沿 X 的圓柱, 連桿從轉軸往 -Z 伸出。
rotor = UsdGeom.Xform.Define(stage, "/World/MotorRig/rotor")
rotor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, h))
rotor_prim = rotor.GetPrim()
UsdPhysics.RigidBodyAPI.Apply(rotor_prim)
mass_api = UsdPhysics.MassAPI.Apply(rotor_prim)
mass_api.CreateMassAttr(props["mass"])
mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*props["com"]))
mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*props["inertia_com"]))
mass_api.CreatePrincipalAxesAttr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
for prim in (rotor_prim, base_prim):
    body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    body.CreateLinearDampingAttr(0.0)
    body.CreateAngularDampingAttr(0.0)
    body.CreateMaxAngularVelocityAttr(1e6)

cyl = UsdGeom.Cylinder.Define(stage, "/World/MotorRig/rotor/hub")
cyl.CreateAxisAttr("X")
cyl.CreateRadiusAttr(cfg.rotor_radius)
cyl.CreateHeightAttr(cfg.rotor_length)
cyl.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.55, 0.1)])
box("/World/MotorRig/rotor/rod",
    (cfg.rod_width, cfg.rod_width, cfg.rod_length), (0.0, 0.0, -cfg.rod_length / 2),
    (0.1, 0.45, 0.85))
# 末端一個小標記, 方便看出角度; 沒有質量 (不是 rigid body, 也沒有 MassAPI)
box("/World/MotorRig/rotor/tip",
    (cfg.rod_width * 1.6, cfg.rod_width * 1.6, cfg.rod_width * 1.6),
    (0.0, 0.0, -cfg.rod_length), (0.9, 0.15, 0.1))

# 旋轉關節 (名稱 = /joint_states 裡的名稱)
joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/MotorRig/base/{cfg.joint_name}")
joint.CreateAxisAttr("X")
joint.CreateBody0Rel().SetTargets([base_prim.GetPath()])
joint.CreateBody1Rel().SetTargets([rotor_prim.GetPath()])
joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
drive.CreateTypeAttr("force")
drive.CreateStiffnessAttr(0.0)
# USD 的角度驅動增益是「每度」: N*m*s/rad -> N*m*s/deg 要乘 pi/180
drive.CreateDampingAttr(consts["c"] * math.pi / 180.0)
drive.CreateTargetVelocityAttr(0.0)
drive.CreateMaxForceAttr(1e6)
pj = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
pj.CreateJointFrictionAttr(0.0)
pj.CreateArmatureAttr(0.0)
pj.CreateMaxJointVelocityAttr(1e6)

# ----------------------------------------------------------------------
# ROS 2 Action Graph
# ----------------------------------------------------------------------
keys = og.Controller.Keys
og.Controller.edit(
    {"graph_path": "/World/ActionGraph", "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("on_playback_tick", "omni.graph.action.OnPlaybackTick"),
            ("ros2_context", "isaacsim.ros2.bridge.ROS2Context"),
            ("read_sim_time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
            ("subscribe_joint_command", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
            ("articulation_controller", "isaacsim.core.nodes.IsaacArticulationController"),
            ("publish_joint_state", "isaacsim.ros2.bridge.ROS2PublishJointState"),
        ],
        keys.CONNECT: [
            ("on_playback_tick.outputs:tick", "subscribe_joint_command.inputs:execIn"),
            ("on_playback_tick.outputs:tick", "publish_joint_state.inputs:execIn"),
            ("ros2_context.outputs:context", "subscribe_joint_command.inputs:context"),
            ("ros2_context.outputs:context", "publish_joint_state.inputs:context"),
            ("subscribe_joint_command.outputs:execOut", "articulation_controller.inputs:execIn"),
            ("subscribe_joint_command.outputs:jointNames", "articulation_controller.inputs:jointNames"),
            ("subscribe_joint_command.outputs:effortCommand", "articulation_controller.inputs:effortCommand"),
            ("read_sim_time.outputs:simulationTime", "publish_joint_state.inputs:timeStamp"),
        ],
        keys.SET_VALUES: [
            ("ros2_context.inputs:domain_id", cfg.ros_domain_id),
            ("ros2_context.inputs:useDomainIDEnvVar", True),
            ("subscribe_joint_command.inputs:topicName", "joint_command"),
            # 只留最新的命令。大於 1 時命令會排隊, 時序就不再是確定的一步。
            ("subscribe_joint_command.inputs:queueSize", 1),
            ("publish_joint_state.inputs:topicName", "joint_states"),
        ],
    },
)
for node in ("articulation_controller", "publish_joint_state"):
    rel = stage.GetPrimAtPath(f"/World/ActionGraph/{node}").GetRelationship("inputs:targetPrim")
    rel.SetTargets([base_prim.GetPath()])

app.update()
os.makedirs(os.path.dirname(out_path), exist_ok=True)
ok = ctx.save_as_stage(out_path)
print("")
print(f"[build_scene] {'已寫入' if ok else '寫入失敗'} {out_path}")
print(f"[build_scene] J = {consts['J']:.6f} kg*m^2, k = {consts['k']:.4f} N*m/rad, "
      f"c = {consts['c']:.5f} N*m*s/rad, fn = {consts['fn_hz']:.3f} Hz, zeta = {consts['zeta']:.3f}")
print(f"[build_scene] 物理 {cfg.physics_hz} Hz, timeCodesPerSecond {cfg.graph_hz}, "
      f"ROS_DOMAIN_ID 預設 {cfg.ros_domain_id} (Isaac 啟動時的環境變數優先)", flush=True)
app.close()
