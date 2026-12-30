"""蓋 Isaac 場景: N 台一模一樣的「馬達 + 連桿」, 每台有自己的 ROS topic。

build_scene.py (寫成 USD 檔, 在 Isaac GUI 打開收資料) 和
run_headless.py (無頭模式, 照 experiment.py 的 NUM_MOTORS 直接在記憶體裡蓋) 都呼叫這裡的 build()。
這支要在 SimulationApp 建好之後才能 import (pxr、omni.graph 要等 Isaac 起來)。

場景內容 (n = 1, 2, ..., N)
--------
/World/Motor<n>/base          定子 (固定在世界上), ArticulationRoot
/World/Motor<n>/rotor         轉動部分 = 轉子圓柱 + 連桿, 質量與慣量明確指定 (不靠碰撞體推算)
/World/Motor<n>/base/motor    旋轉關節, 軸 = 世界 X 軸 (/joint_states 裡的名稱是 config.joint_name)
/World/ActionGraph          積分後發狀態。一個 OnPhysicsStep 驅動所有馬達 (每個物理步一次):
                              第 n 台的關節狀態 -> /motor<n>/joint_states (時戳 = 模擬時間)
/World/PreStepGraph         積分前收命令。Script Node 註冊 pre-step 回呼 (內容 = prestep.py):
                              等到時戳相同的 /motor<n>/joint_command (JointState.effort) -> 第 n 台的關節力矩
各台沿轉軸 (X 軸) 排成一排, 擺動平面互相平行, 沒有碰撞體, 每台是獨立的 articulation, 互不影響,
每一台都是「正確答案」那個系統。

物理設定 (理由見 README「技術備註」)
  - 物理 physics_hz = timeCodesPerSecond = graph_hz (60): 一個 frame 正好一個物理步
  - 求解器 TGS, articulation 的 position iterations = config.solver_position_iterations
    (正確答案 plant.physx_step 照這兩個設定推導)
  - 重力明確寫 9.81 m/s^2 往 -Z
  - 關節驅動: stiffness 0, damping = B + Kt Ke / R (反電動勢阻尼), 單位換成 N*m*s/deg
  - 連桿本身的 linear/angular damping 設 0 (PhysX 預設 0.05 會多出一個不在答案裡的阻尼)
  - 沒有碰撞體: 機構不會碰到任何東西, 也避免轉子和定子互相碰撞
所有數字 (質量、尺寸、馬達常數、物理頻率) 都從 config.py 讀, 慣量用 plant.mass_properties() 算,
所以場景和「正確答案」用的是同一組參數。
"""

import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src", "motor_rod"))

import omni.graph.core as og  # noqa: E402
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics  # noqa: E402

from motor_rod.config import DEFAULT_CONFIG as cfg  # noqa: E402
from motor_rod.plant import mass_properties, physical_constants  # noqa: E402

SPACING = 0.4           # 相鄰兩台的間距 (m, 沿 X 軸)
HOUSING_LEN = 0.08
ROD_COLORS = [(0.1, 0.45, 0.85), (0.15, 0.65, 0.3), (0.75, 0.3, 0.75), (0.85, 0.6, 0.1),
              (0.2, 0.7, 0.75), (0.55, 0.35, 0.2)]


def check_config() -> None:
    if cfg.physics_hz != cfg.graph_hz:
        sys.exit(f"config.py: physics_hz ({cfg.physics_hz}) 要等於 graph_hz ({cfg.graph_hz}), "
                 "一列資料 = 一個物理步, 答案 (plant.physx_step) 才對得上")


def _box(stage, path, size, translate, color):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*translate))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return cube


def _build_motor(stage, root: str, x0: float, rod_color) -> str:
    """蓋一台馬達 + 連桿 (轉軸在 (x0, 0, pivot_height)), 回傳 articulation root (base) 的路徑。"""
    h = cfg.pivot_height
    props = mass_properties(cfg)
    consts = physical_constants(cfg)
    UsdGeom.Xform.Define(stage, root)

    # 定子: 馬達外殼 + 支架, 固定在世界上。轉軸沿 X, 外殼在轉子的 -X 側。
    base = UsdGeom.Xform.Define(stage, f"{root}/base")
    base.AddTranslateOp().Set(Gf.Vec3d(x0, 0.0, h))
    base_prim = base.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(base_prim)
    UsdPhysics.MassAPI.Apply(base_prim).CreateMassAttr(2.0)
    UsdPhysics.ArticulationRootAPI.Apply(base_prim)
    art_api = PhysxSchema.PhysxArticulationAPI.Apply(base_prim)
    art_api.CreateEnabledSelfCollisionsAttr(False)
    art_api.CreateSolverPositionIterationCountAttr(cfg.solver_position_iterations)
    art_api.CreateSolverVelocityIterationCountAttr(1)
    housing = UsdGeom.Cylinder.Define(stage, f"{root}/base/housing")
    housing.CreateAxisAttr("X")
    housing.CreateRadiusAttr(cfg.rotor_radius * 1.3)
    housing.CreateHeightAttr(HOUSING_LEN)
    housing.AddTranslateOp().Set(Gf.Vec3d(-(cfg.rotor_length + HOUSING_LEN) / 2 - 0.005, 0.0, 0.0))
    housing.CreateDisplayColorAttr([Gf.Vec3f(0.15, 0.15, 0.18)])
    _box(stage, f"{root}/base/stand",
         (0.06, 0.12, h), (-(cfg.rotor_length + HOUSING_LEN) / 2 - 0.005, 0.0, -h / 2), (0.3, 0.3, 0.35))

    fix = UsdPhysics.FixedJoint.Define(stage, f"{root}/base/anchor")
    fix.CreateBody1Rel().SetTargets([base_prim.GetPath()])
    fix.CreateLocalPos0Attr(Gf.Vec3f(x0, 0.0, h))
    fix.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))

    # 轉動部分: 原點在轉軸上。轉子是沿 X 的圓柱, 連桿從轉軸往 -Z 伸出。
    rotor = UsdGeom.Xform.Define(stage, f"{root}/rotor")
    rotor.AddTranslateOp().Set(Gf.Vec3d(x0, 0.0, h))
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

    cyl = UsdGeom.Cylinder.Define(stage, f"{root}/rotor/hub")
    cyl.CreateAxisAttr("X")
    cyl.CreateRadiusAttr(cfg.rotor_radius)
    cyl.CreateHeightAttr(cfg.rotor_length)
    cyl.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.55, 0.1)])
    _box(stage, f"{root}/rotor/rod",
         (cfg.rod_width, cfg.rod_width, cfg.rod_length), (0.0, 0.0, -cfg.rod_length / 2), rod_color)
    # 末端一個小標記, 方便看出角度; 沒有質量 (不是 rigid body, 也沒有 MassAPI)
    _box(stage, f"{root}/rotor/tip",
         (cfg.rod_width * 1.6, cfg.rod_width * 1.6, cfg.rod_width * 1.6),
         (0.0, 0.0, -cfg.rod_length), (0.9, 0.15, 0.1))

    joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/base/{cfg.joint_name}")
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
    drive.CreateDampingAttr(consts["c"] * math.pi / 180.0)     # N*m*s/rad -> USD 是每度: N*m*s/deg
    drive.CreateTargetVelocityAttr(0.0)
    drive.CreateMaxForceAttr(1e6)
    pj = PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
    pj.CreateJointFrictionAttr(0.0)
    pj.CreateArmatureAttr(0.0)
    pj.CreateMaxJointVelocityAttr(1e6)
    return str(base_prim.GetPath())


def _prestep_script(roots) -> str:
    """Script Node 的內容 = 一行 PARAMS (從 config.py 來) + prestep.py。寫進 USD, 開檔按 Play 就生效。"""
    params = {
        "motors": [(root, f"motor{i + 1}") for i, root in enumerate(roots)],
        "joint_name": cfg.joint_name,
        "hz": cfg.physics_hz,
        "domain_id": cfg.ros_domain_id,
        "timeout": cfg.command_timeout,
        "max_missed": cfg.command_max_missed,
    }
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prestep.py"), encoding="utf-8") as f:
        return f"PARAMS = {params!r}\n" + f.read()


def _build_graph(stage, roots) -> None:
    """ROS 2 Action Graph。命令和狀態分兩個 graph, 讓命令延遲固定是 1 個物理步 (d = 1):

    ActionGraph    積分後 (OnPhysicsStep) 發布狀態 x[k+1]
    PreStepGraph   積分前 (pre-step 回呼) 等命令 u[k], 見 prestep.py

    命令不能也接 OnPhysicsStep: 收命令跟發狀態在同一個時間點, u[k] 一定趕不上, 會晚成 d = 2。
    """
    keys = og.Controller.Keys
    nodes = [
        ("on_physics_step", "isaacsim.core.nodes.OnPhysicsStep"),
        ("ros2_context", "isaacsim.ros2.bridge.ROS2Context"),
        ("read_sim_time", "isaacsim.core.nodes.IsaacReadSimulationTime"),
    ]
    connect, values = [], [
        ("ros2_context.inputs:domain_id", cfg.ros_domain_id),
        ("ros2_context.inputs:useDomainIDEnvVar", True),
    ]
    for i in range(len(roots)):
        pub = f"publish_joint_state_{i}"
        nodes.append((pub, "isaacsim.ros2.bridge.ROS2PublishJointState"))
        connect += [
            ("on_physics_step.outputs:step", f"{pub}.inputs:execIn"),
            ("ros2_context.outputs:context", f"{pub}.inputs:context"),
            ("read_sim_time.outputs:simulationTime", f"{pub}.inputs:timeStamp"),
        ]
        values.append((f"{pub}.inputs:topicName", f"motor{i + 1}/joint_states"))
    og.Controller.edit(
        {"graph_path": "/World/ActionGraph", "evaluator_name": "execution",
         # OnPhysicsStep 由物理步觸發, graph 要設成 on-demand (不跟著每個 frame 自己跑)
         "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
        {keys.CREATE_NODES: nodes, keys.CONNECT: connect, keys.SET_VALUES: values},
    )
    for i, root in enumerate(roots):
        rel = stage.GetPrimAtPath(f"/World/ActionGraph/publish_joint_state_{i}").GetRelationship("inputs:targetPrim")
        rel.SetTargets([root])

    og.Controller.edit(
        {"graph_path": "/World/PreStepGraph", "evaluator_name": "execution"},
        {keys.CREATE_NODES: [("on_playback_tick", "omni.graph.action.OnPlaybackTick"),
                             ("prestep", "omni.graph.scriptnode.ScriptNode")],
         keys.CONNECT: [("on_playback_tick.outputs:tick", "prestep.inputs:execIn")],
         keys.SET_VALUES: [("prestep.inputs:script", _prestep_script(roots))]},
    )


def build(stage, n_motors: int) -> None:
    """在 (空的) stage 上蓋 n_motors 台馬達、燈光、地板與 ROS Action Graph。"""
    check_config()
    n_motors = max(1, int(n_motors))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetTimeCodesPerSecond(cfg.graph_hz)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(1e9)        # 時間軸不要在幾秒後停下來

    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr(cfg.gravity)
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx_scene.CreateTimeStepsPerSecondAttr(cfg.physics_hz)
    physx_scene.CreateEnableCCDAttr(False)
    # 求解器寫死 TGS: 正確答案 (plant.physx_step) 就是照 TGS 一步的算法推的
    physx_scene.CreateSolverTypeAttr("TGS")

    # 燈光與地板 (只有外觀)
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Dome")
    dome.CreateIntensityAttr(800.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Lights/Sun")
    sun.CreateIntensityAttr(2500.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40.0, 20.0, 0.0))
    floor = UsdGeom.Cube.Define(stage, "/World/Floor")
    floor.CreateSizeAttr(1.0)
    floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.005))
    floor.AddScaleOp().Set(Gf.Vec3f(max(3.0, n_motors * SPACING + 1.0), 3.0, 0.01))
    floor.CreateDisplayColorAttr([Gf.Vec3f(0.55, 0.55, 0.55)])

    roots = []
    for i in range(n_motors):
        x0 = (i - (n_motors - 1) / 2) * SPACING
        roots.append(_build_motor(stage, f"/World/Motor{i + 1}", x0, ROD_COLORS[i % len(ROD_COLORS)]))
    _build_graph(stage, roots)


def describe(n_motors: int) -> str:
    consts = physical_constants(cfg)
    return (f"{n_motors} 台馬達, J = {consts['J']:.6f} kg*m^2, k = {consts['k']:.4f} N*m/rad, "
            f"c = {consts['c']:.5f} N*m*s/rad, fn = {consts['fn_hz']:.3f} Hz, zeta = {consts['zeta']:.3f}; "
            f"物理 {cfg.physics_hz} Hz; topic /motor1" + (f" ~ /motor{n_motors}" if n_motors > 1 else ""))
