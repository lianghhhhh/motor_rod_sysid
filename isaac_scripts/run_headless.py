"""無頭模式: 照 experiment.py 的 NUM_MOTORS 蓋場景並按 Play。不看畫面、想收得快時用 (固定 1 倍即時);
平常收資料用 build_scene.py + Isaac GUI (見 README 步驟 2)。兩個不要同時開。
改寫自 sim2real2sim/scripts/isaac_headless.py。

    isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py               # 台數 = experiment.py 的 NUM_MOTORS
    isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py --usd x.usd   # 改開現成的 USD 檔
    isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py --seconds 60  # 跑 60 秒就停 (0 = 到 Ctrl+C)

改了 NUM_MOTORS 之後要重開這支 (Ctrl+C 後重跑), 場景才會變。
ROS_DOMAIN_ID 從環境變數繼承, 沒設就用場景裡的預設值 (config.ros_domain_id), 要跟容器一致。

無頭模式下 Isaac 會「能跑多快跑多快」, 這裡用模擬時間對牆上時鐘節流, 預設 1 倍即時。
每個物理步都會等到命令才積分 (prestep.py), 所以跑多快都不影響命令延遲; 想收快一點可以用 --rtf 0 (不限速)。
"""

import argparse
import os
import signal
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--usd", default="", help="開現成的 USD (預設: 照 NUM_MOTORS 直接蓋場景)")
p.add_argument("--seconds", type=float, default=0.0)
p.add_argument("--rtf", type=float, default=1.0, help="即時倍率 (1.0 = 跟牆上時鐘同速, 0 = 不限速)")
args = p.parse_args()

usd_path = os.path.abspath(os.path.expanduser(args.usd)) if args.usd else ""
if usd_path and not os.path.isfile(usd_path):
    sys.exit(f"找不到 USD: {usd_path}")
sys.path.insert(0, os.path.join(REPO, "src", "motor_rod"))
from motor_rod.motors import motor_configs  # noqa: E402

n_motors = len(motor_configs())     # experiment.py / my_signals.py 有錯就在開 Isaac 之前停下
os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")

from isaacsim import SimulationApp  # noqa: E402

# disable_viewport_updates: 場景沒有相機, 不需要畫面。有 GPU 時 (glows.ai、本機 render 群組) 不關的話,
# RTX 每個 frame 都在繪圖, 實測只剩 0.6 倍即時; 關掉後物理照常, ROS 照常。
app = SimulationApp({"headless": True, "disable_viewport_updates": True, "width": 320, "height": 240})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
enable_extension("isaacsim.core.nodes")
enable_extension("omni.graph.scriptnode")
# 場景裡有 Script Node (prestep.py)。GUI 會跳視窗問要不要執行, 無頭模式沒有人可以按, 直接允許
carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)
app.update()

ctx = omni.usd.get_context()
if usd_path:
    print(f"[run_headless] 開啟 {usd_path}", flush=True)
    ctx.open_stage(usd_path)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scene  # noqa: E402

    ctx.new_stage()
    app.update()
    scene.build(ctx.get_stage(), n_motors)
    print(f"[run_headless] 場景: {scene.describe(n_motors)}", flush=True)
for _ in range(30):
    app.update()

timeline = omni.timeline.get_timeline_interface()
timeline.play()
print(f"[run_headless] Play. ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '(場景預設)')}", flush=True)

stop = {"flag": False}


def _sig(_signum, _frame):
    stop["flag"] = True


signal.signal(signal.SIGINT, _sig)
signal.signal(signal.SIGTERM, _sig)

t0 = time.time()
sim_t0 = timeline.get_current_time()
n = 0
while app.is_running() and not stop["flag"]:
    app.update()
    n += 1
    sim_elapsed = timeline.get_current_time() - sim_t0
    if args.rtf > 0:
        lag = sim_elapsed / args.rtf - (time.time() - t0)
        if lag > 0:
            time.sleep(min(lag, 0.1))
    if n % 900 == 0:
        wall = time.time() - t0
        print(f"[run_headless] 牆上 {wall:.0f} s, 模擬 {sim_elapsed:.0f} s, {n} frames", flush=True)
    if args.seconds > 0 and time.time() - t0 > args.seconds:
        break

timeline.stop()
print("[run_headless] 結束", flush=True)
app.close()
