"""無頭開啟場景並按 Play (收資料用這個, 不要用 GUI)。改寫自 sim2real2sim/scripts/isaac_headless.py。

    isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py [--usd isaac_usd/motor_rod.usd] [--seconds 0]

--seconds 0 = 一直跑到 Ctrl+C。
ROS_DOMAIN_ID 從環境變數繼承, 沒設就用場景裡的預設值 (config.ros_domain_id), 要跟容器一致。

無頭模式下 Isaac 會「能跑多快跑多快」(遠超過即時), 這樣 ROS 來回的時間就不夠,
命令延遲會變得不固定。這裡用模擬時間對牆上時鐘節流, 預設 1 倍即時。
"""

import argparse
import os
import signal
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--usd", default=os.path.join(REPO, "isaac_usd", "motor_rod.usd"))
p.add_argument("--seconds", type=float, default=0.0)
p.add_argument("--rtf", type=float, default=1.0, help="即時倍率 (1.0 = 跟牆上時鐘同速)")
args = p.parse_args()

usd_path = os.path.abspath(os.path.expanduser(args.usd))
if not os.path.isfile(usd_path):
    sys.exit(f"找不到 USD: {usd_path}")
os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_fastrtps_cpp")

from isaacsim import SimulationApp  # noqa: E402

# disable_viewport_updates: 場景沒有相機, 不需要畫面。有 GPU 時 (glows.ai、本機 render 群組) 不關的話,
# RTX 每個 frame 都在繪圖, 實測只剩 0.6 倍即時; 關掉後物理照常, ROS 照常。
app = SimulationApp({"headless": True, "disable_viewport_updates": True, "width": 320, "height": 240})

import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
app.update()

print(f"[run_headless] 開啟 {usd_path}", flush=True)
omni.usd.get_context().open_stage(usd_path)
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
