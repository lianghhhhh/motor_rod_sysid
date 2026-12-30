"""照 experiment.py 的 NUM_MOTORS 把場景寫成 USD 檔, 在 Isaac GUI 打開、按 Play 就能收資料 (邊收邊看)。

    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py                # 台數 = experiment.py 的 NUM_MOTORS
    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py --motors 4     # 指定台數
    isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py --out x.usd    # 指定輸出 (預設 isaac_usd/motor_rod.usd)

場景內容與物理設定見 scene.py。改了 NUM_MOTORS 或 config.py 的機構、馬達參數之後,
要重跑這支, 再在 Isaac 裡重新開啟 USD (File -> Open), 場景才會變。
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src", "motor_rod"))

from motor_rod.config import USER  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--motors", type=int, default=USER["num_motors"], help="台數 (預設 = experiment.py 的 NUM_MOTORS)")
p.add_argument("--out", default=os.path.join(REPO, "isaac_usd", "motor_rod.usd"))
args = p.parse_args()
out_path = os.path.abspath(args.out)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import omni.usd  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
enable_extension("isaacsim.core.nodes")
enable_extension("omni.graph.scriptnode")
app.update()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scene  # noqa: E402

ctx = omni.usd.get_context()
ctx.new_stage()
app.update()
scene.build(ctx.get_stage(), args.motors)
app.update()

# GUI 打開時的視角: 從轉軸 (+X) 斜前方看, 所有馬達都在畫面裡, 看得到連桿左右擺。
# 存檔時 Kit 會把這個相機位置寫進 USD (customLayerData 的 cameraSettings)。
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402

span = (args.motors - 1) * scene.SPACING
target = (0.0, 0.0, scene.cfg.pivot_height - scene.cfg.rod_length / 2)
dist = 1.6 + 0.6 * span
set_camera_view(eye=[target[0] + 0.82 * dist, target[1] + 0.57 * dist, target[2] + 0.3 * dist], target=list(target))
app.update()

os.makedirs(os.path.dirname(out_path), exist_ok=True)
ok = ctx.save_as_stage(out_path)
print("")
print(f"[build_scene] {'已寫入' if ok else '寫入失敗'} {out_path}")
print(f"[build_scene] {scene.describe(args.motors)}")
print(f"[build_scene] ROS_DOMAIN_ID 預設 {scene.cfg.ros_domain_id} (Isaac 啟動時的環境變數優先)", flush=True)
app.close()
