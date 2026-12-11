"""檢查 experiment.py 和 my_signals.py, 預覽每台馬達的訊號 (不用開 Isaac)。

    python3 preview.py

每台馬達: 印出訓練集與測試集的回合數、每種訊號在共振頻率附近的能量, 並畫出每種訊號第一個回合的波形與頻譜
(results/<experiment>/plots/signals_preview_motor<n>.png)。設定有錯會列出所有錯誤。
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "motor_rod"))

from motor_rod.motors import preview_all  # noqa: E402

if __name__ == "__main__":
    preview_all()
