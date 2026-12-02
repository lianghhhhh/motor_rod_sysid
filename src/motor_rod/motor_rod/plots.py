"""matplotlib 設定: 有螢幕就開視窗, 沒有就只存檔。"""

import os

import matplotlib

if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402


def save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"  圖: {os.path.abspath(path)}")


def show():
    if os.environ.get("DISPLAY"):
        plt.show()
