#!/bin/bash
# 用 Isaac Sim 內建的 Python 跑本目錄的腳本, 並先載入 Isaac 自帶的 ROS 2 函式庫。
#
#   isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py     # 寫場景 USD, 給 GUI 開
#   isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py    # 無頭模式

set -e
if [ -z "$ISAAC_SIM" ]; then
    ISAAC_SIM="$HOME/isaac-sim"
    [ -x "$ISAAC_SIM/python.sh" ] || ISAAC_SIM="$HOME/isaacsim"     # glows.ai VM image 裝在這裡
fi
if [ ! -x "$ISAAC_SIM/python.sh" ]; then
    echo "找不到 $ISAAC_SIM/python.sh, 用 ISAAC_SIM=... 指定 Isaac Sim 的安裝目錄" >&2
    exit 1
fi
# 這個終端機若 source 過系統的 ROS 2 (/opt/ros/...),
# 先清掉, 否則 Isaac (Python 3.11) 會載到系統 ROS (Python 3.10/3.12) 的函式庫。
# ROS_DOMAIN_ID、RMW_IMPLEMENTATION、Fast DDS 設定檔保留, 兩邊要一樣。
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
LD_LIBRARY_PATH=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v -e '^/opt/ros/' -e '/install/' | paste -sd: -)
export LD_LIBRARY_PATH
# shellcheck disable=SC1091
source "$ISAAC_SIM/setup_ros_env.sh"
exec "$ISAAC_SIM/python.sh" "$@"
