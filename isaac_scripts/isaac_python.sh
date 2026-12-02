#!/bin/bash
# 用 Isaac Sim 內建的 Python 跑本目錄的腳本, 並先載入 Isaac 自帶的 ROS 2 函式庫。
#
#   isaac_scripts/isaac_python.sh isaac_scripts/build_scene.py
#   isaac_scripts/isaac_python.sh isaac_scripts/run_headless.py
#
# 為什麼不能直接用 ~/isaac-sim/python.sh: ROS 2 bridge 需要 LD_LIBRARY_PATH 在程式啟動前
# 就指到 Isaac 內建的 ROS 函式庫, isaac-sim.sh (GUI) 會自己 source setup_ros_env.sh,
# python.sh 不會。
#
# Isaac Sim 不在 ~/isaac-sim 的話: ISAAC_SIM=/path/to/isaac-sim isaac_scripts/isaac_python.sh ...
set -e
ISAAC_SIM="${ISAAC_SIM:-$HOME/isaac-sim}"
if [ ! -x "$ISAAC_SIM/python.sh" ]; then
    echo "找不到 $ISAAC_SIM/python.sh, 用 ISAAC_SIM=... 指定 Isaac Sim 的安裝目錄" >&2
    exit 1
fi
# 這個終端機若 source 過系統的 ROS 2 (/opt/ros/..., 例如 glows.ai 的一體式容器),
# 先清掉, 否則 Isaac (Python 3.11) 會載到系統 ROS (Python 3.10/3.12) 的函式庫。
# ROS_DOMAIN_ID、RMW_IMPLEMENTATION、Fast DDS 設定檔保留, 兩邊要一樣。
unset ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
LD_LIBRARY_PATH=$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v -e '^/opt/ros/' -e '/install/' | paste -sd: -)
export LD_LIBRARY_PATH
# shellcheck disable=SC1091
source "$ISAAC_SIM/setup_ros_env.sh"
exec "$ISAAC_SIM/python.sh" "$@"
