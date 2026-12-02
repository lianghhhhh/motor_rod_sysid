# 馬達 + 連桿 系統辨識的 ROS 2 容器
#
# 一個容器裡同時有:
#   - ROS 2 Humble (rclpy, sensor_msgs, colcon) + PlotJuggler (即時看 /joint_states 曲線)  -> 跟 Isaac Sim 收發 /joint_states, /joint_command
#   - PyTorch (CPU 版), pandas, scipy, matplotlib, python-control -> 訓練、取出 ABCD、畫 Bode 圖
# 容器裡只有一個 Python (系統的 3.10, 也就是 ROS 2 Humble 編譯時用的那個),
# 所以收資料和訓練可以在同一個終端機跑, 不會有 rclpy 版本不合的問題。
#
# build (在 repo 根目錄; run_docker.sh 第一次執行時找不到 image 也會自動 build):
#   docker build -t motor-rod-sysid:humble docker/
#
# 發布到 registry 讓學生直接 pull (選用):
#   docker tag motor-rod-sysid:humble <registry>/<name>/motor-rod-sysid:humble
#   docker push <registry>/<name>/motor-rod-sysid:humble
#
# 版本說明:
#   - numpy<2: ROS 2 Humble 的 Python 套件是對 numpy 1.x 編的
#   - setuptools<70: colcon build 需要
#   - torch 用 CPU 版: 模型只有幾個到幾千個參數, CPU 約 1 分鐘就訓練完, image 也比 CUDA 版小 5 GB 以上。

FROM ros:humble-ros-base

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        python3-pip python3-tk \
        ros-humble-plotjuggler-ros ros-humble-rmw-fastrtps-cpp \
        less nano vim-tiny && \
    rm -rf /var/lib/apt/lists/* && apt-get clean

# setuptools<70: 新版 setuptools 配 Ubuntu 22.04 的 packaging 會讓 colcon build (ament_python) 失敗
RUN pip install --no-cache-dir torch==2.14.1 --index-url ${TORCH_INDEX} && \
    pip install --no-cache-dir \
        numpy==1.26.4 scipy==1.15.3 pandas==2.3.3 matplotlib==3.10.9 \
        control==0.10.2 && \
    pip install --no-cache-dir --force-reinstall "setuptools==69.5.1"

# 任何使用者 (run_docker.sh 用 host 的 UID 開容器) 開 bash 時都自動 source ROS 與本專案的 overlay
RUN printf '%s\n' \
    'source /opt/ros/humble/setup.bash' \
    '[ -f /workspaces/motor_rod_sysid/install/setup.bash ] && source /workspaces/motor_rod_sysid/install/setup.bash' \
    'export PS1="(motor-rod) \w\$ "' \
    >> /etc/bash.bashrc

# Fast DDS 只走 UDP (理由見 fastdds_udp.xml)
COPY fastdds_udp.xml /etc/fastdds_udp.xml
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/etc/fastdds_udp.xml
WORKDIR /workspaces/motor_rod_sysid
CMD ["/bin/bash"]
