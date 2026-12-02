#!/bin/bash
# 馬達 + 連桿系統辨識的 ROS 2 容器
#
# 容器裡有 ROS 2 Humble + PyTorch + python-control, 收資料、訓練、比對 ABCD 都在這裡做。
# Isaac Sim 在 host 上跑 (GUI 或 isaac_scripts/run_headless.py), 兩邊用 ROS 2 (DDS) 溝通。
#
# 用法 (可在任何目錄執行):
#   ./run_docker.sh            啟動容器並進入 bash (已在跑就直接進入)
#   ./run_docker.sh shell      另開一個 bash 到正在跑的容器
#   ./run_docker.sh build      重新 build image (改了 docker/ 底下的檔案之後)
#
# 環境變數:
#   ROS_DOMAIN_ID=30           要跟 Isaac 那邊一樣 (場景預設 30; Isaac 啟動時若有設環境變數則以它為準)
#                              同一個網段有多位同學時, 每人用不同的數字 (0-101), 否則會收到別人的資料
#   IMAGE=...                  換 image (預設 motor-rod-sysid:humble, 本機沒有就自動 build)
#
# 第一個終端機離開時容器會被移除 (--rm)。
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKER_IMAGE="${IMAGE:-motor-rod-sysid:humble}"
NAME="motor_rod_ros2"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-30}"
XAUTH_FILE="/tmp/.motor_rod_${USER}.xauth"
WORKDIR="/workspaces/motor_rod_sysid"

running() {
    [ -n "$(docker ps -q --filter "name=^${NAME}$")" ]
}

build_image() {
    echo "build image $DOCKER_IMAGE (第一次約 5-10 分鐘) ..."
    docker build -t "$DOCKER_IMAGE" "$ROOT_DIR/docker"
}

case "$1" in
    shell)
        if running; then
            exec docker exec -it "$NAME" bash
        fi
        echo "$NAME 沒在跑, 先執行 $0" >&2
        exit 1
        ;;
    build)
        build_image
        exit 0
        ;;
    "") ;;
    *)
        echo "用法: $0 [shell|build]" >&2
        exit 1
        ;;
esac

if running; then
    echo "$NAME 已經在跑, 直接進入它的 bash"
    exec docker exec -it "$NAME" bash
fi

if ! docker image inspect "$DOCKER_IMAGE" >/dev/null 2>&1; then
    if [[ "$DOCKER_IMAGE" == */* ]] && docker pull "$DOCKER_IMAGE"; then
        :
    else
        build_image
    fi
fi

# ----------------------------------------------------------------------
# X11 (給 matplotlib 視窗、PlotJuggler 用; 沒有 DISPLAY 也能跑, 圖會存成 PNG)
# 本機桌面 (DISPLAY=:0) 走 /tmp/.X11-unix; SSH 轉發 (DISPLAY=localhost:10.0) 因為是
# host 網路, 容器裡直接連得到。兩種都需要 X 的 cookie, 用 ffff (任何主機) 匯出一份。
# ----------------------------------------------------------------------
X_ARGS=()
rm -f "$XAUTH_FILE"
if [ -z "$DISPLAY" ]; then
    echo "沒有 DISPLAY: 不轉發視窗, 圖片只存檔 (results/<experiment>/plots/)"
else
    echo "X display: $DISPLAY"
    touch "$XAUTH_FILE"
    chmod 600 "$XAUTH_FILE"
    if command -v xauth >/dev/null; then
        xauth nlist "$DISPLAY" 2>/dev/null | sed -e 's/^..../ffff/' | xauth -f "$XAUTH_FILE" nmerge - 2>/dev/null || true
    fi
    X_ARGS=(-e DISPLAY="$DISPLAY"
            -v "$XAUTH_FILE:/tmp/.docker.xauth:ro" -e XAUTHORITY=/tmp/.docker.xauth
            -e QT_X11_NO_MITSHM=1)
    [ -d /tmp/.X11-unix ] && X_ARGS+=(-v /tmp/.X11-unix:/tmp/.X11-unix:ro)
fi

cleanup() {
    rm -f "$XAUTH_FILE"
}
trap cleanup EXIT

echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID (Isaac 那邊要一樣)"
docker run -it --rm \
    --name "$NAME" \
    --network host \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp/home \
    -v "$ROOT_DIR:$WORKDIR" \
    -w "$WORKDIR" \
    "${X_ARGS[@]}" \
    -e ROS_DOMAIN_ID="$ROS_DOMAIN_ID" \
    -e MPLCONFIGDIR=/tmp/home/.matplotlib \
    "$DOCKER_IMAGE" \
    bash -c 'mkdir -p "$HOME" && touch "$HOME/.hushlogin" && exec bash'
