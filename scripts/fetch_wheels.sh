#!/bin/sh
# 重新生成 vendor/wheels（linux/aarch64 + py3.12 的 LangGraph 依赖）。
# 用法：sh scripts/fetch_wheels.sh [目标目录]
# 需要宿主机能访问 PyPI/腾讯镜像；产物会进镜像（Dockerfile 离线安装层）。
set -eu
DEST="${1:-vendor/wheels}"
PY="${PYTHON:-python3.12}"
mkdir -p "$DEST"
"$PY" -m pip download -q \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  langgraph==1.2.25 langgraph-checkpoint-sqlite==3.1.3 \
  --dest "$DEST" --python-version 312 \
  --platform manylinux2014_aarch64 --only-binary=:all:
echo "wheels: $(ls "$DEST" | wc -l) 个, $(du -sh "$DEST" | cut -f1)"
