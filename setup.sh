#!/bin/bash
# Grpo-longhorizon 环境搭建脚本
# 用法: bash setup.sh
set -e

PYTHON_VERSION="3.12"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$PROJECT_DIR/.venv"

# 设置环境变量：增加超时时间到 300 秒
export UV_HTTP_TIMEOUT=300
# 定义镜像源
PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
# 定义解析策略，解决多源版本冲突 (特别是 setuptools 这种基础包)
INDEX_STRATEGY="--index-strategy unsafe-best-match"

echo "=== [1/6] 创建虚拟环境 (uv + Python $PYTHON_VERSION) ==="
if [ -d "$VENV_DIR" ]; then
    echo "虚拟环境已存在，跳过创建..."
else
    uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"

echo "=== [2/6] 安装 PyTorch (CUDA 12.6) ==="
uv pip install torch==2.7.0 torchvision torchaudio --index-url "$PYTORCH_INDEX_URL"

echo "=== [3/6] 安装项目依赖 ==="
# 添加了 $INDEX_STRATEGY 解决混合源时的依赖冲突
uv pip install -r "$PROJECT_DIR/requirements.txt" --index-url "$PIP_INDEX_URL" --extra-index-url "$PYTORCH_INDEX_URL" $INDEX_STRATEGY --no-build-isolation
echo "=== [4/6] 安装 FlashAttention ==="
uv pip install flash-attn --no-build-isolation --index-url "$PIP_INDEX_URL"

echo "=== [5/6] 安装 tau-bench (editable) ==="
cd "$PROJECT_DIR/tau-bench"
# 添加官方 PyPI (pypi.org) 作为备用源，解决国内镜像源同步延迟问题
uv pip install -e . --index-url "$PIP_INDEX_URL" --extra-index-url "https://pypi.org/simple" $INDEX_STRATEGY
cd "$PROJECT_DIR"

echo "=== [6/6] 安装 veRL (editable) ==="
cd "$PROJECT_DIR/verl"
# 将官方源也加进来兜底，防止 veRL 的某个冷门依赖在清华源找不到
uv pip install -e . --index-url "$PIP_INDEX_URL" --extra-index-url "$PYTORCH_INDEX_URL" --extra-index-url "https://pypi.org/simple" $INDEX_STRATEGY
cd "$PROJECT_DIR"

echo ""
echo "=== 搭建完成 ==="
echo "激活环境: source $VENV_DIR/bin/activate"