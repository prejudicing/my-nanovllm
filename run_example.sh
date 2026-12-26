#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# 本机缺少系统 Python 开发头文件，使用 .venv 内下载的同版本头文件。
python_dev_include="$project_dir/.venv/python-dev/usr/include"
if [[ -d "$python_dev_include/python3.12" ]]; then
    export C_INCLUDE_PATH="$python_dev_include/python3.12:$python_dev_include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
fi

# 为桌面显示预留显存，并缩小首次预热的批次；命令行参数可覆盖这些默认值。
exec "$project_dir/.venv/bin/python" "$project_dir/example.py" \
    --gpu-memory-utilization 0.7 --max-num-batched-tokens 2048 "$@"
