#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source_python="$project_dir/.venv/bin/python"
reference_dir="$project_dir/.venv-qwen35-ref"

if [[ ! -x "$source_python" ]]; then
    echo "请先建立原项目的 .venv；参考环境需要复用其中的 PyTorch/CUDA 包。" >&2
    exit 1
fi
# Triton首次编译需要Python.h；系统Python缺少开发头文件时使用uv管理的同ABI Python。
reference_python="$source_python"
source_version="$("$source_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if ! "$source_python" -c 'import pathlib,sysconfig; raise SystemExit(not (pathlib.Path(sysconfig.get_path("include"))/"Python.h").exists())'; then
    uv python install "$source_version"
    reference_python="$(uv python find --managed-python "$source_version")"
fi
if [[ ! -x "$reference_dir/bin/python" ]]; then
    uv venv --python "$reference_python" "$reference_dir"
elif ! "$reference_dir/bin/python" -c 'import pathlib,sysconfig; raise SystemExit(not (pathlib.Path(sysconfig.get_path("include"))/"Python.h").exists())'; then
    uv venv --clear --python "$reference_python" "$reference_dir"
fi
uv pip install --python "$reference_dir/bin/python" \
    -r "$project_dir/scripts/qwen35-reference-requirements.txt"

# 新环境优先使用自己的包；缺少的 PyTorch/CUDA 包从原环境导入。
# 不在原环境安装、删除或升级包。原环境被移除后，本参考环境也需要重新建立。
"$source_python" - "$reference_dir" <<'PY'
from pathlib import Path
import sys
import sysconfig

source_packages = sysconfig.get_paths()["purelib"]
reference_packages = next((Path(sys.argv[1]) / "lib").glob("python*/site-packages"))
(reference_packages / "nanovllm_shared_torch.pth").write_text(source_packages + "\n")
PY
"$reference_dir/bin/python" -c \
    'import torch, transformers; from transformers import Qwen3_5ForCausalLM; print("参考环境就绪：", torch.__version__, transformers.__version__)'
