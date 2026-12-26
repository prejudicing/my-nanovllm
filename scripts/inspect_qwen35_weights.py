"""第二步：只读取 Safetensors 头部，检查权重名称和形状，不下载张量数据。"""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


MAX_HEADER_BYTES = 16 * 1024 * 1024


def read_range(url: str, start: int, end: int) -> bytes:
    # 将范围加入查询参数，避免代理把不同 Range 请求错误地命中同一个缓存。
    request = Request(
        f"{url}?inspect_range={start}-{end}",
        headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
    )
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise ValueError("服务器未支持 Range；已停止，避免下载完整权重")
        content_range = response.headers.get("Content-Range", "")
        if not content_range.startswith(f"bytes {start}-{end}/"):
            raise ValueError(f"服务器返回了错误的数据范围：{content_range}")
        data = response.read(end - start + 2)
    if len(data) != end - start + 1:
        raise ValueError("读取的字节数与请求范围不一致")
    return data


def inspect_header(header: dict, filename: str) -> list[dict]:
    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        shape = entry["shape"]
        start, end = entry["data_offsets"]
        if start < 0 or end < start or any(dim < 0 for dim in shape):
            raise ValueError(f"无效张量元数据：{name}")
        tensors.append({
            "name": name, "shape": shape, "dtype": entry["dtype"],
            "numel": math.prod(shape), "bytes": end - start, "file": filename,
        })
    return tensors


def inspect_remote(repo: str, revision: str) -> dict:
    api = f"https://huggingface.co/api/models/{quote(repo, safe='/')}/revision/{quote(revision, safe='')}"
    with urlopen(api, timeout=60) as response:
        info = json.load(response)
    # 固定到本次解析出的 commit；所有分片都读取同一个版本。
    commit = info["sha"]
    files = sorted(s["rfilename"] for s in info["siblings"] if s["rfilename"].endswith(".safetensors"))
    if not files:
        raise ValueError("仓库没有 Safetensors 文件")
    tensors = []
    downloaded_bytes = 0
    for filename in files:
        url = f"https://huggingface.co/{quote(repo, safe='/')}/resolve/{commit}/{quote(filename, safe='/')}"
        size = int.from_bytes(read_range(url, 0, 7), "little")
        if not 0 < size <= MAX_HEADER_BYTES:
            raise ValueError(f"头部长度超出检查工具限制：{size}")
        header = json.loads(read_range(url, 8, 7 + size))
        tensors.extend(inspect_header(header, filename))
        downloaded_bytes += 8 + size
    if len({t["name"] for t in tensors}) != len(tensors):
        raise ValueError("发现同名权重；仓库可能包含多套检查点，需要显式选择文件")
    return {
        "repo": repo, "revision": commit, "files": files,
        "header_download_bytes": downloaded_bytes,
        "tensor_count": len(tensors), "dtype_counts": dict(Counter(t["dtype"] for t in tensors)),
        "stored_numel": sum(t["numel"] for t in tensors),
        "stored_tensor_bytes": sum(t["bytes"] for t in tensors),
        "tensors": sorted(tensors, key=lambda t: t["name"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, required=True, help="保存元数据清单的 JSON 文件")
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("输出文件已存在，请指定新路径，避免覆盖已有记录")
        result = inspect_remote(args.repo, args.revision)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"修订：{result['revision']}")
        print(f"读取 {result['header_download_bytes']} 字节头部，发现 {result['tensor_count']} 个张量")
        print(f"元数据清单：{args.output}")
        print("\n示例层的参数（层0为线性注意力，层3为Full Attention）：")
        for tensor in result["tensors"]:
            name = tensor["name"]
            if name.startswith(("model.language_model.layers.0.", "model.language_model.layers.3.")):
                print(f"  {name}: {tensor['shape']} {tensor['dtype']}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"权重检查失败：{exc}\n")


if __name__ == "__main__":
    main()
