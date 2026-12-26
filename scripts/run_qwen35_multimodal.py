"""用本地图片或内存中的红色示例图片运行Qwen3.5图文生成。"""
import argparse
import json
from pathlib import Path
import sys
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='models/Qwen3.5-0.8B-reference')
    parser.add_argument('--image', type=Path, action='append', help='可重复传入多张本地图片；省略时使用红色图片')
    parser.add_argument('--prompt', default='What is the main color of this image? Answer briefly.')
    parser.add_argument('--dtype', choices=['float32', 'bfloat16'], default='bfloat16')
    parser.add_argument('--attention-backend', choices=['reference', 'flash'], default='reference')
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--prefill-budget', type=int, default=32)
    parser.add_argument('--max-model-len', type=int, default=512)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('输出目录已存在，请指定新路径')
    if min(args.max_new_tokens, args.prefill_budget, args.max_model_len) <= 0:
        parser.error('长度与预算需要为正数')
    if args.attention_backend == 'flash' and args.dtype != 'bfloat16':
        parser.error('Flash需要BF16')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    engine = Qwen35Engine.from_pretrained(args.model, dtype=getattr(torch, args.dtype),
        enable_multimodal=True, use_paged_kv=True, attention_backend=args.attention_backend,
        max_requests=1, max_num_seqs=1, max_model_len=args.max_model_len,
        max_num_batched_tokens=args.prefill_budget, greedy=True)
    try:
        images = args.image or [Image.new('RGB', (256, 256), 'red')]
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': source} for source in images]
                     + [{'type': 'text', 'text': args.prompt}]}]
        params = SamplingParams(max_tokens=args.max_new_tokens)
        prepared = engine.prepare_messages(messages, params)
        seq_id = engine.add_request(prepared, params)
        trace = []
        while not engine.is_finished():
            engine.step()
            trace.append(dict(engine.last_step))
        report = {'result': engine.result(seq_id, skip_special_tokens=True), 'prompt_tokens': len(prepared.token_ids),
            'visual_tokens': len(prepared.image_offsets), 'rope_delta': prepared.rope_delta,
            'loading': engine.loading_report, 'cache': engine.cache_stats(), 'trace': trace,
            'dtype': args.dtype, 'notes': '静态图片+文本单卡示例；批量与多卡公共入口示例见run_qwen35_llm.py'}
        if args.output:
            args.output.mkdir(parents=True)
            (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
