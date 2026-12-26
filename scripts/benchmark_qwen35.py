"""Qwen3.5离线端到端基准：独立进程、预热、交替顺序、多次重复。"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.qwen35_benchmark import summarize_trial, summarize_trials


def make_prompts(vocab_size, lengths, num_requests, seed):
    if vocab_size <= 0 or num_requests <= 0 or not lengths or min(lengths) <= 0:
        raise ValueError('词表、请求数和prompt长度必须为正')
    rng = random.Random(seed)
    return [[rng.randrange(vocab_size) for _ in range(lengths[i % len(lengths)])]
            for i in range(num_requests)]


def measure_workload(engine, prompts, max_new_tokens):
    """所有请求在t=0到达；按step结束时刻观测token，无HTTP/tokenizer计时。"""
    if not engine.is_finished() or not prompts:
        raise ValueError('测量需要空闲引擎及非空工作负载')
    device = engine.model.model.embed_tokens.weight.device
    synchronize = (lambda: torch.cuda.synchronize(device)) if device.type == 'cuda' else (lambda: None)
    params = SamplingParams(max_tokens=max_new_tokens, ignore_eos=True)
    synchronize()
    started = perf_counter()
    ids = [engine.add_request(prompt, params) for prompt in prompts]
    enqueue_s = perf_counter() - started
    sequences = {seq_id: engine.scheduler.requests[seq_id] for seq_id in ids}
    times = {seq_id: [] for seq_id in ids}
    steps = []
    while not engine.is_finished():
        before = {seq_id: seq.num_completion_tokens for seq_id, seq in sequences.items()}
        step_start = perf_counter()
        engine.step()
        synchronize()  # commit中的GPU复制也必须完成后再记时间。
        step_end = perf_counter()
        emitted = 0
        for seq_id, seq in sequences.items():
            added = seq.num_completion_tokens - before[seq_id]
            if added not in (0, 1):
                raise RuntimeError('当前基准只支持每轮每请求最多生成一个token')
            if added:
                times[seq_id].append(step_end - started)
                emitted += 1
        trace = engine.last_step
        if trace is None:
            raise RuntimeError('非空工作负载没有产生执行步骤')
        steps.append({
            'phase': trace['phase'], 'start_s': step_start - started, 'end_s': step_end - started,
            'duration_s': step_end - step_start, 'scheduled_tokens': trace['scheduled_tokens'],
            'emitted_tokens': emitted, 'seq_ids': list(trace['seq_ids']),
            'kv_used_blocks_after_run': trace['kv_used_blocks_after_run'],
            'active_state_slots_after_run': trace['active_state_slots_after_run'],
        })
    elapsed_s = step_end - started
    requests = []
    for index, seq_id in enumerate(ids):
        result = engine.result(seq_id)
        if len(result['token_ids']) != max_new_tokens:
            raise RuntimeError('固定长度基准提前结束')
        requests.append({'index': index, 'prompt_tokens': len(prompts[index]),
                         'token_ids': result['token_ids'], 'token_times_s': times[seq_id],
                         'finish_reason': result['finish_reason']})
    stats = engine.cache_stats()
    if stats['active_slots'] or stats['kv_used_blocks']:
        raise RuntimeError('测量结束后仍有活跃缓存')
    return {'requests': requests, 'steps': steps, 'enqueue_s': enqueue_s,
            'metrics': summarize_trial(requests, steps, elapsed_s), 'cache': stats}


def memory_snapshot(device, baseline=None):
    if device.type != 'cuda':
        return {key: None for key in ('baseline_allocated_bytes', 'baseline_reserved_bytes',
                'peak_allocated_bytes', 'peak_extra_allocated_bytes', 'peak_reserved_bytes', 'end_allocated_bytes')}
    if baseline is None:
        return {'baseline_allocated_bytes': torch.cuda.memory_allocated(device),
                'baseline_reserved_bytes': torch.cuda.memory_reserved(device)}
    peak = torch.cuda.max_memory_allocated(device)
    return {**baseline, 'peak_allocated_bytes': peak,
            'peak_extra_allocated_bytes': peak - baseline['baseline_allocated_bytes'],
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
            'end_allocated_bytes': torch.cuda.memory_allocated(device)}


def worker(payload_path, output_path):
    cfg = json.loads(Path(payload_path).read_text())
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    engine = Qwen35Engine.from_pretrained(
        cfg['model'], device=cfg['device'], dtype=getattr(torch, cfg['dtype']),
        max_requests=cfg['max_requests'], max_num_seqs=cfg['max_num_seqs'],
        max_model_len=cfg['max_model_len'], max_num_batched_tokens=cfg['prefill_budget'],
        cache_budget_bytes=cfg['cache_budget_bytes'], use_paged_kv=True,
        attention_backend=cfg['backend'], greedy=True,
        batching=cfg.get('batching', False),
        packed_batching=cfg.get('packed_batching', False),
        fused_projections=cfg.get('fused_projections', False),
    )
    device = engine.model.model.embed_tokens.weight.device
    try:
        for _ in range(cfg['warmup']):
            measure_workload(engine, cfg['prompts'], cfg['max_new_tokens'])
            engine.completed.clear()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        baseline = memory_snapshot(device)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        result = measure_workload(engine, cfg['prompts'], cfg['max_new_tokens'])
        result['memory'] = memory_snapshot(device, baseline)
        result.update({'backend': cfg['backend'], 'repeat': cfg['repeat'], 'warmup': cfg['warmup'],
                       'loading': engine.loading_report})
        result['environment'] = {
            'python': platform.python_version(), 'platform': platform.platform(),
            'torch': torch.__version__, 'transformers': importlib.metadata.version('transformers'),
            'flash_attn': importlib.metadata.version('flash-attn'), 'cuda_runtime': torch.version.cuda,
            'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'gpu_total_bytes': torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
            'cpu_threads': torch.get_num_threads(), 'tf32_matmul': torch.backends.cuda.matmul.allow_tf32,
            'tf32_cudnn': torch.backends.cudnn.allow_tf32,
        }
        Path(output_path).write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    finally:
        engine.close()


def source_fingerprint():
    digest = hashlib.sha256()
    paths = sorted((ROOT / 'nanovllm').rglob('*.py')) + [Path(__file__).resolve()]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b'\0')
        digest.update(path.read_bytes())
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
    return {'source_sha256': digest.hexdigest(), 'git_head': head.stdout.strip() if head.returncode == 0 else None}


def write_summary(output, report):
    lines = ['# Qwen3.5离线基准', '',
             '每行是独立trial指标的均值；TTFT/TPOT先在每轮请求内求均值。', '',
             '| Backend | Trials | TTFT ms | TPOT ms | Output tok/s | Decode tok/s | Peak allocated MiB |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for backend, entry in report['summary']['backends'].items():
        def fmt(key, scale=1):
            value = entry[key]['mean']
            return 'N/A' if value is None else f'{value / scale:.3f}'
        lines.append(f"| {backend} | {entry['trials']} | {fmt('ttft_ms_mean_per_trial')} | "
                     f"{fmt('tpot_ms_mean_per_trial')} | {fmt('output_tokens_per_s')} | "
                     f"{fmt('decode_output_tokens_per_s')} | {fmt('peak_allocated_bytes', 2**20)} |")
    lines += ['', '输出一致性：']
    for backend, entry in report['summary']['backends'].items():
        lines.append(f"- {backend}在重复实验中输出一致：{entry['outputs_stable_across_trials']}")
    pairs = report['summary']['paired_comparisons']
    if pairs:
        lines.append(f"- 两后端输出完全一致的配对轮数：{sum(p['outputs_match'] for p in pairs)}/{len(pairs)}")
        if not all(p['outputs_match'] for p in pairs):
            lines.append('- 存在生成token差异；长度相同也不能将两组生成轨迹视为完全一致，需结合数值诊断。')
    lines += ['', '工作负载为固定seed的合成token ID，greedy且ignore_eos，所有请求同时到达。',
              '计时含排队、调度、前向、采样、缓存提交及每步GPU同步，不含模型加载、预热、分词和网络。',
              ('本轮启用批量前向；此表为离线同步基准。' if report.get('workload', {}).get('batching', False)
               else '本轮逐请求执行；此表不是在线服务或融合batch性能。'),
              'Peak allocated包含模型及预分配池；Peak reserved是PyTorch分配器占用，不等于张量用量。',
              '逐请求时间、原始步骤、环境、输出一致性和每轮指标见report.json及trial文件。', '']
    (output / 'summary.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / 'models/Qwen3.5-0.8B-reference')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/qwen35-benchmark')
    parser.add_argument('--backends', nargs='+', choices=['reference', 'flash'], default=['reference', 'flash'])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--dtype', choices=['float32', 'float16', 'bfloat16'], default='bfloat16')
    parser.add_argument('--prompt-lengths', type=int, nargs='+', default=[32, 96])
    parser.add_argument('--num-requests', type=int, default=2)
    parser.add_argument('--max-new-tokens', type=int, default=8)
    parser.add_argument('--max-requests', type=int, default=2)
    parser.add_argument('--max-num-seqs', type=int, default=2)
    parser.add_argument('--prefill-budget', type=int, default=32)
    parser.add_argument('--cache-budget-mib', type=int)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--cpu-threads', type=int, default=1)
    parser.add_argument('--no-batching', action='store_true', help='关闭批量前向，对照旧逐请求路径')
    parser.add_argument('--padded-batching', action='store_true', help='对照旧padding batch')
    parser.add_argument('--no-fused-projections', action='store_true')
    parser.add_argument('--worker-input', help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_input:
        if not args.worker_output:
            parser.error('worker需要输出路径')
        worker(args.worker_input, args.worker_output)
        return
    if min(args.prompt_lengths + [args.num_requests, args.max_new_tokens, args.max_requests,
                                   args.max_num_seqs, args.prefill_budget, args.repeat, args.cpu_threads]) <= 0 or args.warmup < 1:
        parser.error('长度、容量、重复次数和预热次数必须为正')
    if args.cache_budget_mib is not None and args.cache_budget_mib <= 0:
        parser.error('缓存预算必须为正')
    if 'flash' in args.backends and (not args.device.startswith('cuda') or args.dtype == 'float32'):
        parser.error('Flash需要CUDA FP16/BF16')
    if len(set(args.backends)) != len(args.backends):
        parser.error('后端不能重复')
    if args.output.exists():
        parser.error('输出目录已存在，请指定新目录')
    model = args.model.resolve()
    raw = json.loads((model / 'config.json').read_text())
    config = raw.get('text_config', raw)
    prompts = make_prompts(config['vocab_size'], args.prompt_lengths, args.num_requests, args.seed)
    max_len = max(map(len, prompts)) + args.max_new_tokens
    if max_len > config['max_position_embeddings']:
        parser.error('输入加生成长度超过模型位置上限')
    cfg = {
        'model': str(model), 'device': args.device, 'dtype': args.dtype, 'seed': args.seed,
        'cpu_threads': args.cpu_threads, 'prompts': prompts, 'max_new_tokens': args.max_new_tokens,
        'max_requests': args.max_requests, 'max_num_seqs': args.max_num_seqs,
        'max_model_len': max_len, 'prefill_budget': args.prefill_budget,
        'cache_budget_bytes': None if args.cache_budget_mib is None else args.cache_budget_mib * 2**20,
        'warmup': args.warmup,
        'batching': not args.no_batching,
        'packed_batching': not args.padded_batching,
        'fused_projections': not args.no_fused_projections,
    }
    args.output.mkdir(parents=True)
    (args.output / 'workload.json').write_text(json.dumps(cfg, indent=2) + '\n')
    metadata = {**source_fingerprint(),
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'command': sys.argv, 'config_sha256': hashlib.sha256((model / 'config.json').read_bytes()).hexdigest(),
                'checkpoint_files': [{'name': p.name, 'size_bytes': p.stat().st_size}
                                     for p in sorted(model.glob('*.safetensors'))],
                'weight_identity_note': '记录配置hash和权重文件大小；未对整个检查点计算内容hash'}
    trials = []
    for repeat in range(args.repeat):
        order = args.backends if repeat % 2 == 0 else list(reversed(args.backends))
        for backend in order:
            prefix = args.output / f'trial-{repeat:02d}-{backend}'
            payload = prefix.with_suffix('.input.json')
            result_path = prefix.with_suffix('.json')
            payload.write_text(json.dumps({**cfg, 'backend': backend, 'repeat': repeat}, indent=2) + '\n')
            print(f'测量 repeat={repeat} backend={backend}（独立进程，warmup={args.warmup}）', flush=True)
            with prefix.with_suffix('.log').open('w') as log:
                completed = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                           '--worker-input', str(payload.resolve()), '--worker-output', str(result_path.resolve())],
                                          cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            if completed.returncode:
                raise RuntimeError(f'worker失败，见{prefix.with_suffix(".log")}\n'
                                   + prefix.with_suffix('.log').read_text()[-3000:])
            trials.append(json.loads(result_path.read_text()))
    report = {'schema_version': 1, 'metadata': metadata, 'workload': cfg,
              'summary': summarize_trials(trials), 'trials': trials,
              'timing_scope': '离线step级同步壁钟时间；含排队和观测开销，不含加载/预热/分词/网络'}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    write_summary(args.output, report)
    print((args.output / 'summary.md').read_text(), flush=True)
    print(f'完整结果：{args.output / "report.json"}')


if __name__ == '__main__':
    main()
