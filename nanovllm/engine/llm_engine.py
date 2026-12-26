import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


# 推理总入口：连接 tokenizer、请求调度器与 GPU 模型执行器。
class LLMEngine:

    def __init__(self, model, **kwargs):
        # 仅将 Config 中声明的参数传入配置对象。
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        # 请求的逻辑分块大小必须与实际 KV Cache 的物理块大小一致。
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        # 使用 spawn 启动并行进程，避免 fork 继承 CUDA 运行时状态。
        ctx = mp.get_context("spawn")
        # rank 0 在当前进程执行，其余 rank 在子进程中执行模型。
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        # 执行器先加载模型并计算缓存容量，调度器随后使用该容量管理块。
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        # 进程退出时释放共享内存、CUDA Graph 和分布式通信资源。
        atexit.register(self.exit)

    def exit(self):
        if not hasattr(self, 'model_runner'):
            return
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    # 把文本或已有 token ID 包装成 Sequence，加入等待队列。
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        self.scheduler.add(seq)

    # 执行一轮：选择请求 → 模型前向与采样 → 更新请求状态。
    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        # 正数记录 prefill 的实际处理量，负数记录 decode 请求数，供吞吐显示区分阶段。
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        # 只收集本轮刚结束的请求；其他请求会继续参加后续调度。
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        # 单个采样配置可供所有请求共用，也可为每个请求分别提供配置。
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        # 每轮重新调度批次，请求完成后退出队列，等待请求可在后续轮次加入。
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        # 按递增请求 ID 恢复提交顺序；结果包含生成部分，不包含 prompt。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
