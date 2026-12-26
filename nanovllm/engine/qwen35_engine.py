"""单卡Qwen3.5参考请求循环；独立于原Qwen3的LLMEngine。"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from nanovllm.engine.qwen35_executor import Qwen35RequestExecutor
from nanovllm.engine.qwen35_cache import (
    Qwen35CacheLayout,
    Qwen35CachePlan,
    Qwen35LinearStatePool,
)
from nanovllm.engine.qwen35_scheduler import Qwen35Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.qwen35_multimodal import (
    Qwen35ImageProcessor,
    Qwen35MultimodalInput,
)


class Qwen35Engine:
    def __init__(
        self,
        model,
        tokenizer=None,
        *,
        max_requests=8,
        max_num_seqs=8,
        max_num_batched_tokens=512,
        max_model_len=None,
        greedy=False,
        eos_token_id=None,
        use_state_pool=True,
        cache_budget_bytes=None,
        gpu_memory_utilization=None,
        use_paged_kv=False,
        attention_backend="reference",
        batching=True,
        fused_projections=True,
        packed_batching=True,
        compression=None,
        cuda_graph=False,
    ):
        self.model = model
        if fused_projections:
            from nanovllm.layers.qwen35_packed_linear import fuse_projections

            fuse_projections(model)
        self.tokenizer = tokenizer
        self.max_model_len = min(
            model.config.max_position_embeddings
            if max_model_len is None
            else max_model_len,
            model.config.max_position_embeddings,
        )
        if self.max_model_len <= 0:
            raise ValueError("模型长度上限必须为正数")
        if cache_budget_bytes is not None and not use_state_pool:
            raise ValueError("缓存预算需要启用状态池")
        if use_paged_kv and not use_state_pool:
            raise ValueError("分页KV需要启用混合状态池")
        weight = model.model.embed_tokens.weight
        if attention_backend not in ("reference", "flash"):
            raise ValueError("未知Attention后端")
        if attention_backend == "flash":
            if (
                not use_paged_kv
                or weight.device.type != "cuda"
                or weight.dtype not in (torch.float16, torch.bfloat16)
                or model.config.head_dim % 8
                or not 0 < model.config.head_dim <= 256
                or "full_attention" not in model.config.layer_types
            ):
                raise ValueError(
                    "Flash后端需要分页KV、CUDA FP16/BF16及合法Full Attention头维度"
                )
        from nanovllm.engine.qwen35_compression import Compression

        if isinstance(compression, dict):
            compression = Compression(**compression)
        if compression is not None and not (
            isinstance(compression, Compression)
            and use_paged_kv
            and batching
            and packed_batching
            and "full_attention" in model.config.layer_types
        ):
            raise ValueError("压缩需要分页KV及packed批量")
        if (
            compression
            and compression.backend == "triton"
            and weight.device.type != "cuda"
        ):
            raise ValueError("Triton 压缩需要 CUDA")
        for layer in model.model.layers:
            if layer.layer_type == "full_attention":
                layer.self_attn.compression = compression
        self.gpu_memory_utilization = gpu_memory_utilization
        self.gpu_memory_at_plan = None
        if gpu_memory_utilization is not None:
            if cache_budget_bytes is not None or not use_paged_kv:
                raise ValueError(
                    "自动显存规划需要分页KV，且不能同时指定 cache_budget_bytes"
                )
            from nanovllm.engine.qwen35_memory import plan_gpu_memory

            cache_budget_bytes, self.gpu_memory_at_plan = plan_gpu_memory(
                model, gpu_memory_utilization
            )
        self.cache_plan = Qwen35CachePlan.build(
            Qwen35CacheLayout.from_config(
                getattr(model, "cache_config", model.config), weight.dtype
            ),
            max_requests,
            self.max_model_len,
            cache_budget_bytes,
            compression=compression,
            state_banks=2 if use_state_pool else 1,
        )
        manager = (
            Qwen35LinearStatePool(self.cache_plan, weight.device, paged_kv=use_paged_kv)
            if use_state_pool
            else None
        )
        self.executor = Qwen35RequestExecutor(
            model,
            self.cache_plan.capacity,
            greedy=greedy,
            state_manager=manager,
            attention_backend=attention_backend,
        )
        self.executor.batching = batching
        self.executor.packed = packed_batching
        if cuda_graph:
            if (
                attention_backend != "flash"
                or not batching
                or not packed_batching
                or getattr(model, "tp_size", 1) > 1
            ):
                raise ValueError("CUDA Graph需要单卡packed Flash")
            from nanovllm.engine.qwen35_graph import DecodeGraphs

            self.executor.graphs = DecodeGraphs(model, manager)
        eos = (
            eos_token_id
            if eos_token_id is not None
            else getattr(model.config, "eos_token_id", None)
        )
        eos_ids = () if eos is None else ([eos] if isinstance(eos, int) else eos)
        self.scheduler = Qwen35Scheduler(
            self.executor, max_num_seqs, max_num_batched_tokens, eos_ids
        )
        self.completed = {}
        self.last_step = None
        self._stepping = False
        self._closed = False
        self.image_processor = None
        self.vision_model = None

    @classmethod
    def from_pretrained(
        cls,
        path,
        *,
        device="cuda",
        dtype=torch.bfloat16,
        enable_multimodal=False,
        image_min_pixels=65536,
        image_max_pixels=262144,
        tensor_parallel_size=1,
        distributed_backend=None,
        distributed_timeout=60,
        _tp_rank=None,
        _tp_world_size=1,
        **kwargs,
    ):
        if (
            not isinstance(tensor_parallel_size, int)
            or isinstance(tensor_parallel_size, bool)
            or tensor_parallel_size < 1
        ):
            raise ValueError("tensor_parallel_size需要为正整数")
        if tensor_parallel_size > 1:
            from nanovllm.engine.qwen35_distributed import launch

            return launch(
                cls,
                path,
                device,
                dtype,
                tensor_parallel_size,
                distributed_backend,
                distributed_timeout,
                enable_multimodal,
                image_min_pixels,
                image_max_pixels,
                kwargs,
            )
        if tensor_parallel_size != 1:
            raise ValueError("tensor_parallel_size需要为正整数")
        from transformers import AutoTokenizer

        path = Path(path)
        raw = json.loads((path / "config.json").read_text())
        text = raw.get("text_config", raw)
        if text.get("model_type") != "qwen3_5_text":
            raise ValueError("当前入口仅支持Qwen3.5稠密文本骨干")
        model = Qwen35ForCausalLM(
            SimpleNamespace(**text),
            device="cpu" if _tp_world_size > 1 else device,
            dtype=dtype,
        )
        quant = raw.get("quantization_config") or text.get("quantization_config") or {}
        fp8 = quant.get("quant_method") == "fp8"
        if not fp8:
            loading = model.load_weights(path)
        if _tp_world_size > 1:
            from nanovllm.engine.qwen35_tp import shard_model

            shard_model(model, _tp_rank, _tp_world_size)
        if fp8:
            from nanovllm.models.qwen35_fp8 import load_fp8

            loading = load_fp8(model, path)
        if _tp_world_size > 1:
            model.to(device=device)
            if model.config.tie_word_embeddings:
                model.lm_head.weight = model.model.embed_tokens.weight
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        # 视觉权重只驻留在 rank 0，规划前必须先加载，以免高估可用容量。
        vision_model = image_processor = None
        if enable_multimodal:
            from nanovllm.models.qwen35_vision import Qwen35VisionModel

            vision_config = SimpleNamespace(**raw["vision_config"])
            full_config = SimpleNamespace(**{**raw, "vision_config": vision_config})
            image_processor = Qwen35ImageProcessor.from_pretrained(
                path, tokenizer, full_config, image_min_pixels, image_max_pixels
            )
            vision_model = Qwen35VisionModel(
                vision_config, device=device, dtype=dtype
            ).eval()
            loading = {**loading, "vision": vision_model.load_weights(path)}
        engine = cls(model, tokenizer, **kwargs)
        engine.checkpoint_path = path
        engine.loading_report = loading
        engine.image_processor = image_processor
        engine.vision_model = vision_model
        return engine

    def memory_stats(self, *, reset_peak=False):
        """显式同步并按 rank 返回 CUDA 统计。重置峰值影响本进程所在设备。"""
        from nanovllm.engine.qwen35_memory import memory_snapshot

        self._check_idle_call()
        local = memory_snapshot(self, reset_peak)
        remote = getattr(self.executor, "worker_memory_stats", None)
        return [local] + (remote(reset_peak) if remote else [])

    def cache_stats(self):
        kv = getattr(self.executor.states, "kv_pool", None)
        return {
            **self.cache_plan.summary(),
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "gpu_memory_at_plan": self.gpu_memory_at_plan,
            "pooled": isinstance(self.executor.states, Qwen35LinearStatePool),
            "allocated_linear_pool_bytes": getattr(
                self.executor.states, "allocated_bytes", 0
            ),
            "paged_kv": kv is not None,
            "attention_backend": self.executor.attention_backend,
            "batching": self.executor.batching,
            "packed_batching": self.executor.batching and self.executor.packed,
            "fused_projections": getattr(self.model, "fused_projections", False),
            "vocab_parallel": hasattr(self.model.lm_head, "local_size"),
            "local_vocab_size": self.model.model.embed_tokens.weight.shape[0],
            "vocab_size": self.model.config.vocab_size,
            "communication_protocol": getattr(
                self.executor, "communication_protocol", "in-process"
            ),
            "tensor_parallel_size": getattr(self.model, "tp_size", 1),
            "allocated_kv_pool_bytes": 0 if kv is None else kv.allocated_bytes,
            "kv_total_blocks": 0 if kv is None else kv.num_blocks,
            "kv_used_blocks": 0 if kv is None else kv.num_used_blocks,
            "kv_free_blocks": 0 if kv is None else kv.num_free_blocks,
            "graph_replays": getattr(
                getattr(self.executor, "graphs", None), "replays", 0
            ),
            "kv_peak_blocks_including_staging": 0 if kv is None else kv.peak_blocks,
            "compressions": getattr(
                getattr(self.executor.states, "meter", None), "count", 0
            ),
            "active_slots": self.executor.states.num_active,
            "free_slots": self.executor.states.num_free,
        }

    def _check_idle_call(self):
        if self._closed:
            raise RuntimeError("引擎已经关闭")
        if self._stepping:
            raise RuntimeError("参考引擎不支持在step执行中并发修改请求")

    def _prepare_request(self, prompt, sampling_params):
        multimodal = prompt if isinstance(prompt, Qwen35MultimodalInput) else None
        if multimodal is not None:
            prompt = multimodal.token_ids
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("文本输入需要tokenizer")
            prompt = self.tokenizer.encode(prompt)
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("prompt应为非空文本或token列表")
        if any(
            not isinstance(t, int)
            or isinstance(t, bool)
            or not 0 <= t < self.model.config.vocab_size
            for t in prompt
        ):
            raise ValueError("输入包含无效token ID")
        if (
            not isinstance(sampling_params, SamplingParams)
            or not isinstance(sampling_params.max_tokens, int)
            or isinstance(sampling_params.max_tokens, bool)
            or sampling_params.max_tokens < 1
        ):
            raise ValueError("需要有效采样配置，max_tokens至少为1")
        if (
            not math.isfinite(sampling_params.temperature)
            or sampling_params.temperature <= 1e-10
        ):
            raise ValueError("temperature必须是有限正数；greedy通过引擎开关选择")
        # 保守地为全部输出留出逻辑长度，避免运行到末尾才发现无法继续。
        if len(prompt) + sampling_params.max_tokens > self.max_model_len:
            raise ValueError("prompt长度加生成上限超过max_model_len")
        if multimodal is not None:
            multimodal.validate(
                self.model.config.hidden_size,
                self.model.model.embed_tokens.weight.dtype,
            )
        return multimodal if multimodal is not None else list(prompt)

    def add_request(self, prompt, sampling_params=None):
        self._check_idle_call()
        sampling_params = (
            sampling_params if sampling_params is not None else SamplingParams()
        )
        tokens = self._prepare_request(prompt, sampling_params)
        multimodal = tokens if isinstance(tokens, Qwen35MultimodalInput) else None
        seq = Sequence(
            tokens.token_ids if multimodal is not None else tokens, sampling_params
        )
        if multimodal is not None:
            seq.multimodal_input = multimodal
        self.scheduler.add(seq)
        return seq.seq_id

    @torch.inference_mode()
    def prepare_messages(self, messages, sampling_params=None, enable_thinking=False):
        self._check_idle_call()
        if self.image_processor is None or self.vision_model is None:
            raise ValueError("请使用enable_multimodal=True加载引擎")
        inputs = self.image_processor.encode(messages, enable_thinking=enable_thinking)
        params = (
            sampling_params
            if sampling_params is not None
            else SamplingParams(max_tokens=1)
        )
        # 在运行Vision Encoder前检查逻辑长度；视觉占位符已经展开。
        self._prepare_request(inputs.token_ids, params)
        weight = self.model.model.embed_tokens.weight
        if inputs.pixel_values is not None:
            features = (
                self.vision_model(
                    inputs.pixel_values.to(weight.device), inputs.image_grid_thw
                )
                .cpu()
                .clone()
            )
        else:
            features = torch.empty(
                (0, self.model.config.hidden_size), dtype=weight.dtype
            )
        offsets = torch.tensor(
            [
                i
                for i, token in enumerate(inputs.token_ids)
                if token == self.image_processor.config.image_token_id
            ],
            dtype=torch.long,
        )
        if features.shape != (len(offsets), self.model.config.hidden_size):
            raise ValueError("视觉特征数量或宽度与图片占位token不一致")
        return Qwen35MultimodalInput(
            list(inputs.token_ids),
            inputs.positions.clone(),
            inputs.rope_delta,
            offsets,
            features,
        )

    def add_multimodal_request(
        self, messages, sampling_params=None, enable_thinking=False
    ):
        params = sampling_params if sampling_params is not None else SamplingParams()
        prepared = self.prepare_messages(messages, params, enable_thinking)
        return self.add_request(prepared, params)

    def step(self):
        self._check_idle_call()
        self.last_step = None
        seqs, is_prefill = self.scheduler.schedule()
        if not seqs:
            self.last_step = None
            return [], 0
        count = (
            sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        )
        padded_tokens = (
            len(seqs) * max(seq.num_scheduled_tokens for seq in seqs)
            if self.executor.batching and not self.executor.packed
            else abs(count)
        )
        self._stepping = True
        try:
            try:
                token_ids = self.executor.run(seqs, is_prefill)
            except Exception:
                self.scheduler.abort(seqs)
                raise
            # 在postprocess释放完成请求前采样，避免漏掉单token请求的块占用峰值。
            cache_after_run = self.cache_stats()
            finished = self.scheduler.postprocess(seqs, token_ids, is_prefill)
            self.completed.update((output.seq_id, output) for output in finished)
            self.last_step = {
                "phase": "prefill" if is_prefill else "decode",
                "batch_size": len(seqs),
                "batching": self.executor.batching,
                "padded_tokens": padded_tokens,
                "seq_ids": [seq.seq_id for seq in seqs],
                "scheduled_tokens": abs(count),
                "waiting": [seq.seq_id for seq in self.scheduler.waiting],
                "running": [seq.seq_id for seq in self.scheduler.running],
                "active_state_slots": self.executor.states.num_active,
                "kv_used_blocks": self.cache_stats()["kv_used_blocks"],
                "kv_used_blocks_after_run": cache_after_run["kv_used_blocks"],
                "active_state_slots_after_run": cache_after_run["active_slots"],
            }
            return finished, count
        finally:
            self._stepping = False

    def cancel(self, seq_id):
        self._check_idle_call()
        output = self.scheduler.cancel(seq_id)
        if output is not None:
            self.completed[seq_id] = output
        return output

    def preempt(self, seq_id):
        self._check_idle_call()
        return self.scheduler.preempt(seq_id)

    def is_finished(self):
        return self.scheduler.is_finished()

    def result(self, seq_id, skip_special_tokens=False):
        output = self.completed[seq_id]
        return {
            "seq_id": seq_id,
            "token_ids": list(output.token_ids),
            "text": self.tokenizer.decode(
                output.token_ids, skip_special_tokens=skip_special_tokens
            )
            if self.tokenizer is not None
            else None,
            "finish_reason": output.finish_reason,
        }

    def generate_mtp(self, prompt, max_tokens=16):
        """Independent single-request text prototype. The scheduler must be idle."""
        self._check_idle_call()
        if (
            not self.is_finished()
            or getattr(self.model, "tp_size", 1) != 1
            or not hasattr(self, "checkpoint_path")
        ):
            raise ValueError("MTP需要空闲的单卡本地检查点引擎")
        from nanovllm.engine.qwen35_mtp import DraftHead, speculate

        if not isinstance(prompt, (str, list)):
            raise ValueError("MTP仅支持文本或token ID")
        ids = self._prepare_request(prompt, SamplingParams(max_tokens=max_tokens))
        if not hasattr(self, "draft_head"):
            w = self.model.model.embed_tokens.weight
            self.draft_head = DraftHead(self.model.config, w.device, w.dtype).load(
                self.checkpoint_path
            )
        out = speculate(
            self.model, self.draft_head, ids, max_tokens, self.scheduler.eos_token_ids
        )
        out["text"] = self.tokenizer.decode(out["token_ids"], skip_special_tokens=True)
        return out

    def generate(self, prompts, sampling_params=None):
        self._check_idle_call()
        if not isinstance(prompts, list):
            raise ValueError("prompts应为文本或token列表组成的列表")
        if not self.is_finished():
            raise RuntimeError(
                "同步generate要求先处理完已有请求；动态接入请使用add_request/step"
            )
        params = sampling_params if sampling_params is not None else SamplingParams()
        params = params if isinstance(params, list) else [params] * len(prompts)
        if len(params) != len(prompts):
            raise ValueError("采样配置数量与prompt数量不一致")
        prepared = [
            self._prepare_request(prompt, sp) for prompt, sp in zip(prompts, params)
        ]
        ids = [self.add_request(prompt, sp) for prompt, sp in zip(prepared, params)]
        while not self.is_finished():
            self.step()
        return [self.result(seq_id) for seq_id in ids]

    def close(self):
        if self._closed:
            return
        self._check_idle_call()
        for seq_id in list(self.scheduler.requests):
            self.cancel(seq_id)
        self.executor.close()
        self._closed = True
