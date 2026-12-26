"""统一公共入口：根据本地模型配置选择Qwen3或Qwen3.5引擎。"""

import atexit
import json
from pathlib import Path


class LLM:
    def __init__(self, model, **kwargs):
        config = json.loads((Path(model) / "config.json").read_text())
        self._closed = False
        self._qwen35 = config.get("model_type") in ("qwen3_5", "qwen3_5_text")
        if self._qwen35:
            import torch

            from nanovllm.engine.qwen35_engine import Qwen35Engine

            options = dict(kwargs)
            if options.pop("enforce_eager", None) and options.get("cuda_graph"):
                raise ValueError("enforce_eager 与 cuda_graph 不能同时启用")
            if "gpu_memory_utilization" in options:
                raise ValueError(
                    "Qwen3.5请使用cache_budget_bytes规划缓存；尚未自动估算显存比例"
                )
            if options.pop("kvcache_block_size", 256) != 256:
                raise ValueError("公共Qwen3.5入口当前使用256-token缓存块")
            options.setdefault("max_num_seqs", 8)
            options.setdefault("max_requests", options["max_num_seqs"])
            options.setdefault("max_model_len", 2048)
            options.setdefault("max_num_batched_tokens", 512)
            options.setdefault("use_paged_kv", True)
            options.setdefault("batching", True)
            options.setdefault("enable_multimodal", "vision_config" in config)
            dtype = options.get("dtype", torch.bfloat16)
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype)
                options["dtype"] = dtype
            device = str(options.get("device", "cuda"))
            options.setdefault(
                "attention_backend",
                "flash"
                if device.startswith("cuda")
                and dtype in (torch.float16, torch.bfloat16)
                else "reference",
            )
            self._engine = Qwen35Engine.from_pretrained(model, **options)
        else:
            from nanovllm.engine.llm_engine import LLMEngine

            self._engine = LLMEngine(model, **kwargs)
        atexit.register(self.close)

    def __getattr__(self, name):
        if name == "_engine":
            raise AttributeError(name)
        return getattr(self._engine, name)

    def add_request(self, prompt, sampling_params=None):
        if self._closed:
            raise RuntimeError("LLM已关闭")
        if (
            self._qwen35
            and isinstance(prompt, list)
            and prompt
            and isinstance(prompt[0], dict)
        ):
            return self._engine.add_multimodal_request(prompt, sampling_params)
        if sampling_params is None:
            from nanovllm.sampling_params import SamplingParams

            sampling_params = SamplingParams()
        return self._engine.add_request(prompt, sampling_params)

    def generate(self, prompts, sampling_params=None, use_tqdm=True):
        if self._closed:
            raise RuntimeError("LLM已关闭")
        if not isinstance(prompts, list):
            raise TypeError("prompts需要为列表")
        if self._qwen35:
            from nanovllm.sampling_params import SamplingParams

            if prompts and isinstance(prompts[0], dict):
                prompts = [prompts]
            params = (
                sampling_params if sampling_params is not None else SamplingParams()
            )
            params = params if isinstance(params, list) else [params] * len(prompts)
            if len(params) != len(prompts):
                raise ValueError("采样配置数量与输入数量不一致")
            prepared = [
                self._engine.prepare_messages(p, sp)
                if isinstance(p, list) and p and isinstance(p[0], dict)
                else p
                for p, sp in zip(prompts, params)
            ]
            return self._engine.generate(prepared, params)
        if sampling_params is None:
            from nanovllm.sampling_params import SamplingParams

            sampling_params = SamplingParams()
        return self._engine.generate(prompts, sampling_params, use_tqdm=use_tqdm)

    def step(self):
        if self._closed:
            raise RuntimeError("LLM已关闭")
        outputs, count = self._engine.step()
        if self._qwen35:
            outputs = [(o.seq_id, o.token_ids) for o in outputs]
        return outputs, count

    def close(self):
        if self._closed:
            return
        self._closed = True
        engine = self.__dict__.get("_engine")
        if engine is not None:
            if self._qwen35:
                engine.close()
            else:
                engine.exit()
        atexit.unregister(self.close)

    def exit(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
