"""Exact-batch decode graphs. Input banks are snapshots, page reads are indirect."""

from dataclasses import replace
import torch
from nanovllm.layers.qwen35_packed_attention import attention_packed
from nanovllm.layers.qwen35_packed_delta import linear_attention_packed
from nanovllm.layers.qwen35_linear_attention import Qwen35DeltaState
from nanovllm.models.qwen35 import Qwen35ModelState
from nanovllm.models.qwen35_batch import Qwen35BatchOutput


class DecodeGraphs:
    def __init__(self, model, manager):
        self.model, self.manager = model, manager
        self.cache = {}
        self.replays = 0

    def run(self, embeds, positions, states):
        n = len(states)
        # Bound graph-private recurrent workspaces for changing concurrency.
        if n not in self.cache:
            if len(self.cache) >= 2:
                self.cache.pop(next(iter(self.cache)))
            self.cache[n] = _Decode(self.model, self.manager, embeds, positions, states)
        self.replays += 1
        return self.cache[n].run(embeds, positions, states)


class _Decode:
    def __init__(self, model, manager, x, pos, states):
        n = len(states)
        self.x, self.pos = torch.empty_like(x), torch.empty_like(pos)
        self.layout = manager.plan.layout
        # TP 各层行并行的 all_reduce 随图重放。词表 gather 只有 rank 0
        # 需要完整输出，因此整个 LM Head 放在图外，保留单卡原有捕获范围。
        self.head = model.lm_head if getattr(model, "tp_size", 1) > 1 else None
        self.tables = torch.zeros(
            n,
            manager.plan.max_model_len // self.layout.block_size + 1,
            dtype=torch.int32,
            device=x.device,
        )
        self.sizes = torch.empty(n, dtype=torch.int32, device=x.device)
        self.inputs = {
            i: [
                Qwen35DeltaState(
                    torch.empty_like(s.layers[i].conv),
                    torch.empty_like(s.layers[i].recurrent),
                )
                for s in states
            ]
            for i in self.layout.linear_layers
        }
        self.fill(x, pos, states)
        cu = torch.arange(n + 1, device=x.device, dtype=torch.int32)
        owner = torch.arange(n, device=x.device)
        lengths = [1] * n

        def forward():
            h = self.x
            outputs = []
            for i, layer in enumerate(model.model.layers):
                z = layer.input_layernorm(h)
                if i in self.inputs:
                    mixed, new = linear_attention_packed(
                        layer.linear_attn, z, self.inputs[i], lengths, cu, owner
                    )
                else:
                    mixed, new = attention_packed(
                        layer.self_attn,
                        z,
                        self.pos,
                        [s.layers[i] for s in states],
                        lengths,
                        cu,
                        owner,
                        "flash",
                        (self.tables, self.sizes),
                    )
                h = h + mixed
                h = h + layer.mlp(layer.post_attention_layernorm(h))
                outputs.append(new)
            hidden = model.model.norm(h)
            return (hidden if self.head is not None else model.lm_head(hidden)), outputs

        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
        torch.cuda.current_stream().wait_stream(stream)
        if self.head is not None:
            # 只在新批大小首次捕获前对齐两个 rank，等预热的 NCCL 操作全部完成。
            torch.distributed.barrier(device_ids=[x.device.index])
        self.graph = torch.cuda.CUDAGraph()
        # Keep captured inputs alive, including the two constant index vectors.
        self.indices = cu, owner
        with torch.cuda.graph(self.graph, stream=stream):
            self.output, self.outputs = forward()

    def fill(self, x, pos, states):
        self.x.copy_(x)
        self.pos.copy_(pos)
        handles = [s.layers[self.layout.full_layers[0]] for s in states]
        tables = torch.zeros(self.tables.shape, dtype=torch.int32, device="cpu")
        for row, p in enumerate(handles):
            p.pool.validate_handle(p)
            tables[row, : len(p.block_table)] = torch.tensor(
                p.block_table, device="cpu"
            )
        self.tables.copy_(tables)
        self.sizes.copy_(
            torch.tensor(
                [p.num_tokens for p in handles], device="cpu", dtype=torch.int32
            )
        )
        for i, inputs in self.inputs.items():
            for dst, s in zip(inputs, states):
                dst.conv.copy_(s.layers[i].conv)
                dst.recurrent.copy_(s.layers[i].recurrent)

    def run(self, x, pos, states):
        self.fill(x, pos, states)
        self.graph.replay()
        result = []
        for row, s in enumerate(states):
            layers = tuple(
                out[row] if i in self.inputs else replace(out[row], past=s.layers[i])
                for i, out in enumerate(self.outputs)
            )
            result.append(Qwen35ModelState(layers, s.num_tokens + 1))
        logits = self.head(self.output) if self.head is not None else self.output
        return Qwen35BatchOutput(logits, tuple(result))
