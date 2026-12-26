import argparse
import os
from pathlib import Path
from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def main():
    local_model = Path(__file__).resolve().parent / "models" / "Qwen3-0.6B"
    default_model = str(local_model) if local_model.is_dir() else "~/huggingface/Qwen3-0.6B/"
    parser = argparse.ArgumentParser(description="运行 Nano-vLLM 的 Qwen3 示例")
    parser.add_argument("--model", default=default_model, help="本地模型权重目录")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="GPU 显存预算比例")
    parser.add_argument("--max-num-batched-tokens", type=int, default=16384, help="每轮 prefill 的 token 预算")
    args = parser.parse_args()
    path = os.path.expanduser(args.model)
    # 使用与模型权重配套的 tokenizer 编码输入、构造对话格式。
    tokenizer = AutoTokenizer.from_pretrained(path)
    # 先使用单 GPU 并关闭 CUDA Graph，便于跟踪常规执行路径。
    llm = LLM(
        path,
        enforce_eager=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_batched_tokens=args.max_num_batched_tokens,
    )

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "用中文介绍下你自己",
        "list all prime numbers within 100，用中文回答",
    ]
    # 把普通文本包装成模型训练时使用的对话格式，并添加助手回答的起始标记。
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    # 同步生成：全部请求完成后，按输入顺序返回文本和生成的 token ID。
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()
