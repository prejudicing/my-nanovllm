# 第十七步：静态图片与文本的多模态推理

本步已经把图片输入接入独立的`Qwen35Engine`，包括图片预处理、自己实现的Vision Encoder、
视觉特征注入、三轴interleaved MRoPE以及后续生成。支持多张静态图片和多轮messages文本历史。
当前仍单卡、逐请求执行；没有视频、音频、跨请求融合batch或原`LLM`公共入口的自动模型分派。

图片resize、归一化和patch重排复用Transformers 5.3.0的慢速`Qwen2VLImageProcessor`，
以便与检查点定义一致。没有用官方完整多模态模型代替我们的推理；官方模型只用于测试对照。
结构与位置语义参考[Transformers Qwen3.5官方说明](https://huggingface.co/docs/transformers/model_doc/qwen3_5)
及本地固定版本的`modeling_qwen3_5.py`。

## 从图片到生成token

```
messages + 本地图片路径/PIL.Image
    ↓ CPU：检查点聊天模板、图片resize/归一化/patch展开
input_ids + pixel_values + image_grid_thw
    ↓ GPU：Vision Encoder + spatial merger
每个图片占位token对应一个hidden_size维视觉向量
    ↓ 把特征复制到CPU，作为请求载荷保存
Qwen35MultimodalInput
    ↓ Scheduler照常分块调度
本轮token embedding中，图片位置替换为对应视觉向量
    ↓ 三轴MRoPE → 混合Decoder → LM Head → 采样
生成下一个文本token，继续decode
```

Vision Encoder只在请求准备阶段运行一次，不会每个prefill分块或decode轮次重复运行。
保存CPU视觉特征是当前教学实现的选择：可避免等待请求长期持有这些GPU张量，
代价是分块时需要把对应特征复制回GPU。尚未优化视觉特征缓存的传输性能。

## 新文件和职责

| 文件 | 内容 |
|---|---|
| `nanovllm/models/qwen35_vision.py` | Conv3D patch embedding、插值位置表、视觉二维RoPE、双向Attention、MLP、空间merger及视觉权重加载 |
| `nanovllm/engine/qwen35_multimodal.py` | messages解析、图片预处理包装、占位符展开、图文三轴位置和请求载荷 |
| `scripts/run_qwen35_multimodal.py` | 可直接运行的图片问答示例 |
| `tests/test_qwen35_multimodal.py` | 视觉/位置参考对照、请求生命周期及真实图文推理测试 |

原有RoPE、Full Attention和文本模型新增三轴位置支持，文本模型也可接收`inputs_embeds`。
执行器根据请求载荷为每个分块构造输入embedding和位置；调度器在完成或取消时释放载荷引用。

## Vision Encoder做什么

以本地0.8B检查点为例，图片被分成16×16 patch，时间patch大小为2。
静态图由预处理器重复帧以满足Conv3D输入，时间网格仍为1；这不表示已经支持视频。

每张图片依次经过：

1. `patch_embed.proj`：把展开的像素patch映射成768维视觉token。
2. 双线性插值的可学习位置表，以及视觉Attention中的二维旋转位置。
3. 12个Vision Block，每层双向Attention后接GELU MLP。
4. `merger`：每2×2个视觉token合并，并投影为文本模型的1024维输入。

不同图片独立计算视觉Attention，禁止图片之间在Vision Encoder里直接读取彼此的patch。
其合并特征之后在语言模型的统一序列中相互关联。

一张256×256图片：

```
原始patch网格： [T=1, H=16, W=16]
视觉patch数量： 256
空间2×2合并后： 64个视觉token
文本占位符：   连续64个<|image_pad|>
视觉向量：     [64, 1024]
```

本步严格加载153个视觉参数。原文本加载器仍会跳过视觉权重，随后专用视觉加载器加载它们；
报告中的text加载记录和vision加载记录应分别看。15个MTP参数仍跳过，未接入投机解码。

## 物理token位置与MRoPE位置不同

图片的每个合并特征都占一个真实token位置，因此KV容量和`num_cached_tokens`继续按实际数量计算。
但MRoPE中的图片位置按时间、高度、宽度三轴构造，不能用一个递增序列代替。

例如一个文本token、2×2图像网格、两个文本token：

```
实际token下标： 0 | 1  2  3  4 | 5 6
T轴位置：      0 | 1  1  1  1 | 3 4
H轴位置：      0 | 1  1  2  2 | 3 4
W轴位置：      0 | 1  2  1  2 | 3 4
```

此时prompt长度为7，但最大MRoPE位置为4，`rope_delta = 4 + 1 - 7 = -2`。
下一个待计算token的物理位置是7，其三轴文本位置都是`7 + (-2) = 5`。
KV仍写入第7个逻辑位置对应的槽位，不能减去这个delta。

位置保存在每个请求的CPU载荷里，decode根据请求自己的delta计算，
不把delta保存在共享模型全局变量中，避免交错请求相互干扰。
Interleaved MRoPE按检查点的`mrope_section`选择T/H/W频率，文本位置三轴相同时退化为原纯文本RoPE。

## 分块、抢占与释放

一个prefill分块可以从图片占位符中间开始或结束。
执行器只选取落入`[start,end)`的视觉特征，写入该分块内正确的embedding位置；
原始图片无需重新编码。后续decode只嵌入新生成的token，采用带delta的位置。

抢占时，两类GPU缓存照常释放，但保留请求的CPU视觉特征和位置。
重新prefill时重建文本embedding、重新注入特征并重算Decoder缓存；不重复运行Vision Encoder。
完成或取消时，请求对多模态载荷的引用被清空。调用方如果另行保存prepared对象，它仍会持有CPU特征。
准备好的载荷应按只读对象使用。

## 使用

先更新独立参考环境，新增的Pillow只安装到该环境：

```
bash scripts/setup_qwen35_reference.sh
```

原来的`.venv`和`pyproject.toml`没有为这次多模态实现新增依赖。

```python
from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.sampling_params import SamplingParams

engine = Qwen35Engine.from_pretrained(
    'models/Qwen3.5-0.8B-reference',
    enable_multimodal=True,
    use_paged_kv=True,
    attention_backend='flash',  # 默认加载BF16；也可使用reference
    max_model_len=512,
    max_requests=1,
    max_num_batched_tokens=32,
    greedy=True,
)
try:
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': '/absolute/path/to/picture.png'},
        {'type': 'text', 'text': 'Describe this image briefly.'},
    ]}]
    seq_id = engine.add_multimodal_request(messages, SamplingParams(max_tokens=32))
    while not engine.is_finished():
        engine.step()
    print(engine.result(seq_id, skip_special_tokens=True)['text'])
finally:
    engine.close()
```

也可先调用`prepare_messages(messages, sampling_params)`获得载荷，
再使用普通`add_request`或`generate([prepared], sampling_params)`。
普通纯文本请求依然可使用同一个引擎，图文请求和文本请求可交错调度。
直接将messages传给原来的`LLM.generate()`尚不支持。

命令行：

```
# 省略--image会使用内存中的红色图片作为可复现示例
.venv-qwen35-ref/bin/python scripts/run_qwen35_multimodal.py \
  --attention-backend flash --max-new-tokens 8 \
  --output artifacts/my-image-demo

# 多张本地图片，--image可重复指定
.venv-qwen35-ref/bin/python scripts/run_qwen35_multimodal.py \
  --image /path/to/a.png --image /path/to/b.png \
  --prompt 'Compare these two images.' --max-model-len 1024
```

API接受本地路径和PIL.Image，不主动下载URL。默认关闭thinking，可在API传`enable_thinking=True`。
图片默认像素预算为65536到262144，可通过`image_min_pixels`和`image_max_pixels`调整。
这是resize预算，不是原图分辨率要求；多图或高分辨率需要同时提高逻辑长度和缓存预算。
视觉编码器是eager参考实现，当前没有专门的视觉高效算子或视觉性能基准。

## 验证结果

- 小配置Vision Encoder的FP32/BF16输出与官方实现对照。
- 多图隔离、权重严格加载、占位数检查、三轴位置与官方`get_rope_index`对照。
- 图片中途分块、decode位置偏移、抢占重算、取消释放、图文与文本交错调度。
- 分块/重算期间Vision Encoder只运行一次。
- 图文请求在reference/flash两个后端上运行。
- 真实0.8B红色图片的FP32视觉特征最大差为0；prefill及后续两轮decode的logits最大绝对差约0.00005674，greedy token一致。

本机BF16实测，红色图片回答“Red”。输入90个token，其中64个视觉token，rope_delta=-56；
prefill预算32时分成32/32/26三段，结束后活跃状态slot和KV块占用归零。
报告保存在`artifacts/qwen35-multimodal-red-bf16`和`artifacts/qwen35-multimodal-red-flash-bf16`。
这些是功能与固定输入对齐验证，不代表完整图像理解能力评测。

本轮完整回归105项测试全部通过。另在Flash BF16路径输入相同大小的蓝色图片，
回答“Blue”，结果位于`artifacts/qwen35-multimodal-blue-flash-bf16/report.json`。
这些色块用例确认图片输入能够影响回答，不构成通用视觉质量分数。

图文端到端延迟应从`prepare_messages`之前计时，包含CPU预处理和Vision Encoder；
前一节合成纯文本性能基准没有覆盖这些步骤，不能直接作为图文性能数据。

后续进展：第十八步已接入批量前向、张量并行与公共LLM入口，见[qwen35-batching-tp-llm.md](qwen35-batching-tp-llm.md)。前文逐请求/独立入口的限制描述的是当时版本；当前默认启用batching，旧基准数据仍按历史版本解释。
