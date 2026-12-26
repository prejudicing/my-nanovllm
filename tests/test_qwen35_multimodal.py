import json
from pathlib import Path
from types import SimpleNamespace, MethodType
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from nanovllm.engine.qwen35_engine import Qwen35Engine
from nanovllm.engine.qwen35_multimodal import image_positions, Qwen35ImageProcessor, Qwen35MultimodalInput, Qwen35ImageInputs
from nanovllm.layers.qwen35_rope import Qwen35TextRotaryEmbedding
from nanovllm.models.qwen35 import Qwen35ForCausalLM
from nanovllm.models.qwen35_vision import Qwen35VisionModel
from nanovllm.sampling_params import SamplingParams
from test_qwen35_engine import tiny_config

try:
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig, Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5VisionModel, Qwen3_5TextRotaryEmbedding, Qwen3_5Model, Qwen3_5ForConditionalGeneration)
except ImportError:
    Qwen3_5VisionConfig = None
try:
    from PIL import Image
except ImportError:
    Image = None


def vision_config():
    return SimpleNamespace(hidden_size=32, intermediate_size=64, num_heads=4, depth=2,
        patch_size=2, temporal_patch_size=2, in_channels=3, num_position_embeddings=16,
        out_hidden_size=32, spatial_merge_size=2, hidden_act='gelu_pytorch_tanh', deepstack_visual_indexes=[])


def payload():
    ids = [1, 120, 120, 120, 120, 2, 3]
    pos, delta = image_positions(ids, torch.tensor([[1, 4, 4]]), 120, 2)
    return Qwen35MultimodalInput(ids, pos, delta, torch.arange(1, 5), torch.randn(4, 32))


@torch.inference_mode()
def manual_generate(model, prepared, count):
    ids = torch.tensor([prepared.token_ids], device=model.model.embed_tokens.weight.device)
    embeds = model.model.embed_tokens(ids)
    embeds[0, prepared.image_offsets.to(ids.device)] = prepared.image_features.to(ids.device, embeds.dtype)
    result = model(ids, positions=prepared.positions[:, None].to(ids.device), inputs_embeds=embeds)
    tokens = []
    for i in range(count):
        token = result.logits[:, -1].argmax(-1, keepdim=True)
        tokens.append(token.item())
        if i+1 < count:
            position = torch.full((3, 1, 1), len(prepared.token_ids)+i+prepared.rope_delta, device=ids.device)
            result = model(token, positions=position, state=result.state)
    return tokens


class MultimodalSemanticsTests(unittest.TestCase):
    def test_positions_and_decode_offset(self):
        p = payload()
        expected = torch.tensor([[0, 1, 1, 1, 1, 3, 4],
                                 [0, 1, 1, 2, 2, 3, 4],
                                 [0, 1, 2, 1, 2, 3, 4]])
        torch.testing.assert_close(p.positions, expected)
        self.assertEqual(p.rope_delta, -2)
        model = Qwen35ForCausalLM(tiny_config())
        extra = p.model_inputs(model, torch.tensor([[4]]), 7, 8)
        self.assertTrue((extra['positions'] == 5).all())
        with self.assertRaises(ValueError):
            image_positions([1, 120, 2], torch.tensor([[1, 4, 4]]), 120, 2)
        with self.assertRaises(ValueError):
            image_positions([1, 2], torch.tensor([[1, 4, 4]]), 120, 2)

    def test_interleaved_axes_equal_pure_text_when_positions_equal(self):
        rope = Qwen35TextRotaryEmbedding.from_config(tiny_config())
        q, k = torch.randn(1, 7, 2, 16), torch.randn(1, 7, 1, 16)
        p = torch.arange(7)[None]
        a, b = rope(p, q, k), rope(p[None].expand(3, -1, -1), q, k)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_vision_image_isolation_and_invalid_grid(self):
        model = Qwen35VisionModel(vision_config()).eval()
        patches = torch.randn(24, 24)
        grids = torch.tensor([[1, 4, 4], [1, 2, 4]])
        with torch.inference_mode():
            a = model(patches, grids)
            patches[16:] += 10
            b = model(patches, grids)
        self.assertEqual(a.shape, (6, 32))
        torch.testing.assert_close(a[:4], b[:4], rtol=0, atol=0)
        self.assertGreater((a[4:] - b[4:]).abs().max().item(), 0)
        with self.assertRaises(ValueError):
            model(patches, torch.tensor([[2, 2, 6]]))

    def test_visual_weight_names_and_strict_loading(self):
        model = Qwen35VisionModel(vision_config())
        state = {'model.visual.'+name: value for name, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.safetensors'
            save_file(state, path)
            other = Qwen35VisionModel(vision_config())
            self.assertEqual(other.load_weights(tmp)['loaded'], len(state))
            torch.testing.assert_close(other.patch_embed.proj.weight, model.patch_embed.proj.weight)
            state.pop('model.visual.pos_embed.weight')
            save_file(state, path)
            with self.assertRaisesRegex(ValueError, '缺少'):
                other.load_weights(tmp)

    def test_chunked_prefill_preemption_and_finish_release(self):
        torch.manual_seed(0)
        model = Qwen35ForCausalLM(tiny_config()).eval()
        p = payload()
        expected = manual_generate(model, p, 3)
        engine = Qwen35Engine(model, max_requests=2, max_num_batched_tokens=2, greedy=True, use_paged_kv=True)
        try:
            seq_id = engine.add_request(p, SamplingParams(max_tokens=3, ignore_eos=True))
            engine.step()
            seq = engine.scheduler.requests[seq_id]
            self.assertEqual(seq.num_cached_tokens, 2)
            self.assertTrue(engine.preempt(seq_id))
            self.assertIs(seq.multimodal_input, p)
            while not engine.is_finished():
                engine.step()
            self.assertEqual(engine.result(seq_id)['token_ids'], expected)
            self.assertIsNone(seq.multimodal_input)
            self.assertEqual(engine.cache_stats()['kv_used_blocks'], 0)
        finally:
            engine.close()

    def test_encoder_runs_once_and_payload_is_reused_on_preemption(self):
        torch.manual_seed(1)
        engine = Qwen35Engine(Qwen35ForCausalLM(tiny_config()), max_num_batched_tokens=2, greedy=True)
        ids = payload().token_ids
        positions, delta = image_positions(ids, torch.tensor([[1,4,4]]), 120, 2)
        inputs = Qwen35ImageInputs(ids, torch.randn(16,24), torch.tensor([[1,4,4]]), positions, delta)
        engine.vision_model = Qwen35VisionModel(vision_config()).eval()
        engine.image_processor = SimpleNamespace(encode=lambda *args, **kwargs: inputs,
                                                 config=SimpleNamespace(image_token_id=120))
        try:
            with patch.object(engine.vision_model, 'forward', wraps=engine.vision_model.forward) as forward:
                seq_id = engine.add_multimodal_request([{'role':'user','content':'test'}], SamplingParams(max_tokens=2))
                engine.step()
                engine.preempt(seq_id)
                while not engine.is_finished():
                    engine.step()
                self.assertEqual(forward.call_count, 1)
        finally:
            engine.close()

    def test_text_and_image_requests_can_interleave_and_cancel(self):
        torch.manual_seed(2)
        engine = Qwen35Engine(Qwen35ForCausalLM(tiny_config()), max_num_batched_tokens=2, greedy=True, use_paged_kv=True)
        try:
            a = engine.add_request(payload(), SamplingParams(max_tokens=2))
            b = engine.add_request([3, 4], SamplingParams(max_tokens=2))
            engine.step()
            seq = engine.scheduler.requests[a]
            engine.cancel(a)
            self.assertIsNone(seq.multimodal_input)
            while not engine.is_finished():
                engine.step()
            self.assertEqual(len(engine.result(b)['token_ids']), 2)
            with self.assertRaises(ValueError):
                engine.prepare_messages([{'role':'user','content':'hello'}])
        finally:
            engine.close()


@unittest.skipIf(Qwen3_5VisionConfig is None, '需要Transformers 5.3参考环境')
class MultimodalReferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_vision_matches_official_fp32_and_bfloat16(self):
        cfg = Qwen3_5VisionConfig(**vars(vision_config()))
        cfg._attn_implementation = 'eager'
        for dtype in (torch.float32, torch.bfloat16):
            own = Qwen35VisionModel(cfg, dtype=dtype).eval()
            ref = Qwen3_5VisionModel(cfg).eval()
            inv_freq = ref.rotary_pos_emb.inv_freq.clone()
            ref = ref.to(dtype)
            ref.rotary_pos_emb.inv_freq = inv_freq
            ref.load_state_dict(own.state_dict())
            patches = torch.randn(24,24,dtype=dtype)
            grids = torch.tensor([[1,4,4],[1,2,4]])
            expected = ref(patches, grids).pooler_output
            actual = own(patches, grids)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5 if dtype==torch.float32 else .01)

    @torch.inference_mode()
    def test_positions_and_interleaved_rope_match_official(self):
        ids = [1,120,120,120,120,2,120,120,120,120,120,120,3]
        grids = torch.tensor([[1,4,4],[1,4,6]])
        positions, delta = image_positions(ids, grids, 120, 2)
        stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
        stub.get_vision_position_ids = MethodType(Qwen3_5Model.get_vision_position_ids, stub)
        expected, expected_delta = Qwen3_5Model.get_rope_index(stub, torch.tensor([ids]),
            torch.tensor([[int(i==120) for i in ids]]), image_grid_thw=grids)
        torch.testing.assert_close(positions[:,None], expected)
        self.assertEqual(delta, expected_delta.item())
        cfg = Qwen3_5TextConfig(head_dim=256, rope_parameters={'rope_type':'default', 'rope_theta':10000000.,
            'partial_rotary_factor':.25, 'mrope_section':[11,11,10], 'mrope_interleaved':True})
        own, ref = Qwen35TextRotaryEmbedding.from_config(cfg), Qwen3_5TextRotaryEmbedding(cfg)
        for a, b in zip(own.cos_sin(expected, torch.float32), ref(torch.zeros(1,len(ids),2,256), expected)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    @unittest.skipIf(Image is None, '需要Pillow')
    def test_messages_processor_multiple_images_and_video_rejection(self):
        from transformers import AutoTokenizer
        path = Path('models/Qwen3.5-0.8B-reference')
        if not (path/'tokenizer.json').exists():
            self.skipTest('需要本地tokenizer')
        raw = json.loads((path/'config.json').read_text())
        cfg = SimpleNamespace(**{**raw, 'vision_config': SimpleNamespace(**raw['vision_config'])})
        processor = Qwen35ImageProcessor.from_pretrained(path,
            AutoTokenizer.from_pretrained(path,local_files_only=True), cfg, 1024, 4096)
        messages = [{'role':'user','content':[{'type':'image','image':Image.new('RGB',(64,64),'red')},
            {'type':'text','text':'Compare'}, {'type':'image','image':Image.new('RGB',(32,64),'blue')}]}]
        inputs = processor.encode(messages)
        count = int((inputs.image_grid_thw.prod(-1)//4).sum())
        self.assertEqual(inputs.token_ids.count(cfg.image_token_id),count)
        self.assertEqual(len(inputs.image_grid_thw), 2)
        self.assertEqual(inputs.positions.shape,(3,len(inputs.token_ids)))
        with self.assertRaises(ValueError):
            processor.encode([{'role':'user','content':[{'type':'video','path':'ignored.mp4'}]}])

    @torch.inference_mode()
    @unittest.skipIf(Image is None, '需要Pillow')
    def test_real_image_prefill_and_decode_match_official_fp32(self):
        path = Path('models/Qwen3.5-0.8B-reference')
        if not torch.cuda.is_available() or not list(path.glob('*.safetensors')):
            self.skipTest('需要真实检查点及CUDA')
        flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        engine = None
        try:
            engine = Qwen35Engine.from_pretrained(path, dtype=torch.float32, enable_multimodal=True,
                max_requests=1, max_model_len=256, max_num_batched_tokens=256, greedy=True, use_paged_kv=True)
            messages = [{'role':'user','content':[{'type':'image','image':Image.new('RGB',(256,256),'red')},
                {'type':'text','text':'What is the main color of this image? Answer briefly.'}]}]
            inputs = engine.image_processor.encode(messages)
            prepared = engine.prepare_messages(messages, SamplingParams(max_tokens=3,ignore_eos=True))
            seq_id = engine.add_request(prepared, SamplingParams(max_tokens=3,ignore_eos=True))
            ref = Qwen3_5ForConditionalGeneration.from_pretrained(path, local_files_only=True,
                dtype=torch.float32, attn_implementation='eager').cuda().eval()
            pixels = inputs.pixel_values.cuda()
            expected_features = ref.model.visual(pixels, inputs.image_grid_thw.cuda()).pooler_output
            actual_features = engine.vision_model(pixels, inputs.image_grid_thw)
            vision_error = (actual_features-expected_features).abs().max().item()
            torch.testing.assert_close(actual_features,expected_features,atol=3e-5,rtol=1e-4)
            ids = torch.tensor([prepared.token_ids],device='cuda')
            expected = ref(input_ids=ids, pixel_values=pixels, image_grid_thw=inputs.image_grid_thw.cuda(),
                mm_token_type_ids=(ids==engine.image_processor.config.image_token_id).long(), use_cache=True)
            self.assertEqual(ref.model.rope_deltas.item(),prepared.rope_delta)
            max_error = 0.
            for step in range(3):
                seqs, prefill = engine.scheduler.schedule()
                actual = engine.executor.execute(seqs,prefill)
                reference_logits = expected.logits[:,-1]
                max_error=max(max_error,(actual-reference_logits).abs().max().item())
                torch.testing.assert_close(actual,reference_logits,atol=2e-4,rtol=1e-4)
                token = reference_logits.argmax(-1).tolist()
                self.assertEqual(actual.argmax(-1).tolist(),token)
                engine.scheduler.postprocess(seqs,token,prefill)
                if step < 2:
                    expected=ref(input_ids=torch.tensor([token],device='cuda'),past_key_values=expected.past_key_values,use_cache=True)
            self.assertTrue(engine.is_finished())
            self.assertEqual(engine.cache_stats()['kv_used_blocks'],0)
            print(f'\n真实图文FP32: vision_max_abs={vision_error:.8f}, logits_max_abs={max_error:.8f}')
        finally:
            if engine is not None:
                engine.close()
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags

    @torch.inference_mode()
    def test_multimodal_flash_and_reference_generation(self):
        if not torch.cuda.is_available():
            self.skipTest('需要CUDA')
        torch.manual_seed(0)
        model = Qwen35ForCausalLM(tiny_config(),device='cuda',dtype=torch.bfloat16).eval()
        p=payload()
        p=Qwen35MultimodalInput(p.token_ids,p.positions,p.rope_delta,p.image_offsets,p.image_features.bfloat16())
        engines=[Qwen35Engine(model,max_num_batched_tokens=2,greedy=True,use_paged_kv=True,attention_backend=b)
                 for b in ('reference','flash')]
        try:
            results=[e.generate([p],SamplingParams(max_tokens=3,ignore_eos=True)) for e in engines]
            self.assertEqual(results[0][0]['token_ids'],results[1][0]['token_ids'])
        finally:
            for engine in engines:
                engine.close()


if __name__=='__main__':
    unittest.main()
