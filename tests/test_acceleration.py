"""Run with python -m unittest discover -s tests."""

import unittest
from types import SimpleNamespace

import torch

from driverender.acceleration import DiTGraph, configure_dit
from driverender.models import wan_video_dit as wan
from driverender.pipelines.wan_video_driverender import DriveRenderPipeline


def small_dit(device, backend="sdpa"):
    model = wan.WanModel(
        dim=256,
        in_dim=16,
        ffn_dim=512,
        out_dim=16,
        text_dim=64,
        freq_dim=32,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=2,
        num_layers=2,
        attention_backend=backend,
        config={
            "latent_encoder": {
                "use_source_masks": False,
                "use_point_cloud_masks": False,
            }
        },
    )
    return model.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)


def inputs(device, length=5):
    def rand(*shape):
        return torch.randn(1, *shape, device=device, dtype=torch.bfloat16)

    return (
        rand(16, length, 8, 8),
        rand(),
        rand(12, 64),
        rand(16, 3, 8, 8),
        None,
        rand(16, length, 8, 8),
        None,
        rand(length * 16, 6),
        None,
        None,
    )


def prepare(model, args):
    x, t, text, *conditions = args
    return x, t, model.prepare_text(text), *model.prepare_window(x, *conditions)


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    @torch.inference_mode()
    def test_rotary_cache(self):
        model = small_dit("cpu")
        args = inputs("cpu")
        first = model(*args)
        model(*inputs("cpu", 2))
        torch.testing.assert_close(model(*args), first, rtol=0, atol=0)
        self.assertEqual(len(model._rotary_tables), 2)

    @torch.inference_mode()
    def test_last_block_video_queries_match_full_attention(self):
        model = small_dit("cpu").float()
        block = model.blocks[-1]
        x = torch.randn(1, 32, 256)
        text = torch.randn(1, 7, 64)
        kv = model.prepare_text(text)[-1].unbind(0)
        args = (torch.randn(1, 6, 256), None, torch.randn(1, 32, 6), None, None, 0)
        full = block(x, model.text_embedding(text), *args)
        for keep in (slice(0, 8), slice(9, 21)):
            actual = block(x, kv, *args, output_slice=keep)
            torch.testing.assert_close(actual, full[:, keep])

    @torch.inference_mode()
    def test_cached_conditions(self):
        model = small_dit("cpu")
        pipe = DriveRenderPipeline(model, None, None, None)
        calls = []
        for layer in (
            model.text_embedding,
            model.blocks[0].cross_attn.k,
            model.latent_encoder,
        ):
            handle = layer.register_forward_hook(lambda m, *_: calls.append(m))
            self.addCleanup(handle.remove)
        context = model.prepare_text(inputs("cpu")[2])
        history = None
        for _ in range(2):
            args = inputs("cpu")
            out = pipe(
                points=args[5],
                camera=args[7],
                alpha=None,
                motion=None,
                history=history,
                text_kv=context,
                references=None,
                reference_camera=None,
                steps=2,
                sampler="euler",
                seed=0,
            )
            history = out[:, :, -3:]
        self.assertEqual(calls.count(model.text_embedding), 1)
        self.assertEqual(calls.count(model.blocks[0].cross_attn.k), 1)
        self.assertEqual(calls.count(model.latent_encoder), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_rotation(self):
        from driverender.models.fused_rope import fused_rope

        for heads in (12, 40):
            q, k = torch.randn(2, 2, 65, heads * 128, device="cuda").unbind()
            freqs = wan.get_freqs(
                wan.precompute_freqs_cis_3d(128), (5, 1, 5), 3, True, 0, q.device
            )
            factors = torch.view_as_real(freqs).flatten(1).float()
            outputs = fused_rope(q, k, factors)
            for x, result in zip((q, k), outputs, strict=True):
                torch.testing.assert_close(
                    result, wan.rope_apply(x, freqs, heads), rtol=1e-5, atol=1e-6
                )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_compiled_graph(self):
        model = small_dit("cuda")
        pipe = SimpleNamespace(dit=model)
        batches = [inputs("cuda", n) for n in (5, 5, 5, 5, 2, 5)]
        reference = [model(*args) for args in batches]
        configure_dit(pipe, fused_rope=True, compile_dit=True, dit_cuda_graph=True)
        results = [pipe.dit_graph(*prepare(model, args)) for args in batches]
        self.assertIsNotNone(pipe.dit_graph.graph)
        for args, expected, actual in zip(batches, reference, results, strict=True):
            torch.testing.assert_close(actual, model(*args), rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_individual_flags_with_references(self):
        args = list(inputs("cuda"))
        args[-2] = torch.randn(1, 16, 2, 8, 8, device="cuda", dtype=torch.bfloat16)
        args[-1] = torch.randn(1, 32, 6, device="cuda", dtype=torch.bfloat16)
        for option in ("dit_cuda_graph", "compile_dit", "fused_rope"):
            with self.subTest(option=option):
                model = small_dit("cuda")
                expected = model(*args)
                pipe = SimpleNamespace(dit=model)
                configure_dit(pipe, **{option: True})
                if option == "dit_cuda_graph":
                    prepared = prepare(model, args)
                    for _ in range(5):
                        actual = pipe.dit_graph(*prepared)
                    self.assertIsNotNone(pipe.dit_graph.graph)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                else:
                    actual = model(*args)
                    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_auto_attention_graph(self):
        backend = wan.resolve_attention_backend()
        pipe = SimpleNamespace(dit=small_dit("cuda", backend))
        configure_dit(pipe, fused_rope=True, compile_dit=True, dit_cuda_graph=True)
        for _ in range(3):
            args = inputs("cuda")
            x, t, *conditions = prepare(pipe.dit, args)
            for i in range(2):
                result = pipe.dit_graph(x, t, *conditions, reuse_conditions=i > 0)
                expected = pipe.dit.denoise(x, t, *conditions)
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                x, t = result, t + 1
        self.assertIsNotNone(pipe.dit_graph.graph)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    @torch.inference_mode()
    def test_graph_warmup_produces_real_outputs(self):
        class CountCalls:
            calls = 0

            def __call__(self, x):
                self.calls += 1
                return x + 1

        counter = CountCalls()
        graph = DiTGraph(counter)
        inputs = [torch.full((32,), i, device="cuda") for i in range(6)]
        outputs = [graph(x) for x in inputs]
        self.assertEqual(counter.calls, 4)  # Three real steps, then capture.
        for x, y in zip(inputs, outputs, strict=True):
            torch.testing.assert_close(y, x + 1)
