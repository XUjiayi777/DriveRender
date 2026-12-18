"""Inference-only acceleration for repeated DiT passes and causal VAE chunks."""

import torch


class DiTGraph:
    """Warm up on real denoising steps, then replay one fixed-shape graph."""

    def __init__(self, model):
        self.model = model
        self.signature = None
        self.graph = None
        self.warmup_left = 3

    def __call__(self, *args, reuse_conditions=False):
        signature = tuple(
            None if x is None else (x.shape, x.dtype, x.device) for x in args
        )
        if self.signature is None:
            reuse_conditions = False
            self.signature = signature
            self.stream = torch.cuda.Stream(device=args[0].device)
            self.inputs = tuple(
                None
                if x is None
                else torch.empty_like(x, memory_format=torch.contiguous_format)
                for x in args
            )
        elif self.signature != signature:
            # A short tail must not replace the graph used by subsequent clips.
            return self.model(*args)

        # Only the noisy latent and timestep change within a window.
        count = 2 if reuse_conditions else len(args)
        for dst, src in zip(self.inputs[:count], args[:count], strict=True):
            if dst is not None:
                dst.copy_(src)

        if self.graph is None:
            with torch.cuda.device(args[0].device):
                if self.warmup_left:
                    current = torch.cuda.current_stream()
                    self.stream.wait_stream(current)
                    with torch.cuda.stream(self.stream):
                        result = self.model(*self.inputs)
                    current.wait_stream(self.stream)
                    result.record_stream(current)
                    self.warmup_left -= 1
                    return result

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.stream):
                    self.output = self.model(*self.inputs)
                self.graph = graph
        self.graph.replay()
        # The next denoising step reuses the same output storage.
        return self.output.clone()


def configure_dit(pipe, *, fused_rope=False, compile_dit=False, dit_cuda_graph=False):
    dit = pipe.dit
    if fused_rope:
        from .models.fused_rope import fused_rope as rotate

        dit.fused_rope = True
        for block in dit.blocks:
            block.self_attn.rotate_qk = rotate
    if compile_dit:
        # Compile K/V projection with its normalization to keep the same BF16
        # rounding as in the original compiled block. DiTGraph owns capture.
        options = {"triton.cudagraphs": False}
        for block in dit.blocks:
            attn = block.cross_attn
            attn.project_kv = torch.compile(
                attn.project_kv, dynamic=False, options=options
            )
            block.compile(dynamic=False, options=options)
    if dit_cuda_graph:
        if dit.history_cross_attn:
            raise ValueError("DiT graph capture requires in-sequence history")
        pipe.dit_graph = DiTGraph(dit.denoise)


class VAEGraph:
    """Capture one steady causal chunk. Each new clip gets fresh state."""

    def __init__(self):
        self.calls = 0
        self.graph = None

    def __call__(self, module, x, cache):
        # The head and first regular chunk initialize the causal buffers.
        self.calls += 1
        if self.calls <= 2 or not x.is_cuda:
            return module(x, cache)
        if self.calls == 3:
            self.stream = torch.cuda.Stream(device=x.device)
            self.input = torch.empty_like(x, memory_format=torch.contiguous_format)
            self.input.copy_(x)
            current = torch.cuda.current_stream(x.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                result = module(self.input, cache)
            current.wait_stream(self.stream)
            result.record_stream(current)
            return result

        if x.shape != self.input.shape:
            return module(x, cache)
        self.input.copy_(x)
        if self.graph is None:
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.device(x.device),
                torch.cuda.graph(graph, stream=self.stream),
            ):
                self.output = module(self.input, cache)
            self.graph = graph
        self.graph.replay()
        return self.output.clone()


def configure_vae(vae, *, cuda_graph=True, channels_last=False):
    if channels_last:
        torch.nn.utils.convert_conv3d_weight_memory_format(vae, torch.channels_last_3d)
        torch.nn.utils.convert_conv2d_weight_memory_format(vae, torch.channels_last)
    vae.model.graph_factory = VAEGraph if cuda_graph else None
