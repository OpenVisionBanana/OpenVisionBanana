"""Cheaper sampling for legend ensembling with FLUX.2 Klein.

Two changes to the transformer calls of a loaded pipeline, selected per run:

Guidance interval (``--guidance_steps LO,HI``)
    Classifier-free guidance is applied only on denoising steps LO <= step < HI.
    Outside the interval the unconditional evaluation is skipped and the
    conditional prediction is returned in its place, so the pipeline's guidance
    formula yields the conditional prediction. ``0,1`` guides the first step only.

Input-token cache (``--input_token_cache image|pass[:STRIDE]``)
    The tokens of the clean input image are processed in a regular forward once
    and their attention keys and values are recorded in every block. Later
    forwards process only the text and noisy tokens and attend to the recorded
    keys and values. The recorded tokens attend to all tokens, as in the
    unchanged model, so the result is an approximation only because the text,
    the noise and (with a stride above 1) the timestep differ at reuse time.

    ``image``   one recording per denoising step and guidance branch, kept for
                all later generations of the same input image (legend ensembling:
                the first pass records, every later pass reuses)
    ``pass``    recordings live inside one generation; ``pass:4`` records every
                fourth step and reuses it for the three steps that follow

Both are off by default, and a run without them calls the transformer unchanged.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

GUIDANCE_STEPS_HELP = (
    "Apply classifier-free guidance only on denoising steps LO <= step < HI (0-based), e.g. 0,1 for the "
    "first step. Other steps skip the unconditional evaluation. Default: every step."
)
INPUT_TOKEN_CACHE_HELP = (
    "Reuse the attention keys and values of the input-image tokens: 'image' records them once per input "
    "image and denoising step and reuses them in all later passes, 'pass' or 'pass:STRIDE' records them "
    "inside each generation every STRIDE steps. Default: off."
)


@dataclass(frozen=True)
class SamplingConfig:
    guidance_steps: tuple[int, int] | None = None
    cache_scope: str | None = None  # None | "image" | "pass"
    cache_stride: int = 1

    @property
    def active(self) -> bool:
        return self.guidance_steps is not None or self.cache_scope is not None

    def provenance(self) -> dict | None:
        """Recorded in the run configuration; None for the unchanged sampler."""
        if not self.active:
            return None
        return {
            "guidance_steps": list(self.guidance_steps) if self.guidance_steps else None,
            "input_token_cache": None if self.cache_scope is None else {
                "scope": self.cache_scope, "stride": self.cache_stride},
        }


def parse_guidance_steps(value: str | None) -> tuple[int, int] | None:
    if value in (None, "", "all"):
        return None
    try:
        lo, hi = (int(part) for part in value.split(","))
    except ValueError as error:
        raise ValueError(f"--guidance_steps expects LO,HI, got {value!r}") from error
    if lo < 0 or hi < lo:
        raise ValueError(f"--guidance_steps expects 0 <= LO <= HI, got {value!r}")
    return lo, hi


def parse_input_token_cache(value: str | None) -> tuple[str | None, int]:
    if value in (None, "", "off"):
        return None, 1
    scope, _, stride = value.partition(":")
    if scope not in ("image", "pass") or (stride and not stride.isdigit()) or (stride and int(stride) < 1):
        raise ValueError(f"--input_token_cache expects off, image, pass or pass:STRIDE, got {value!r}")
    return scope, int(stride) if stride else 1


def add_arguments(parser) -> None:
    parser.add_argument("--guidance_steps", default=None, metavar="LO,HI", help=GUIDANCE_STEPS_HELP)
    parser.add_argument("--input_token_cache", default=None, metavar="SPEC", help=INPUT_TOKEN_CACHE_HELP)


def config_from_args(args) -> SamplingConfig:
    scope, stride = parse_input_token_cache(getattr(args, "input_token_cache", None))
    return SamplingConfig(parse_guidance_steps(getattr(args, "guidance_steps", None)), scope, stride)


class EfficientSampler:
    """Wraps ``pipe.transformer.forward``; the pipeline supplies the guidance state and step count."""

    def __init__(self, pipe, config: SamplingConfig):
        import diffusers.models.transformers.transformer_flux2 as tf2

        self.pipe = pipe
        self.transformer = pipe.transformer
        self.config = config
        self.orig_forward = self.transformer.forward
        self._tf2 = tf2
        self.n_double = len(self.transformer.transformer_blocks)
        self.n_single = len(self.transformer.single_transformer_blocks)
        # generation bookkeeping
        self.call_idx, self.last_t, self.last_cond = 0, None, None
        # cache state
        self.caches: dict = {}
        self.ref_sig = None
        self.recording, self.rec_layer, self.rec_slice = None, 0, (0, 0)
        # statistics
        self.stats: dict[str, list] = {}
        self.counts = {"images": 0, "generations": 0, "skipped_uncond_forwards": 0}
        self.cache_bytes, self.max_caches = 0, 0
        self.t_first = self.t_last = None
        self.trace: list[str] | None = None  # tests: one entry per transformer call
        if config.cache_scope is not None:
            for block in self.transformer.transformer_blocks:
                block.attn.set_processor(tf2.Flux2KVAttnProcessor())
            for block in self.transformer.single_transformer_blocks:
                block.attn.set_processor(tf2.Flux2KVParallelSelfAttnProcessor())
            self._install_recorder()

    # ---- recording hook --------------------------------------------------
    def _install_recorder(self) -> None:
        """Record the post-RoPE keys and values of the input-image tokens of every block."""
        tf2 = self._tf2
        if getattr(tf2, "_ovb_recorder", None) is None:
            original = tf2.dispatch_attention_fn

            def dispatch(query, key, value, *args, **kwargs):
                sampler = tf2._ovb_recorder["active"]
                if sampler is not None and sampler.recording is not None:
                    index = sampler.rec_layer
                    start, end = sampler.rec_slice
                    cache = sampler.recording
                    layer = (cache.get_double(index) if index < sampler.n_double
                             else cache.get_single(index - sampler.n_double))
                    layer.store(key[:, start:end].clone(), value[:, start:end].clone())
                    sampler.rec_layer += 1
                return original(query, key, value, *args, **kwargs)

            tf2._ovb_recorder = {"active": None, "original": original}
            tf2.dispatch_attention_fn = dispatch

    def clear(self) -> None:
        for cache in self.caches.values():
            cache.clear()
        self.caches = {}

    def reset_cache(self) -> None:
        """Drop every recording, also when the next generation shows the same input image."""
        self.clear()
        self.ref_sig = None

    # ---- wrapped forward ---------------------------------------------------
    def _timed(self, kind, call, cuda):
        import torch

        if cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = call()
        if cuda:
            torch.cuda.synchronize()
        entry = self.stats.setdefault(kind, [0, 0.0])
        entry[0] += 1
        entry[1] += time.perf_counter() - start
        if self.trace is not None:
            self.trace.append(kind)
        return out

    def forward(self, *args, **kwargs):
        if args:
            raise RuntimeError("efficient sampling expects keyword-only transformer calls")
        now = time.time()
        self.t_first = self.t_first or now
        try:
            t = float(kwargs["timestep"].flatten()[0])
            cuda = kwargs["timestep"].device.type == "cuda"  # synchronize only then, for the timings
            branches = 2 if bool(self.pipe.do_classifier_free_guidance) else 1
            total_calls = int(self.pipe.num_timesteps) * branches
            if self.last_t is None or self.call_idx >= total_calls or t > self.last_t + 1e-9:
                self.call_idx = 0
                self.counts["generations"] += 1
                if self.config.cache_scope == "pass":
                    self.clear()
            step, branch = divmod(self.call_idx, branches)
            self.call_idx += 1
            self.last_t = t
            interval = self.config.guidance_steps
            if interval is not None and branches == 2 and branch == 1 and not (interval[0] <= step < interval[1]):
                if self.last_cond is None:
                    raise RuntimeError("guidance interval: unconditional call before any conditional call")
                self.counts["skipped_uncond_forwards"] += 1
                if self.trace is not None:
                    self.trace.append("skipped")
                return self.last_cond
            if self.config.cache_scope is None:
                out = self._timed("full_forward", lambda: self.orig_forward(**kwargs), cuda)
            else:
                out = self._cached_forward(kwargs, step, branch, cuda)
            if branch == 0:
                self.last_cond = out
            return out
        finally:
            self.t_last = time.time()

    def _cached_forward(self, kwargs, step, branch, cuda):
        import torch

        tf2 = self._tf2
        hidden, img_ids = kwargs["hidden_states"], kwargs["img_ids"]
        ids2d = img_ids[0] if img_ids.ndim == 3 else img_ids
        is_ref = ids2d[:, 0] > 0
        n_total = hidden.shape[1]
        n_ref = int(is_ref.sum())
        n_noisy = n_total - n_ref
        if n_ref == 0:
            return self._timed("no_input_forward", lambda: self.orig_forward(**kwargs), cuda)
        if bool(is_ref[:n_noisy].any()) or not bool(is_ref[n_noisy:].all()):
            raise RuntimeError("input-token cache expects the [noisy, input] token layout")
        n_text = kwargs["encoder_hidden_states"].shape[1]
        noisy, ref = hidden[:, :n_noisy], hidden[:, n_noisy:]

        # A new input image invalidates every recording.
        if self.ref_sig is None or self.ref_sig.shape != ref.shape or not torch.equal(self.ref_sig, ref):
            self.clear()
            self.ref_sig = ref.clone()
            self.counts["images"] += 1

        slot = step // self.config.cache_stride
        key = (branch, slot)
        cache = self.caches.get(key)
        if cache is not None and cache.get_double(0).k_ref.shape[0] != hidden.shape[0]:
            cache.clear()
            cache = None
        if cache is not None:
            call = dict(kwargs)
            call["hidden_states"] = noisy
            call["img_ids"] = img_ids[..., :n_noisy, :]
            call["kv_cache"] = cache
            call["kv_cache_mode"] = "cached"
            return self._timed("cached_forward", lambda: self.orig_forward(**call), cuda)

        if self.config.cache_scope == "pass":  # earlier slots are never read again inside a pass
            for old in [k for k in self.caches if k[1] < slot]:
                self.caches.pop(old).clear()
        new_cache = tf2.Flux2KVCache(self.n_double, self.n_single)
        new_cache.num_ref_tokens = n_ref
        self.recording, self.rec_layer = new_cache, 0
        self.rec_slice = (n_text + n_noisy, n_text + n_total)
        tf2._ovb_recorder["active"] = self
        try:
            out = self._timed("record_forward", lambda: self.orig_forward(**kwargs), cuda)
        finally:
            self.recording = None
            tf2._ovb_recorder["active"] = None
        if self.rec_layer != self.n_double + self.n_single:
            raise RuntimeError(f"recorded {self.rec_layer} blocks, expected {self.n_double + self.n_single}")
        self.caches[key] = new_cache
        self.cache_bytes = sum(
            layer.k_ref.numel() * layer.k_ref.element_size() + layer.v_ref.numel() * layer.v_ref.element_size()
            for layer in new_cache.double_block_caches + new_cache.single_block_caches
        )
        self.max_caches = max(self.max_caches, len(self.caches))
        return out

    # ---- reporting ---------------------------------------------------------
    def report(self) -> dict:
        return {
            **(self.config.provenance() or {}),
            "forwards": {
                kind: {"calls": calls, "seconds": round(seconds, 3)}
                for kind, (calls, seconds) in self.stats.items()
            },
            "transformer_seconds": round(sum(seconds for _, seconds in self.stats.values()), 3),
            "generation_seconds": round((self.t_last or 0) - (self.t_first or 0), 1),
            "cache_gb_each": round(self.cache_bytes / 1e9, 3),
            "max_caches_alive": self.max_caches,
            **self.counts,
        }


def merge_reports(reports) -> dict | None:
    """Sum the per-shard reports of one run; None when no shard used the sampler."""
    reports = [report for report in reports if report]
    if not reports:
        return None
    return {
        "shards": len(reports),
        **{key: round(sum(report[key] for report in reports), 3)
           for key in ("generation_seconds", "transformer_seconds", "generations", "skipped_uncond_forwards")},
        "forwards": {
            kind: {field: round(sum(report["forwards"].get(kind, {}).get(field, 0) for report in reports), 3)
                   for field in ("calls", "seconds")}
            for kind in sorted({kind for report in reports for kind in report["forwards"]})
        },
    }


def install(pipe, config: SamplingConfig) -> EfficientSampler | None:
    """Wrap the pipeline's transformer; returns None and changes nothing for the default sampler."""
    if not config.active:
        return None
    if type(pipe).__name__ != "Flux2KleinPipeline":
        raise ValueError("--guidance_steps and --input_token_cache are implemented for FLUX.2 Klein pipelines only")
    if getattr(pipe.transformer, "_efficient_sampler", None) is not None:
        raise RuntimeError("efficient sampling is already installed on this transformer")
    sampler = EfficientSampler(pipe, config)
    pipe.transformer._efficient_sampler = sampler
    pipe.transformer.forward = sampler.forward
    return sampler
