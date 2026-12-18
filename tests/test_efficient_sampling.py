"""Call bookkeeping of common.efficient_sampling, checked on a stand-in pipeline (no model, CPU only).

    python -m pytest tests/test_efficient_sampling.py      or      python tests/test_efficient_sampling.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import efficient_sampling as es  # noqa: E402

TIMESTEPS = (1.0, 0.7, 0.4, 0.1)


class FakeTransformer:
    transformer_blocks: list = []
    single_transformer_blocks: list = []

    def __init__(self):
        self.calls = 0

    def forward(self, **kwargs):
        self.calls += 1
        return (torch.full((1, 2, 2), float(self.calls)),)


def make(guided: bool, guidance_steps):
    transformer = FakeTransformer()
    pipe = SimpleNamespace(transformer=transformer, do_classifier_free_guidance=guided, num_timesteps=len(TIMESTEPS))
    sampler = es.EfficientSampler(pipe, es.SamplingConfig(guidance_steps=guidance_steps))
    transformer.forward = sampler.forward
    sampler.trace = []
    return transformer, sampler


def generate(transformer, guided: bool):
    """One generation the way the pipeline calls the transformer: conditional, then unconditional."""
    pairs = []
    for t in TIMESTEPS:
        cond = transformer.forward(timestep=torch.tensor([t]))
        uncond = transformer.forward(timestep=torch.tensor([t])) if guided else None
        pairs.append((cond, uncond))
    return pairs


def test_parsing():
    assert es.parse_guidance_steps(None) is None and es.parse_guidance_steps("all") is None
    assert es.parse_guidance_steps("0,1") == (0, 1)
    assert es.parse_input_token_cache(None) == (None, 1) and es.parse_input_token_cache("off") == (None, 1)
    assert es.parse_input_token_cache("image") == ("image", 1)
    assert es.parse_input_token_cache("pass:4") == ("pass", 4)
    for bad in ("1", "2,1", "-1,2"):
        try:
            es.parse_guidance_steps(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    for bad in ("frame", "pass:0", "pass:x"):
        try:
            es.parse_input_token_cache(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    assert not es.SamplingConfig().active and es.SamplingConfig().provenance() is None
    assert es.SamplingConfig(guidance_steps=(0, 1)).provenance() == {"guidance_steps": [0, 1], "input_token_cache": None}


def test_guidance_interval():
    expected = {(0, 4): "CUCUCUCU", (1, 3): "C-CUCUC-", (0, 0): "C-C-C-C-", (0, 1): "CUC-C-C-", (2, 4): "C-C-CUCU"}
    for (lo, hi), pattern in expected.items():
        transformer, sampler = make(True, (lo, hi))
        for _ in range(2):  # two generations: the step counter restarts
            for step, (cond, uncond) in enumerate(generate(transformer, True)):
                if not (lo <= step < hi):  # skipped: the conditional output is returned again
                    assert torch.equal(cond[0], uncond[0])
        trace, branch = [], 0
        for kind in sampler.trace:
            trace.append("-" if kind == "skipped" else "CU"[branch % 2])
            branch += 1
        assert "".join(trace) == pattern * 2, ((lo, hi), "".join(trace))
        report = sampler.report()
        assert report["generations"] == 2
        assert report["skipped_uncond_forwards"] == pattern.count("-") * 2
        assert transformer.calls == (len(pattern) - pattern.count("-")) * 2


def test_unguided_run_is_untouched():
    transformer, sampler = make(False, (0, 1))
    generate(transformer, False)
    assert sampler.trace == ["full_forward"] * len(TIMESTEPS) and sampler.report()["skipped_uncond_forwards"] == 0


def test_default_sampler_is_not_installed():
    pipe = SimpleNamespace(transformer=FakeTransformer())
    forward = pipe.transformer.forward
    assert es.install(pipe, es.SamplingConfig()) is None and pipe.transformer.forward == forward


def test_merge_reports():
    assert es.merge_reports([]) is None and es.merge_reports([None]) is None
    one = {"generation_seconds": 2.0, "transformer_seconds": 1.5, "generations": 3, "skipped_uncond_forwards": 9,
           "forwards": {"cached_forward": {"calls": 4, "seconds": 0.5}}}
    two = {**one, "forwards": {"record_forward": {"calls": 2, "seconds": 1.0}}}
    merged = es.merge_reports([one, None, two])
    assert merged["shards"] == 2 and merged["generations"] == 6 and merged["generation_seconds"] == 4.0
    assert merged["forwards"] == {"cached_forward": {"calls": 4, "seconds": 0.5},
                                  "record_forward": {"calls": 2, "seconds": 1.0}}


def test_front_end_options():
    import argparse
    from common.release_eval import add_sampler_arguments, sampler_options

    parser = argparse.ArgumentParser()
    add_sampler_arguments(parser)
    assert sampler_options(parser, parser.parse_args([])) == ([], "")
    assert sampler_options(parser, parser.parse_args(["--guidance-steps", "all", "--input-token-cache", "off"])) == ([], "")
    command, tag = sampler_options(parser, parser.parse_args(["--guidance-steps", "0,1", "--input-token-cache", "image"]))
    assert command == ["--guidance_steps", "0,1", "--input_token_cache", "image"] and tag == "_guide0-1_cache-image"
    command, tag = sampler_options(parser, parser.parse_args(["--guidance-steps", "0,7", "--input-token-cache", "pass:4"]))
    assert command == ["--guidance_steps", "0,7", "--input_token_cache", "pass:4"] and tag == "_guide0-7_cache-pass4"


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("PASS", name)
