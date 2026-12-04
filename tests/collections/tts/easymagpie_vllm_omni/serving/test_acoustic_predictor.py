# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Focused tests for the NemotronTTS v2 architecture adapter."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from easymagpie_vllm_omni.acoustic_predictor import CodecLatentAudioEmbedder  # noqa: E402
from easymagpie_vllm_omni.config import EasyMagpieOmniArch  # noqa: E402


def _v2_arch(**overrides) -> EasyMagpieOmniArch:
    values = dict(
        hidden_dim=4,
        embedding_dim=4,
        audio_embedding_dim=4,
        num_audio_codebooks=2,
        codebook_size=32,
        frame_stacking_factor=1,
        acoustic_predictor_type="acoustic_codes_predictor",
        use_codec_latent_audio_embedding=True,
        codec_num_levels_per_group=[2, 2, 2, 2, 2],
        phoneme_stacking_factor=0,
        phoneme_vocab_size=0,
    )
    values.update(overrides)
    arch = EasyMagpieOmniArch(**values)
    arch.validate()
    return arch


@pytest.mark.unit
def test_codec_latent_audio_embedder_matches_fsq_projection_and_special_rows():
    arch = _v2_arch()
    embedder = CodecLatentAudioEmbedder(arch)
    with torch.no_grad():
        embedder.audio_code_projection.weight.copy_(
            torch.arange(arch.embedding_dim * 10, dtype=torch.float32).reshape(arch.embedding_dim, 10) / 10
        )
        embedder.audio_code_projection.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
        embedder.audio_special_embeddings.weight.zero_()
        embedder.audio_special_embeddings.weight[1].copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))

    regular_codes = torch.tensor([[0, 31]])
    regular_latent = embedder._decode(regular_codes).flatten(start_dim=1)
    expected_regular = torch.nn.functional.linear(
        regular_latent,
        embedder.audio_code_projection.weight,
        embedder.audio_code_projection.bias,
    )
    torch.testing.assert_close(embedder.embed_audio_frame(regular_codes), expected_regular)

    special_codes = torch.tensor([[arch.audio_eos_id, 31]])
    special_latent = embedder._decode(special_codes.clamp(max=arch.codebook_size - 1))
    special_latent[:, 0].zero_()
    expected_special = (
        torch.nn.functional.linear(
            special_latent.flatten(start_dim=1),
            embedder.audio_code_projection.weight,
            embedder.audio_code_projection.bias,
        )
        + embedder.audio_special_embeddings.weight[1]
    )
    torch.testing.assert_close(embedder.embed_audio_frame(special_codes), expected_special)


class _ShiftBlock(torch.nn.Module):
    """Stand-in predictor block: a fixed nonlinear map that records its inputs."""

    def __init__(self, index: int, width: int, num_output_tokens: int = 33) -> None:
        super().__init__()
        self.codebook_indices = (index,)
        self.num_codes = 1
        self.weight = torch.nn.Parameter(torch.randn(width, width) / width)
        self.head = torch.nn.Parameter(torch.randn(width, num_output_tokens))
        self.inputs: list[torch.Tensor] = []

    def forward(self, hidden_states, positions):
        self.inputs.append(hidden_states.clone())
        return torch.tanh(hidden_states @ self.weight) + positions.unsqueeze(-1).to(hidden_states.dtype)

    def compute_logits(self, hidden_states):
        return (hidden_states @ self.head).unsqueeze(1)


def _predictor_with_blocks(arch: EasyMagpieOmniArch, *, seed: int):
    from easymagpie_vllm_omni.acoustic_predictor import EasyMagpieAcousticCodesPredictor

    torch.manual_seed(seed)
    predictor = EasyMagpieAcousticCodesPredictor.__new__(EasyMagpieAcousticCodesPredictor)
    torch.nn.Module.__init__(predictor)
    predictor.arch = arch
    predictor.audio_embedder = CodecLatentAudioEmbedder(arch)
    with torch.no_grad():
        for parameter in predictor.audio_embedder.parameters():
            parameter.normal_()
    predictor.blocks = torch.nn.ModuleList(
        [_ShiftBlock(index, arch.embedding_dim, arch.codebook_size + 1) for index in range(arch.num_audio_codebooks)]
    )
    predictor.num_codebooks = arch.num_audio_codebooks
    predictor._sample_top_k = 5
    return predictor


@pytest.mark.unit
@pytest.mark.parametrize("num_tokens", [1, 7, 67])
def test_prefill_mask_constant_matches_per_row_mask_embedding(monkeypatch, num_tokens):
    import easymagpie_vllm_omni.acoustic_predictor as module

    arch = _v2_arch(num_audio_codebooks=6)
    hidden = torch.randn(num_tokens, arch.embedding_dim)
    positions = torch.arange(num_tokens)

    monkeypatch.setattr(module, "_PREFILL_MASK_CONST", False)
    reference = _predictor_with_blocks(arch, seed=3)
    reference.advance(hidden, positions=positions)

    monkeypatch.setattr(module, "_PREFILL_MASK_CONST", True)
    fast = _predictor_with_blocks(arch, seed=3)
    fast.advance(hidden, positions=positions)

    for ref_block, fast_block in zip(reference.blocks, fast.blocks):
        assert len(ref_block.inputs) == len(fast_block.inputs) == 1
        assert torch.equal(ref_block.inputs[0], fast_block.inputs[0])


@pytest.mark.unit
@pytest.mark.parametrize("num_tokens", [1, 7, 67])
def test_codes_loop_without_predict_feeds_same_block_inputs_as_advance(monkeypatch, num_tokens):
    """The compiled prefill path runs ``_codes_loop`` with no sampled rows; it must
    feed every block exactly what ``advance`` feeds it (MASK conditioning)."""
    import easymagpie_vllm_omni.acoustic_predictor as module

    arch = _v2_arch(num_audio_codebooks=6)
    hidden = torch.randn(num_tokens, arch.embedding_dim)
    positions = torch.arange(num_tokens)

    monkeypatch.setattr(module, "_PREFILL_MASK_CONST", False)
    reference = _predictor_with_blocks(arch, seed=5)
    reference.advance(hidden, positions=positions)

    loop = _predictor_with_blocks(arch, seed=5)
    predict = torch.zeros(num_tokens, dtype=torch.bool)
    noise = torch.zeros(num_tokens, arch.num_audio_codebooks, loop._sample_top_k)
    codes = loop._codes_loop(hidden, positions, predict, noise, torch.ones(1))

    assert torch.equal(codes, torch.full_like(codes, arch.mask_token_id))
    for ref_block, loop_block in zip(reference.blocks, loop.blocks):
        assert len(ref_block.inputs) == len(loop_block.inputs) == 1
        assert torch.equal(ref_block.inputs[0], loop_block.inputs[0])


@pytest.mark.unit
def test_codes_loop_samples_only_predicted_rows():
    arch = _v2_arch(num_audio_codebooks=3)
    predictor = _predictor_with_blocks(arch, seed=7)
    predict = torch.tensor([True, False, True])
    noise = torch.zeros(3, arch.num_audio_codebooks, predictor._sample_top_k)
    codes = predictor._codes_loop(torch.randn(3, arch.embedding_dim), torch.arange(3), predict, noise, torch.ones(1))

    assert torch.equal(codes[1], torch.full_like(codes[1], arch.mask_token_id))
    assert bool((codes[predict] != arch.mask_token_id).all())


@pytest.mark.unit
def test_temperature_setter_updates_graph_buffer():
    import easymagpie_vllm_omni.acoustic_predictor as module

    predictor = _predictor_with_blocks(_v2_arch(), seed=1)
    predictor._temperature_buf = torch.zeros(1)
    predictor.temperature = 0.3
    assert predictor.temperature == pytest.approx(0.3)
    assert predictor._temperature_buf.item() == pytest.approx(0.3)
    predictor.temperature = 0.0
    assert predictor.temperature == 0.0
    assert predictor._temperature_buf.item() == pytest.approx(module._MIN_SAMPLING_TEMPERATURE)


@pytest.mark.unit
def test_mamba_autotune_fastpath_uses_settled_config_and_falls_back():
    from easymagpie_vllm_omni.backbone_patches import _install_autotune_fastpath

    class _Config:
        def __init__(self, block):
            self.pre_hook = None
            self.block = block

        def all_kwargs(self):
            return {"BLOCK": self.block}

    class _Kernel:
        def __init__(self):
            self.calls = []

        def run(self, *args, **kwargs):
            self.calls.append((args, kwargs))
            return kwargs["BLOCK"]

    class _Tuner:
        def __init__(self):
            self.fn = _Kernel()
            self.cache = {}
            self.slow_calls = 0

        def run(self, *args, **kwargs):
            self.slow_calls += 1
            config = self.cache.setdefault(("key",), _Config(64))
            return self.fn.run(*args, **kwargs, **config.all_kwargs())

    tuner = _Tuner()
    _install_autotune_fastpath(tuner)
    assert tuner.run(1, x=2) == 64 and tuner.slow_calls == 1  # first call tunes
    assert tuner.run(3, x=4) == 64 and tuner.slow_calls == 1  # settled: fast path
    assert tuner.fn.calls[-1] == ((3,), {"x": 4, "BLOCK": 64})
    tuner.cache[("other",)] = _Config(128)  # a second key: original path again
    tuner.run(5)
    assert tuner.slow_calls == 2
