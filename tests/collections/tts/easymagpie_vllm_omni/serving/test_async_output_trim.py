# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU checks: the asynchronous Omni output path must hand vLLM-Omni codes without CUDA-graph padding rows."""
from types import SimpleNamespace

import torch
from easymagpie_vllm_omni import runner as runner_module
from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner, trim_padded_payload_rows
from vllm_omni.utils.mm_outputs import to_payload_element


def padded_payload(scheduled=3, padded=4, codebooks=16):
    codes = torch.arange(padded * codebooks).reshape(padded, codebooks)
    codes[scheduled:] = -7  # graph padding rows
    return {"audio_codes": codes, "codes": {"audio": codes}, "alignment": [torch.ones(2)]}, codes


def test_trim_drops_only_tail_padding_rows():
    payload, codes = padded_payload()
    trimmed = trim_padded_payload_rows(payload, 4, 3)
    assert torch.equal(trimmed["audio_codes"], codes[:3]) and torch.equal(trimmed["codes"]["audio"], codes[:3])
    assert trimmed["alignment"] is payload["alignment"]
    assert trim_padded_payload_rows(payload, 3, 3) is payload  # nothing padded: unchanged
    assert trim_padded_payload_rows(payload, 4, 3)["alignment"][0].shape == (2,)


def test_trimmed_codes_are_sliced_per_request_by_omni():
    """With an empty hidden tensor Omni slices only when rows == scheduled tokens (the async failure)."""
    payload, codes = padded_payload()
    untrimmed = to_payload_element(payload["audio_codes"], idx=1, start=1, end=2, seq_len=0, scheduled_seq_len=3)
    assert untrimmed.shape[0] == 4 and int(untrimmed[-1, 0]) == -7  # the bug: whole batch, padding row last
    trimmed = trim_padded_payload_rows(payload, 4, 3)["audio_codes"]
    request_rows = to_payload_element(trimmed, idx=1, start=1, end=2, seq_len=0, scheduled_seq_len=3)
    assert torch.equal(request_rows, codes[1:2])


def test_runner_trims_only_the_async_snapshot(monkeypatch):
    seen = []
    monkeypatch.setattr(
        runner_module.GPUARModelRunner,
        "_build_omni_model_runner_output_from_snapshot",
        lambda self, **kwargs: seen.append(kwargs["multimodal_outputs"]),
        raising=False,
    )
    runner = EasyMagpieGPUARModelRunner.__new__(EasyMagpieGPUARModelRunner)
    scheduler_output = SimpleNamespace(total_num_scheduled_tokens=3)
    payload, codes = padded_payload()
    runner._build_omni_model_runner_output_from_snapshot(
        hidden_states=torch.zeros(0, 8), scheduler_output=scheduler_output, multimodal_outputs=payload
    )
    runner._build_omni_model_runner_output_from_snapshot(
        hidden_states=torch.zeros(4, 8), scheduler_output=scheduler_output, multimodal_outputs=payload
    )
    assert seen[0]["audio_codes"].shape[0] == 3 and torch.equal(seen[0]["codes"]["audio"], codes[:3])
    assert seen[1] is payload  # synchronous path (real hidden states) is untouched
