# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU equivalence checks for EASYMAGPIE_BATCHED_FEEDBACK against the generic per-request feedback loop."""
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from easymagpie_vllm_omni import batched_feedback, runner as runner_module
from easymagpie_vllm_omni.batched_feedback import gather_rows, store_owned_update
from easymagpie_vllm_omni.easymagpie import EasyMagpieTTSForConditionalGeneration
from easymagpie_vllm_omni.runner import EasyMagpieGPUARModelRunner

NUM_CODEBOOKS = 16
STACKING = 2


def make_model(rows, has_phoneme=True, seed=0):
    generator = torch.Generator().manual_seed(seed)
    model = SimpleNamespace(
        has_postprocess=True,
        has_phoneme=has_phoneme,
        gpu_resident_buffer_keys={"last_audio_codes", "last_phoneme_token", "phoneme_ended"},
        _dec_phoneme_tokens=torch.randint(0, 100, (rows, STACKING), generator=generator),
    )
    model.postprocess = MethodType(EasyMagpieTTSForConditionalGeneration.postprocess, model)
    model.batched_postprocess = MethodType(EasyMagpieTTSForConditionalGeneration.batched_postprocess, model)
    codes = torch.randint(0, 1000, (rows, NUM_CODEBOOKS), generator=generator)
    return model, codes


def make_runner(model, req_ids, counts, present=None):
    runner = EasyMagpieGPUARModelRunner.__new__(EasyMagpieGPUARModelRunner)
    present = req_ids if present is None else present
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    runner.model = model
    runner.requests = {req_id: SimpleNamespace(additional_information_cpu=None) for req_id in present}
    # Pre-existing per-request state must survive the merge untouched.
    runner.model_intermediate_buffer = {req_id: {"decode_offset": index} for index, req_id in enumerate(present)}
    runner.input_batch = SimpleNamespace(req_ids=list(req_ids))
    runner.query_start_loc = SimpleNamespace(cpu=torch.tensor(starts))
    return runner


def run_updates(monkeypatch, enabled, model, codes, req_ids, counts, mm_key="audio_codes", **kwargs):
    monkeypatch.setattr(runner_module, "BATCHED_FEEDBACK", enabled)
    runner = make_runner(model, req_ids, counts, present=kwargs.pop("present", None))
    total = int(np.sum(counts))
    hidden = torch.zeros(codes.shape[0], 8)[:total]
    runner._process_additional_information_updates(
        hidden, {mm_key: codes}, np.asarray(counts, dtype=np.int32), None, **kwargs
    )
    return runner


def assert_same_buffers(reference, batched):
    assert reference.model_intermediate_buffer.keys() == batched.model_intermediate_buffer.keys()
    for req_id, expected in reference.model_intermediate_buffer.items():
        actual = batched.model_intermediate_buffer[req_id]
        assert actual.keys() == expected.keys(), req_id
        for key, value in expected.items():
            if isinstance(value, torch.Tensor):
                assert actual[key].shape == value.shape and actual[key].dtype == value.dtype, (req_id, key)
                assert torch.equal(actual[key], value), (req_id, key)
            else:
                assert actual[key] == value, (req_id, key)
    for req_id, request in reference.requests.items():
        stored = batched.requests[req_id].additional_information_cpu
        assert (request.additional_information_cpu is None) == (stored is None), req_id
        if stored is not None:
            assert stored is batched.model_intermediate_buffer[req_id]


CASES = {
    "pure_decode_64": dict(counts=[1] * 64),
    "mixed_prefill_and_decode": dict(counts=[5, 1, 3, 1, 1, 7]),
    "filtered_subset": dict(counts=[1, 4, 1, 2], req_ids_filter={"r1", "r3"}),
    "zero_scheduled_row": dict(counts=[1, 0, 2, 1]),
    "finished_request": dict(counts=[1, 1, 1], present=["r0", "r2"]),
}


@pytest.mark.parametrize("has_phoneme", [True, False])
@pytest.mark.parametrize("mm_key", ["audio_codes", "model_outputs"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_batched_feedback_matches_generic_loop(monkeypatch, case, mm_key, has_phoneme):
    spec = dict(CASES[case])
    counts = spec.pop("counts")
    req_ids = [f"r{i}" for i in range(len(counts))]
    model, codes = make_model(rows=max(int(np.sum(counts)), 1) + 3, has_phoneme=has_phoneme)
    reference = run_updates(monkeypatch, False, model, codes, req_ids, counts, mm_key=mm_key, **dict(spec))
    batched = run_updates(monkeypatch, True, model, codes, req_ids, counts, mm_key=mm_key, **dict(spec))
    assert any("last_audio_codes" in values for values in reference.model_intermediate_buffer.values())
    assert_same_buffers(reference, batched)


def test_stored_feedback_owns_its_storage(monkeypatch):
    counts = [1, 3, 1, 1]
    req_ids = [f"r{i}" for i in range(len(counts))]
    model, codes = make_model(rows=10)
    batched = run_updates(monkeypatch, True, model, codes, req_ids, counts)
    snapshot = {r: {k: v.clone() for k, v in d.items() if isinstance(v, torch.Tensor)} for r, d in batched.model_intermediate_buffer.items()}
    codes.fill_(-1)  # the next step overwrites both sources in place
    model._dec_phoneme_tokens.fill_(-1)
    for req_id, values in snapshot.items():
        for key, value in values.items():
            assert torch.equal(batched.model_intermediate_buffer[req_id][key], value), (req_id, key)


def test_no_codes_and_no_phonemes_leaves_requests_untouched(monkeypatch):
    model, _ = make_model(rows=4, has_phoneme=False)
    monkeypatch.setattr(runner_module, "BATCHED_FEEDBACK", True)
    runner = make_runner(model, ["r0", "r1"], [1, 1])
    runner._process_additional_information_updates(torch.zeros(2, 8), {}, np.ones(2, dtype=np.int32), None)
    assert runner.model_intermediate_buffer == {"r0": {"decode_offset": 0}, "r1": {"decode_offset": 1}}
    assert all(request.additional_information_cpu is None for request in runner.requests.values())


def test_gather_rows_copies_for_contiguous_and_scattered_rows():
    source = torch.arange(40).reshape(10, 4)
    for rows in ([2, 3, 4], [7], [0, 4, 5, 9], [3, 2]):
        gathered = gather_rows(source, rows)
        assert torch.equal(gathered, source[rows])
        assert gathered.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()


def test_owned_update_matches_generic_store_for_prepared_decode_updates():
    ended = torch.tensor([True, False, True])
    updates = [
        {"decode_offset": 4, "phoneme_ended": ended[0]},
        {"decode_offset": 9, "text_tokens": [1, 2, 3], "phoneme_ended": ended[1]},
        {"decode_offset": 1, "phoneme_ended": ended[2]},
    ]
    model = SimpleNamespace(gpu_resident_buffer_keys={"last_audio_codes", "last_phoneme_token", "phoneme_ended"})
    reference = make_runner(model, ["r0", "r1", "r2"], [1, 1, 1], present=["r0", "r1"])
    owned = make_runner(model, ["r0", "r1", "r2"], [1, 1, 1], present=["r0", "r1"])
    for index, req_id in enumerate(["r0", "r1", "r2"]):
        reference._update_intermediate_buffer(req_id, updates[index])
        store_owned_update(owned.model_intermediate_buffer, owned.requests, req_id, updates[index])
    assert_same_buffers(reference, owned)


def test_owned_update_rejects_nested_values():
    with pytest.raises(ValueError):
        store_owned_update({}, {"r0": SimpleNamespace()}, "r0", {"codes": {"audio": torch.zeros(1)}})


def test_flag_defaults_off(monkeypatch):
    import importlib

    monkeypatch.delenv("EASYMAGPIE_BATCHED_FEEDBACK", raising=False)
    try:
        assert importlib.reload(batched_feedback).BATCHED_FEEDBACK is False
    finally:
        importlib.reload(batched_feedback)
