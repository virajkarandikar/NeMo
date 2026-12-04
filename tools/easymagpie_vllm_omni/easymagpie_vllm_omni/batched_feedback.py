# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Batched per-request feedback storage for the EasyMagpie talker runner.

The generic vLLM-Omni loop calls ``postprocess`` once per request and clones every
GPU-resident tensor it returns (``_store_value``), so a 64-request decode step issues
several small copy kernels and Python dispatches per request. With
``EASYMAGPIE_BATCHED_FEEDBACK=1`` the runner gathers every request's feedback row with
one copy per key; each request's buffer then holds a row view of that freshly owned
tensor, so later writes to the model's persistent scratch buffers cannot reach it,
exactly as with a clone.
"""
from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any

import torch

BATCHED_FEEDBACK = os.environ.get("EASYMAGPIE_BATCHED_FEEDBACK", "0") == "1"


def gather_rows(source: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
    """Return a new tensor holding ``source[rows]``; never a view of ``source``.

    Consecutive rows (every pure decode step) use one slice copy and need no index upload.
    """
    count = len(rows)
    first = rows[0]
    if rows[-1] - first == count - 1 and all(rows[i] == first + i for i in range(count)):
        return source[first : first + count].detach().clone()
    index = torch.tensor(rows, dtype=torch.long).to(source.device, non_blocking=True)
    return source.detach().index_select(0, index)


def store_batched_feedback(
    buffer: dict[str, dict[str, Any]],
    requests: Mapping[str, Any],
    req_ids: Sequence[str],
    stacked: Mapping[str, torch.Tensor],
) -> None:
    """Store row ``i`` of every tensor in ``stacked`` as request ``req_ids[i]``'s feedback.

    ``stacked`` tensors must own their storage (see ``gather_rows``). Requests no longer
    present are skipped, as in the generic ``_update_intermediate_buffer``.
    """
    if not stacked:
        return
    for index, req_id in enumerate(req_ids):
        request = requests.get(req_id)
        if request is None:
            continue
        existing = buffer.setdefault(req_id, {})
        for key, values in stacked.items():
            existing[key] = values[index : index + 1]
        request.additional_information_cpu = existing


def store_owned_update(
    buffer: dict[str, dict[str, Any]],
    requests: Mapping[str, Any],
    req_id: str,
    update: Mapping[str, Any],
) -> None:
    """Merge a flat update whose tensors the caller already owns, without cloning them.

    Used for ``prepare_decode_batch`` results: ``decode_offset`` (int), an optional
    ``text_tokens`` list of ints and ``phoneme_ended`` (a row of a fresh tensor).
    """
    request = requests.get(req_id)
    if request is None or not update:
        return
    existing = buffer.setdefault(req_id, {})
    for key, value in update.items():
        if isinstance(value, dict):
            raise ValueError(f"store_owned_update expects a flat update, got a nested value for {key!r}")
        existing[key] = value.detach() if isinstance(value, torch.Tensor) else value
    request.additional_information_cpu = existing
