# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""vLLM-Omni 0.24 streaming-input compatibility classes.

vLLM-Omni 0.24 no longer merges a resumed request's
``additional_information`` into ``model_intermediate_buffer``. Consequently,
per-chunk EasyMagpie ``text_token`` payloads reach the scheduler but not the
model runner. The custom runner restores the merge performed by 0.21 while
preserving model-generated state such as ``decode_offset`` and ``text_tokens``.
"""
from __future__ import annotations

from typing import Any

import torch
from vllm_omni.engine.serialization import deserialize_additional_information
from vllm_omni.worker import gpu_ar_worker
from vllm_omni.worker.gpu_ar_model_runner import GPUARModelRunner
from vllm_omni.worker.gpu_ar_worker import GPUARWorker
from vllm_omni.worker.gpu_generation_worker import GPUGenerationWorker


def merge_streaming_additional_information(
    cached: dict[str, Any],
    incoming: dict[str, Any],
    accumulated_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Merge one streaming chunk without dropping persistent model state."""
    accumulated_keys = accumulated_keys or set()
    merged = dict(cached)

    for key, value in incoming.items():
        if not isinstance(value, dict):
            merged[key] = value
            continue

        old_value = merged.get(key)
        merged_sub = dict(old_value) if isinstance(old_value, dict) else {}
        for subkey, subvalue in value.items():
            if (key, subkey) in accumulated_keys and isinstance(subvalue, torch.Tensor):
                new_tensor = subvalue.detach().to("cpu").contiguous()
                old_tensor = merged_sub.get(subkey)
                merged_sub[subkey] = new_tensor if old_tensor is None else torch.cat((old_tensor, new_tensor), dim=0)
            else:
                merged_sub[subkey] = subvalue
        merged[key] = merged_sub

    meta = dict(merged.get("meta", {}))
    meta["num_processed_tokens"] = 0
    meta["resumable"] = True
    merged["meta"] = meta
    return merged


from vllm.logger import init_logger

logger = init_logger(__name__)


class EasyMagpieGPUARModelRunner(GPUARModelRunner):
    """GPU AR runner that restores streaming chunk metadata propagation."""

    def _maybe_run_batch_preprocess(self, req_ids: list[str], device: torch.device) -> None:
        """Resolve every single-token decode row once, then let the model batch its decode-buffer updates."""
        super()._maybe_run_batch_preprocess(req_ids, device)
        model = getattr(self, "model", None)
        prepare = getattr(model, "prepare_decode_batch", None)
        if not callable(prepare) or not getattr(model, "_batched_decode_prepare_enabled", False):
            return
        count = len(req_ids)
        counts = getattr(self, "_omni_num_scheduled_tokens_np", None)
        host = self.query_start_loc.cpu
        if counts is None or count == 0 or len(counts) < count or host.numel() < count:
            return
        rows = []
        for index, req_id in enumerate(req_ids):
            request = self.requests.get(req_id)
            prompt = getattr(request, "prompt_token_ids", None)
            if request is None or prompt is None or int(counts[index]) != 1:
                continue
            if int(self.input_batch.num_computed_tokens_cpu[index]) < len(prompt):
                continue
            rows.append((int(host[index]), self.model_intermediate_buffer.get(req_id, {})))
        prepare(rows, device)

    def _update_intermediate_buffer(self, req_id: str, upd: dict) -> None:
        """Keep the keys the model declares GPU-resident on the device.

        vLLM-Omni 0.26 only honours ``gpu_resident_buffer_keys`` for nested updates; top-level tensors such as
        ``last_audio_codes`` and ``last_phoneme_token`` always took a device-to-host copy here and a host-to-device
        copy again in the next step's preprocess, once per request per step.
        """
        if not isinstance(upd, dict) or not upd:
            return
        request = self.requests.get(req_id)
        if request is None:
            return
        gpu_keys = getattr(getattr(self, "model", None), "gpu_resident_buffer_keys", set())
        top_level_gpu_keys = {key for key in gpu_keys if isinstance(key, str)}
        nested_gpu_keys = {key for key in gpu_keys if isinstance(key, tuple) and len(key) == 2}
        existing = self.model_intermediate_buffer.setdefault(req_id, {})
        for key, value in upd.items():
            if isinstance(value, dict):
                existing_sub = existing.setdefault(key, {})
                resident_qualifiers = {qualifier for type_key, qualifier in nested_gpu_keys if type_key == key}
                for qualifier, subvalue in value.items():
                    self._store_value(existing_sub, qualifier, subvalue, resident_qualifiers)
            else:
                self._store_value(existing, key, value, top_level_gpu_keys)
        request.additional_information_cpu = existing

    def _preprocess(self, *args, **kwargs):
        try:
            return super()._preprocess(*args, **kwargs)
        finally:
            clear = getattr(getattr(self, "model", None), "clear_decode_batch", None)
            if callable(clear):
                clear()

    def _update_states(self, scheduler_output, *args, **kwargs):
        result = super()._update_states(scheduler_output, *args, **kwargs)
        observer = getattr(getattr(self, 'model', None), '_timestamp_observer', None)
        if observer is not None:
            observer.discard_requests(scheduler_output.finished_req_ids)
        return result

    def _update_streaming_request(self, req_id, new_req_data):
        payload = getattr(new_req_data, "additional_information", None)
        incoming = deserialize_additional_information(payload)
        if isinstance(incoming, dict) and incoming:
            model = getattr(self, "model", None)
            accumulated_keys = getattr(model, "streaming_accumulated_keys", set())
            cached = self.model_intermediate_buffer.get(req_id, {})
            merged = merge_streaming_additional_information(cached, incoming, accumulated_keys)
            self.model_intermediate_buffer[req_id] = merged
            setattr(self.requests[req_id], "additional_information_cpu", merged)

        return super()._update_streaming_request(req_id, new_req_data)


class EasyMagpieGPUARWorker(GPUARWorker):
    """GPU AR worker that constructs :class:`EasyMagpieGPUARModelRunner`."""

    def init_device(self):
        # GPUARWorker hardcodes its module-level GPUARModelRunner symbol rather
        # than exposing a runner-class hook. Swap it only while the base method
        # constructs this worker's runner; each worker lives in its own process.
        original_runner_cls = gpu_ar_worker.GPUARModelRunner
        gpu_ar_worker.GPUARModelRunner = EasyMagpieGPUARModelRunner
        try:
            return super().init_device()
        finally:
            gpu_ar_worker.GPUARModelRunner = original_runner_cls


class EasyMagpieCodecGPUGenerationWorker(GPUGenerationWorker):
    """Codec worker that finishes CUDA-graph capture before the stage accepts traffic.

    Only active with ``EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS=1``; otherwise identical to the upstream worker.
    """

    def compile_or_warm_up_model(self):
        import os

        result = super().compile_or_warm_up_model()
        if os.environ.get("EASYMAGPIE_VLLM_CODEC_CUDA_GRAPHS", "0").lower() in ("1", "true", "yes", "on"):
            max_batch = int(os.environ.get("EASYMAGPIE_VLLM_CODEC_GRAPH_MAX_BATCH", "32"))
            frames = tuple(int(f) for f in os.environ.get("EASYMAGPIE_VLLM_CODEC_GRAPH_FRAMES", "1,6,8").split(","))
            with torch.inference_mode():
                status = self.model_runner.model.prewarm_codec_graphs(range(1, max_batch + 1), frames)
            logger.info("codec graph prewarm: %s", {k: v for k, v in status.items() if k != "warmed_shapes"})
        return result
