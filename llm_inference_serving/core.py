"""LLM inference serving: fictional, offline simulation.

By Aventure Cloud.

A discrete-step *model* of an inference server — no GPU, no model weights,
no measured timings. It makes the standard serving trade-offs computable:
queueing, static vs continuous batching, KV-cache memory, and quantization.
Every number is derived from the stated assumptions, so treat results as
"what this model predicts", never as benchmark claims.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

PREFILL_TOKENS_PER_STEP = 512   # assumed prompt-processing rate
STEP_SECONDS = 0.02             # assumed decode-step duration
VALID_BITS = (4, 8, 16)


@dataclass(frozen=True)
class InferenceRequest:
    request_id: str
    prompt_tokens: int
    output_tokens: int
    arrival_step: int = 0


@dataclass(frozen=True)
class ModelConfig:
    params_billions: float = 7.0
    layers: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    weight_bits: int = 16
    kv_bits: int = 16

    def __post_init__(self):
        if self.weight_bits not in VALID_BITS or self.kv_bits not in VALID_BITS:
            raise ValueError(f"bits must be one of {VALID_BITS}")
        if self.params_billions <= 0 or self.layers <= 0:
            raise ValueError("model size must be positive")


def weight_memory_gb(config: ModelConfig) -> float:
    return config.params_billions * 1e9 * config.weight_bits / 8 / 1e9


def kv_cache_bytes_per_token(config: ModelConfig) -> int:
    """2 (K and V) x layers x kv_heads x head_dim x bytes per element."""
    return 2 * config.layers * config.kv_heads * config.head_dim * config.kv_bits // 8


def kv_cache_gb(config: ModelConfig, total_tokens: int) -> float:
    return kv_cache_bytes_per_token(config) * total_tokens / 1e9


def fits_in_memory(config: ModelConfig, gpu_gb: float, total_tokens: int,
                   overhead_gb: float = 1.0) -> dict:
    used = weight_memory_gb(config) + kv_cache_gb(config, total_tokens) + overhead_gb
    return {"weights_gb": round(weight_memory_gb(config), 3),
            "kv_gb": round(kv_cache_gb(config, total_tokens), 3),
            "total_gb": round(used, 3), "gpu_gb": gpu_gb, "fits": used <= gpu_gb}


def quantization_table(config: ModelConfig, gpu_gb: float, total_tokens: int) -> list:
    """Memory per bit-width. Quality penalty is an assumed label, not measured."""
    assumed_penalty = {16: 0.0, 8: 0.005, 4: 0.03}
    rows = []
    for bits in VALID_BITS:
        variant = ModelConfig(config.params_billions, config.layers,
                              config.kv_heads, config.head_dim,
                              weight_bits=bits, kv_bits=bits)
        fit = fits_in_memory(variant, gpu_gb, total_tokens)
        rows.append({"bits": bits, **fit,
                     "assumed_quality_penalty": assumed_penalty[bits]})
    return rows


def _validate(requests: list) -> None:
    seen = set()
    for r in requests:
        if not r.request_id or r.request_id in seen:
            raise ValueError(f"duplicate or empty request id: {r.request_id!r}")
        seen.add(r.request_id)
        if r.prompt_tokens <= 0 or r.output_tokens <= 0:
            raise ValueError(f"{r.request_id}: token counts must be positive")
        if r.arrival_step < 0:
            raise ValueError(f"{r.request_id}: arrival_step must be >= 0")


def simulate(requests: list, *, max_batch: int = 4, continuous: bool = True,
             config: ModelConfig = ModelConfig(), kv_budget_gb: float = None,
             max_queue: int = None) -> dict:
    """Discrete-step decode simulation.

    Each step every running request emits one token. Prefill occupies
    ceil(prompt_tokens / PREFILL_TOKENS_PER_STEP) steps before first token.
    Continuous batching admits a queued request as soon as a slot frees;
    static batching waits until the whole batch finishes (padding waste).
    Admission control rejects requests that would break the KV budget or
    overflow the queue instead of accepting work it cannot serve.
    """
    _validate(requests)
    if max_batch < 1:
        raise ValueError("max_batch must be >= 1")
    pending = sorted(requests, key=lambda r: (r.arrival_step, r.request_id))
    waiting, running, finished, rejected = [], [], {}, []
    step = 0
    batch_locked = False  # static batching: no admission once a batch starts
    # running entries: [request, tokens_done, prefill_steps_left, start_step]
    while pending or waiting or running:
        while pending and pending[0].arrival_step <= step:
            req = pending.pop(0)
            if max_queue is not None and len(waiting) >= max_queue:
                rejected.append({"request_id": req.request_id, "reason": "queue_full"})
            else:
                waiting.append(req)
        can_admit = continuous or not batch_locked
        while waiting and len(running) < max_batch and can_admit:
            req = waiting[0]
            if kv_budget_gb is not None:
                tokens = sum(r.prompt_tokens + r.output_tokens for r, *_ in running)
                tokens += req.prompt_tokens + req.output_tokens
                if kv_cache_gb(config, tokens) > kv_budget_gb and running:
                    break  # wait for space rather than OOM
                if kv_cache_gb(config, tokens) > kv_budget_gb and not running:
                    rejected.append({"request_id": req.request_id,
                                     "reason": "kv_budget_exceeded"})
                    waiting.pop(0)
                    continue
            waiting.pop(0)
            prefill = math.ceil(req.prompt_tokens / PREFILL_TOKENS_PER_STEP)
            running.append([req, 0, prefill, step])
        if not running:
            step = pending[0].arrival_step if pending else step + 1
            continue
        batch_locked = True
        step += 1
        still_running = []
        for req, done, prefill_left, start in running:
            if prefill_left > 0:
                prefill_left -= 1
                if prefill_left == 0:
                    finished.setdefault(req.request_id, {})["ttft_steps"] = step - req.arrival_step
                still_running.append([req, done, prefill_left, start])
                continue
            done += 1
            if done >= req.output_tokens:
                entry = finished.setdefault(req.request_id, {})
                entry.setdefault("ttft_steps", step - req.arrival_step)
                entry["finish_step"] = step
                entry["latency_steps"] = step - req.arrival_step
            else:
                still_running.append([req, done, 0, start])
        running = still_running
        if not running:
            batch_locked = False
    total_output = sum(r.output_tokens for r in requests
                       if r.request_id in finished)
    makespan = max((f["finish_step"] for f in finished.values()), default=0)
    ttfts = [f["ttft_steps"] for f in finished.values()]
    return {
        "mode": "continuous" if continuous else "static",
        "completed": len(finished),
        "rejected": rejected,
        "makespan_steps": makespan,
        "simulated_tokens_per_second": round(
            total_output / (makespan * STEP_SECONDS), 1) if makespan else 0.0,
        "avg_ttft_ms": round(sum(ttfts) / len(ttfts) * STEP_SECONDS * 1000, 1)
        if ttfts else 0.0,
        "per_request": finished,
    }


def _demo_requests() -> list:
    return [InferenceRequest("req-1", 512, 40, 0),
            InferenceRequest("req-2", 256, 10, 0),
            InferenceRequest("req-3", 1024, 25, 0),
            InferenceRequest("req-4", 128, 60, 0),
            InferenceRequest("req-5", 512, 15, 5),
            InferenceRequest("req-6", 256, 30, 5)]


def run_demo() -> dict:
    requests = _demo_requests()
    continuous = simulate(requests, max_batch=3, continuous=True)
    static = simulate(requests, max_batch=3, continuous=False)
    config = ModelConfig()
    return {"scenario": "fictional LLM inference serving simulation",
            "continuous_makespan_steps": continuous["makespan_steps"],
            "static_makespan_steps": static["makespan_steps"],
            "continuous_tokens_per_second": continuous["simulated_tokens_per_second"],
            "static_tokens_per_second": static["simulated_tokens_per_second"],
            "continuous_avg_ttft_ms": continuous["avg_ttft_ms"],
            "kv_bytes_per_token_fp16": kv_cache_bytes_per_token(config),
            "memory_7b_on_24gb": fits_in_memory(config, 24, 32768),
            "quantization": quantization_table(config, 24, 32768)}


def run_evaluation() -> list:
    requests = _demo_requests()
    continuous = simulate(requests, max_batch=3, continuous=True)
    static = simulate(requests, max_batch=3, continuous=False)
    checks = [
        ("continuous batching finishes no later than static",
         continuous["makespan_steps"] <= static["makespan_steps"]),
        ("all demo requests complete", continuous["completed"] == len(requests)),
        ("4-bit weights use less memory than fp16",
         weight_memory_gb(ModelConfig(weight_bits=4))
         < weight_memory_gb(ModelConfig(weight_bits=16))),
        ("kv cache grows with tokens",
         kv_cache_gb(ModelConfig(), 2000) > kv_cache_gb(ModelConfig(), 1000)),
        ("empty workload completes trivially (absent path)",
         simulate([], max_batch=2)["completed"] == 0),
    ]
    return checks
