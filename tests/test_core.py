"""Tests: allowed / reject / absent / bypass for every gate. By Aventure Cloud."""
import pytest

from llm_inference_serving.core import (
    InferenceRequest, ModelConfig, fits_in_memory, kv_cache_bytes_per_token,
    kv_cache_gb, quantization_table, run_demo, run_evaluation, simulate,
    weight_memory_gb, _demo_requests,
)


def test_all_requests_complete():
    out = simulate(_demo_requests(), max_batch=3)
    assert out["completed"] == 6 and out["rejected"] == []


def test_continuous_batching_beats_or_matches_static():
    reqs = _demo_requests()
    cont = simulate(reqs, max_batch=3, continuous=True)
    static = simulate(reqs, max_batch=3, continuous=False)
    assert cont["makespan_steps"] <= static["makespan_steps"]
    assert cont["simulated_tokens_per_second"] >= static["simulated_tokens_per_second"]


def test_larger_batch_increases_throughput():
    reqs = _demo_requests()
    small = simulate(reqs, max_batch=1)
    large = simulate(reqs, max_batch=6)
    assert large["makespan_steps"] < small["makespan_steps"]


def test_ttft_includes_prefill_and_queue_wait():
    out = simulate([InferenceRequest("r1", 2048, 5, 0)], max_batch=1)
    # 2048/512 = 4 prefill steps before first token.
    assert out["per_request"]["r1"]["ttft_steps"] == 4
    queued = simulate([InferenceRequest("r1", 128, 20, 0),
                       InferenceRequest("r2", 128, 5, 0)], max_batch=1)
    assert queued["per_request"]["r2"]["ttft_steps"] > queued["per_request"]["r1"]["ttft_steps"]


def test_longer_prompt_means_longer_ttft():
    short = simulate([InferenceRequest("r", 128, 5, 0)])
    long = simulate([InferenceRequest("r", 4096, 5, 0)])
    assert long["avg_ttft_ms"] > short["avg_ttft_ms"]


def test_arrival_time_respected():
    out = simulate([InferenceRequest("r", 128, 5, 10)])
    assert out["per_request"]["r"]["finish_step"] > 10


def test_kv_cache_formula():
    config = ModelConfig(layers=32, kv_heads=8, head_dim=128, kv_bits=16)
    assert kv_cache_bytes_per_token(config) == 2 * 32 * 8 * 128 * 2


def test_kv_cache_scales_linearly_with_tokens():
    config = ModelConfig()
    assert kv_cache_gb(config, 2000) == pytest.approx(2 * kv_cache_gb(config, 1000))


def test_quantized_kv_uses_less_memory():
    fp16 = kv_cache_bytes_per_token(ModelConfig(kv_bits=16))
    int8 = kv_cache_bytes_per_token(ModelConfig(kv_bits=8))
    assert int8 == fp16 // 2


def test_weight_memory_by_bit_width():
    assert weight_memory_gb(ModelConfig(params_billions=7, weight_bits=16)) == pytest.approx(14)
    assert weight_memory_gb(ModelConfig(params_billions=7, weight_bits=4)) == pytest.approx(3.5)


def test_fits_in_memory_gate():
    config = ModelConfig(params_billions=70, weight_bits=16)
    assert fits_in_memory(config, gpu_gb=24, total_tokens=1024)["fits"] is False
    small = ModelConfig(params_billions=7, weight_bits=4)
    assert fits_in_memory(small, gpu_gb=24, total_tokens=32768)["fits"] is True


def test_quantization_table_monotonic_memory():
    rows = quantization_table(ModelConfig(), gpu_gb=24, total_tokens=32768)
    totals = [r["total_gb"] for r in rows]  # 4, 8, 16 bits
    assert totals == sorted(totals)
    assert [r["bits"] for r in rows] == [4, 8, 16]


def test_invalid_bits_rejected():
    with pytest.raises(ValueError):
        ModelConfig(weight_bits=3)
    with pytest.raises(ValueError):
        ModelConfig(kv_bits=32)


def test_invalid_requests_rejected():
    with pytest.raises(ValueError):
        simulate([InferenceRequest("r", 0, 5)])
    with pytest.raises(ValueError):
        simulate([InferenceRequest("r", 128, -1)])
    with pytest.raises(ValueError):
        simulate([InferenceRequest("r", 128, 5), InferenceRequest("r", 128, 5)])


def test_max_batch_validated():
    with pytest.raises(ValueError):
        simulate(_demo_requests(), max_batch=0)


def test_queue_overflow_rejected_backpressure():
    reqs = [InferenceRequest(f"r{i}", 128, 50, 0) for i in range(6)]
    out = simulate(reqs, max_batch=1, max_queue=2)
    assert any(r["reason"] == "queue_full" for r in out["rejected"])
    assert out["completed"] + len(out["rejected"]) == 6


def test_kv_budget_rejects_oversized_single_request():
    big = [InferenceRequest("huge", 500000, 500000, 0)]
    out = simulate(big, max_batch=2, kv_budget_gb=0.01)
    assert out["rejected"][0]["reason"] == "kv_budget_exceeded"
    assert out["completed"] == 0


def test_kv_budget_delays_rather_than_ooms():
    reqs = [InferenceRequest("a", 4096, 20, 0), InferenceRequest("b", 4096, 20, 0)]
    budget = kv_cache_gb(ModelConfig(), 4116) * 1.5  # room for one, not both
    out = simulate(reqs, max_batch=2, kv_budget_gb=budget)
    assert out["completed"] == 2 and out["rejected"] == []


def test_empty_workload_absent_path():
    out = simulate([])
    assert out["completed"] == 0 and out["makespan_steps"] == 0


def test_demo_and_gate():
    demo = run_demo()
    assert demo["continuous_makespan_steps"] <= demo["static_makespan_steps"]
    assert demo["memory_7b_on_24gb"]["fits"] is True
    assert all(ok for _, ok in run_evaluation())
