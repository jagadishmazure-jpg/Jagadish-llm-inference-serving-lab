# LLM Inference Serving Lab

By Aventure Cloud.

> **Fictional, offline simulation.** No GPU, model weights, or measured
> timings are involved. This is a discrete-step *model* of an inference
> server: every number is derived from assumptions stated in the code, so
> results are "what this model predicts", never benchmark claims. It is
> **not production software** and nothing is deployed.

## Recruiter summary

Serving an LLM is a queueing and memory problem before it is a modelling
problem. This lab makes the standard trade-offs computable: requests queue,
prefill delays the first token (TTFT), decode emits one token per step per
running request, continuous batching admits new work as slots free while
static batching wastes capacity waiting for the slowest request, and the
KV cache — not just the weights — decides what fits on the GPU.
Quantization (16/8/4-bit) is modelled as a memory-versus-assumed-quality
trade-off, and admission control rejects work the server cannot serve
instead of accepting it and running out of memory.

Proof from a real local run: **20 tests pass**, the demo exits 0, and the
evaluation gate prints `EVALUATION GATE: PASS`. On the 6-request fictional
workload (batch size 3), continuous batching finishes in 72 steps at a
simulated 125.0 tokens/sec versus 102 steps / 88.2 tokens/sec for static
batching, with average TTFT 253 ms under the stated step assumptions.

## Architecture

```
requests (prompt_tokens, output_tokens, arrival_step)
        |
        v
admission control ── queue full -> rejected (backpressure)
                  └─ KV budget: oversized alone -> rejected;
                     would overflow with running batch -> wait
        |
        v
queue ──> batch (max_batch slots)
            static:     batch locked until every request finishes
            continuous: slot refills the step it frees
        |
        per step: prefill ceil(prompt/512) steps, then 1 token/request/step
        |
        v
per-request TTFT + latency, makespan, simulated tokens/sec

memory model: weights = params x bits/8
              KV/token = 2 x layers x kv_heads x head_dim x kv_bytes
              fits_in_memory() / quantization_table() vs a GPU budget
```

## Evaluation

- The gate checks continuous ≤ static makespan, full completion,
  quantization memory ordering, KV growth with tokens, and the empty
  workload absent path.
- Reported metrics mirror real serving dashboards — TTFT, tokens/sec,
  makespan, rejections with reasons — but every value is simulated from
  `PREFILL_TOKENS_PER_STEP = 512` and `STEP_SECONDS = 0.02`.

## Failure modes handled

- Static-batch padding waste: quantified against continuous batching on
  the same workload instead of asserted.
- KV-cache OOM: admission control waits or rejects with a named reason
  (`kv_budget_exceeded`, `queue_full`) rather than crashing mid-batch.
- Queue overflow under burst arrivals: bounded queue with backpressure.
- Invalid inputs: zero/negative token counts, duplicate request IDs,
  non-positive batch size, unsupported quantization bit-widths → rejected.
- Long prompts: TTFT grows with prefill steps, visible per request.

## How to run

Offline, Python standard library only, no network, no deployment:

```bash
python3 -m pytest -q                 # 20 tests
python3 scripts/demo.py              # static vs continuous + memory table
python3 scripts/evaluation_gate.py   # prints EVALUATION GATE: PASS
```

Requires Python 3.11+ and pytest for the tests. The lab code itself has
zero third-party dependencies.

## Honest limits

- A step model, not a server: no real attention, sampling, streaming,
  speculative decoding, prefix caching, or multi-GPU parallelism.
- Decode cost is assumed constant per step regardless of batch size and
  sequence length; real kernels behave differently.
- Quantization quality penalties are assumed labels (0 / 0.005 / 0.03),
  not measured accuracy — the memory arithmetic is exact, the quality
  side is illustrative.
- Single simulated GPU memory budget; no fragmentation or allocator model.

## Built vs planned

| Item | Status |
| --- | --- |
| Queue + static vs continuous batching simulation | Built |
| TTFT / tokens-per-second / makespan metrics | Built |
| KV-cache + weight memory model, quantization table | Built |
| Admission control (KV budget, bounded queue) | Built |
| 20 tests (allowed / reject / absent / bypass) | Built |
| Real model serving (vLLM/TGI), GPU benchmarks, streaming | Planned, not built |
