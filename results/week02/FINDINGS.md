# Week 2 Findings — Batched Serving vs. Concurrency

## Setup

- Server: `server/model_server_batched.py` — ResNet-50, CPU only (`torch.cuda.is_available() == False` on this machine), `MAX_BATCH_SIZE=8`, `MAX_WAIT_MS=50`.
- Benchmark: `benchmarks/concurrent_bench.py`, fixed `n=50` requests per run, concurrency swept across `c = 1, 2, 4, 8, 16, 32`.
- Raw data: `results/week02/concurrent_c{1,2,4,8,16,32}_n50_20260729_*.csv`.

## Summary

| c  | throughput (req/s) | wall mean (ms) | wall p95 (ms) | server inference mean (ms) | avg queue wait (ms) | avg batch size |
|----|---------------------|-----------------|----------------|------------------------------|------------------------|------------------|
| 1  | 6.61                | 151.1           | 176.7          | 87.6                         | 47.7                   | 1.00             |
| 2  | 8.93                | 220.6           | 317.2          | 157.8                        | 49.0                   | 1.96             |
| 4  | 9.90                | 397.6           | 468.0          | 327.5                        | 53.0                   | 3.88             |
| 8  | 12.08               | 629.2           | 719.8          | 594.7                        | 4.8                    | 7.76             |
| 16 | 11.97               | 1197.1          | 1419.1         | 609.6                        | 4.7                    | 7.76             |
| 32 | 12.06               | 2000.6          | 2695.1         | 604.6                        | 6.2                    | 7.76             |

## Finding 1 — Batching doesn't buy anything on CPU

Week 1's baseline (single image, no batching): inference ≈ 75-80ms.
Batch of 8 here: inference ≈ 600ms — almost exactly 8x. On CPU, a batch-of-8 forward
pass costs about the same as 8 sequential batch-of-1 passes; there's no SIMD/core
parallelism being unlocked the way there would be on a GPU. So at low concurrency
(c=1, c=2), batching is a pure loss: you pay up to `MAX_WAIT_MS` (~50ms, visible in
the "avg queue wait" column) waiting to see if more requests show up, for a batch
that never fills past 1-2 anyway.

## Finding 2 — Throughput saturates at the batch cap; extra concurrency just adds latency

Throughput climbs from 6.6 → 12.1 req/s as concurrency goes 1 → 8, then **flatlines**
at ~12 req/s from c=8 through c=32. Once concurrency reaches `MAX_BATCH_SIZE`, the
server is running back-to-back full batches with ~0 gap — that's the ceiling. There's
only one batch worker and no parallelism across batches, so throwing more concurrent
clients at it past that point doesn't help; it only makes each request wait behind
more full batches before its turn. That shows up directly as wall-clock latency
roughly doubling each time concurrency doubles from 8 → 16 → 32, for zero throughput
gain. This is the classic saturated-queue signature.

## Finding 3 — The server's own timing metrics hide the real wait once the queue backs up

This is the interesting one. Look at request #8 from the c=32 run:

```
request_id, wall_latency_ms, queue_wait_ms, server_total_ms, ..., batch_size
8,          1320.83,         7.65,          637.06,          ..., 8
```

The client measured **1320.83ms** round-trip. The server's own accounting says the
request only spent **637.06ms** total (7.65ms queued + ~629ms of preprocess+inference).
That's a ~683ms gap — almost exactly one full batch's worth of inference time — that
the server has no record of at all.

Why: `model(batch_tensor)` is a synchronous, blocking CPU call sitting inside an
`async def` batch worker on a single-threaded asyncio event loop. While that call is
running (~600-700ms), **the event loop cannot do anything else** — including accepting
new connections or reading the body of a request that already arrived. A request's
`arrival_time` is stamped only once its handler coroutine actually executes past
`await file.read()`, and that can't happen until the event loop is free again. So a
request that was sent by the client during a previous batch's inference sits
invisibly "in flight" — real to the client, unaccounted-for by the server — until
the loop unblocks. `queue_wait_ms` and `server_total_ms` are honest about what they
measure; they just start their clock too late to see this.

**Practical implication for Week 3+:** offloading the blocking `model(...)` call to a
thread pool (`loop.run_in_executor`) or a separate process would keep the event loop
free to accept/parse requests while inference runs, closing most of this gap. Worth
testing directly — rerun the c=16/c=32 sweep after that change and compare the
wall-vs-server_total gap.

## Carrying into Week 3-4 (fixed vs. dynamic batching)

- Fixed batching (`MAX_BATCH_SIZE=8`, `MAX_WAIT_MS=50`) is what's implemented here.
  Dynamic batching (adapting batch size / wait time to current load) is still open —
  Finding 1 suggests it matters most at low concurrency, where fixed batching wastes
  up to 50ms of pure waiting for a batch that never fills.
- Worth re-running this exact sweep on GPU once available, to see whether Finding 1
  (no batching benefit) reverses — it's expected to, since GPU batch throughput
  typically scales sub-linearly with batch size where CPU here scaled ~linearly.
- The event-loop-blocking issue in Finding 3 is arguably more fundamental than the
  batching policy itself and should probably be fixed before tuning batch
  size/wait further, since it distorts every timing measurement taken above `c=8`.
