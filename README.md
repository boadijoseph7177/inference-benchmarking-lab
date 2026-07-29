# AI Inference Benchmarking Lab

A personal systems lab for measuring how serving decisions affect ML inference performance.

Built to understand — firsthand — the tradeoffs that papers like vLLM, Orca, and FlashAttention describe.

## Structure

| Folder        | Purpose                                 |
| ------------- | --------------------------------------- |
| `server/`     | Model inference servers (FastAPI)       |
| `benchmarks/` | Scripts that measure server performance |
| `results/`    | Raw CSV output from benchmark runs      |
| `notebooks/`  | Analysis and graphs                     |

## Week-by-week progress

- [x] Week 1: Baseline ResNet-50 server, sequential latency benchmark
- [x] Week 2: Concurrent load benchmark + fixed-batch server, batch/concurrency sweep ([findings](results/week02/FINDINGS.md))
- [ ] Week 3–4: Dynamic batching, fix event-loop blocking during inference
- [ ] Week 5–6: GPU profiling (PyTorch Profiler + Nsight)
- [ ] Week 7–8: BERT / small LLM serving
- [ ] Week 9–10: vLLM / Triton integration
- [ ] Week 11–12: Caching, final writeup

## Running it

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the server (terminal 1)
uvicorn server.model_server:app --reload

# 3. Run the benchmark (terminal 2)
python -m benchmarks.latency_bench --n 50
```

## What I'm measuring and why

**p95 latency** — not mean. Mean lies. p95 means "95% of users see this or better."

**Wall-clock vs server-side timing** — the gap between these is network + serialization overhead. On localhost it's small. Over a real network it dominates. Worth knowing.
