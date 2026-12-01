# Cachet

**Send each prompt to the replica that already remembers it.**

Cachet is a small learning proof of concept for KV-cache-aware LLM routing. It reproduces a known
routing idea; it does not claim invention or production readiness.

## The mechanism

vLLM's automatic prefix cache reuses complete token blocks already resident on one replica. Round
robin can spread every prefix across every replica, forcing each bounded cache to retain the whole
working set. Prefix affinity keeps a prefix on one replica so the usable capacity approaches the
sum of the replica caches.

For `N` replicas, per-replica capacity `C`, `P` prefixes and `L` cached tokens per prefix, the
interesting window is:

```text
P × L > C
P × L < N × C
```

Cachet hashes tokenizer-aligned complete blocks onto a consistent-hash ring. When the preferred
replica would exceed `ceil(1.25 × mean outstanding load)`, it walks to the next eligible replica.

```mermaid
flowchart LR
    Load[Load generator] --> Router[Cachet policy]
    Router --> R1[vLLM CPU replica 1]
    Router --> R2[vLLM CPU replica 2]
    R1 --> Metrics[TTFT and cache metrics]
    R2 --> Metrics
    Metrics --> Evidence[Raw JSON and one chart]
```

## Results

`REAL VLLM`, 1 December 2026: Apple M3 Max, 64 GiB unified memory,
`Qwen/Qwen2.5-0.5B-Instruct` bfloat16, vLLM `08c86d2`, no accelerator.

E0 used one CPU replica and roughly 4K-token prompts. Median client TTFT fell from 11.607 seconds
with zero cached tokens to 0.476 seconds with 3,968 cached tokens. This calibrates removable
prefill work; it is not a routing or GPU result. Source:
[`results/e0-2026-12-01.json`](results/e0-2026-12-01.json).

E1 used two shared-CPU replicas, seven OpenMP cores each, a 128 MiB / 10,880-token KV cap per
replica, four 3,968-token prefixes, 0.5 requests/second and the same sequence per policy. Every
seed is shown; the result is **negative**.

| Seed | Policy | Hit ratio | TTFT p50 | TTFT p95 | Throughput |
|---:|---|---:|---:|---:|---:|
| 11 | round robin | 82.91% | 11.540 s | 18.170 s | 0.448 req/s |
| 11 | prefix affinity | 78.89% | 4.886 s | 15.550 s | 0.375 req/s |
| 22 | round robin | 82.91% | 43.194 s | 51.557 s | 0.201 req/s |
| 22 | prefix affinity | 74.46% | 245.911 s | 256.654 s | 0.055 req/s |
| 33 | round robin | 55.94% | 19.831 s | 55.112 s | 0.177 req/s |
| 33 | prefix affinity | 76.87% | 4.058 s | 14.598 s | 0.365 req/s |

![E1 latency and cache-hit evidence](results/e1-2026-12-01.png)

Prefix affinity improved both cache reuse and p50 TTFT only for seed 33. At this offered load,
cold 4K-token prefills saturated the shared CPU; bounded-load spillover split prefixes and seed 22
reached ten outstanding requests. That harmful case is part of the result, not tuned away. Raw
records: [`results/e1-2026-12-01.json`](results/e1-2026-12-01.json). Interpretation:
[`notes/experiments.md`](notes/experiments.md).

## Reproduce

Requirements: macOS on Apple Silicon, Xcode 15.4 or newer, Apple Clang 15 or newer, Python 3.12
and `uv`. vLLM's macOS CPU backend is experimental.

```bash
uv sync --python 3.12
git init .build/vllm
git -C .build/vllm remote add origin https://github.com/vllm-project/vllm.git
git -C .build/vllm fetch --depth 1 origin 08c86d27333cce0d8ac73c587e562394bf1ae0be
git -C .build/vllm checkout --detach FETCH_HEAD
uv pip install --python .venv/bin/python -r .build/vllm/requirements/cpu.txt
uv pip install --python .venv/bin/python -e .build/vllm
```

Start E0:

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_CPU_OMP_THREADS_BIND=0-14 \
  .venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --dtype bfloat16 --enable-prefix-caching \
  --kv-cache-memory-bytes 134217728 --max-model-len 4608 \
  --max-num-seqs 2 --port 8000

.venv/bin/python -m cachet.bench e0 \
  --base-url http://127.0.0.1:8000 --prompt-tokens 4096 \
  --output results/e0-2026-12-01.json
```

For E1, start two servers with the same model flags, adding
`VLLM_SERVER_DEV_MODE=1`; use `VLLM_CPU_OMP_THREADS_BIND=0-6 --port 8001` for the first and
`VLLM_CPU_OMP_THREADS_BIND=8-14 --port 8002` for the second. Then run:

```bash
.venv/bin/python -m cachet.bench e1 \
  --backend replica-1=http://127.0.0.1:8001 \
  --backend replica-2=http://127.0.0.1:8002 \
  --prefix-count 4 --prefix-tokens 3968 --measured-cycles 4 \
  --request-rate 0.5 --seed 11 --seed 22 --seed 33 \
  --kv-cache-memory-bytes 134217728 --kv-cache-capacity-tokens 10880 \
  --output results/e1-2026-12-01.json

.venv/bin/python -m cachet.bench plot-e1 \
  --input results/e1-2026-12-01.json \
  --output results/e1-2026-12-01.png
```

Run the non-streaming proxy against those replicas:

```bash
.venv/bin/python -m cachet.router \
  --backend replica-1=http://127.0.0.1:8001 \
  --backend replica-2=http://127.0.0.1:8002 \
  --policy prefix_affinity --block-size 128 \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --port 8080
```

Tests and lint:

```bash
.venv/bin/python -m pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## Limitations

- Two processes share one CPU and unified-memory system; they are not independent GPU replicas.
- The model is small and the official macOS CPU backend is experimental.
- The measured E1 offered load exceeded this machine's cold-prefill service rate.
- The default policy infers affinity from tokenizer-aligned prompt blocks; it does not maintain an
  exact fleet-wide KV index.
- The proxy supports non-streaming `/v1/completions` only. E1 streamed directly from the selected
  backend to measure client TTFT.
- The fake backend exists only for deterministic tests; its values are never project claims.

See [`docs/LEARNINGS.md`](docs/LEARNINGS.md) and
[`ACKNOWLEDGEMENTS.md`](ACKNOWLEDGEMENTS.md) for design boundaries and prior art.
