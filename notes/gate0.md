# Gate 0 — real vLLM automatic prefix caching

Status: passed

## Host

- Run date: 2026-12-01
- OS: macOS 26.7.3 (25G342), arm64
- Chip: Apple M3 Max
- Memory: 64 GiB unified memory
- Project Python: 3.12.16 (managed by uv)
- System Python: 3.15.2
- uv: 0.13.6
- Xcode: `/Applications/Xcode.app/Contents/Developer`
- Apple Clang: 21.0.0 (clang-2100.1.1.101)
- vLLM: `0.1.dev1+g08c86d273.cpu`, commit
  `08c86d27333cce0d8ac73c587e562394bf1ae0be`
- PyTorch: 2.14.0
- Transformers: 5.24.1
- Model: `Qwen/Qwen2.5-0.5B-Instruct`, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`, bfloat16

## Build and serve

The source build followed the official macOS CPU instructions:

```bash
git clone --depth 1 https://github.com/vllm-project/vllm.git .build/vllm
uv pip install --python .venv/bin/python -r .build/vllm/requirements/cpu.txt
uv pip install --python .venv/bin/python -e .build/vllm
```

The Gate 0 server command was:

```bash
VLLM_CPU_KVCACHE_SPACE=1 VLLM_CPU_OMP_THREADS_BIND=auto \
  .venv/bin/vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --dtype bfloat16 --enable-prefix-caching --max-model-len 4096 \
  --max-num-seqs 4 --port 8000
```

Startup evidence:

- The server resolved `Qwen2ForCausalLM` and served successfully.
- `VLLM_CPU_KVCACHE_SPACE=1` produced the log
  `Explicitly set (1.0/64.0) GiB for KV cache on node 0`.
- The resulting cache capacity was 87,296 tokens.
- Runtime KV events reported a 128-token block size.
- Automatic macOS-safe binding used cores 0–14 for one worker and reserved core 15.

## Prefix-cache evidence

The request used `/v1/completions` with a 2,308-token synthetic raw prompt, four generated tokens,
temperature 0 and seed 0. The warm-up was excluded from the measured TTFT observations.

| Observation | Prefix queries | Prefix hits | Client TTFT |
|---|---:|---:|---:|
| Before warm-up | 0 | 0 | — |
| Warm-up | 2,308 | 0 | 5.3393 s (discarded) |
| Measured 1 | 4,616 | 2,304 | 0.05567 s |
| Measured 2 | 6,924 | 4,608 | 0.05575 s |
| Measured 3 | 9,232 | 6,912 | 0.05577 s |

Each repeated request added 2,304 cached-token hits: 18 complete 128-token blocks. The complete raw
request chunks, TTFT values and metric snapshots are in `results/gate0.json`.

## KV-event probe

The same server was restarted with:

```bash
--kv-events-config \
  '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","topic":"kv-events"}'
```

A local ZMQ subscriber received two `BlockStored` events. Both contained token IDs; together they
described 2,304 tokens in 128-token blocks. The event payload labelled the medium `GPU` even though
the engine configuration and execution logs identify the CPU backend, so that field is not used as
hardware evidence.

## Gate ruling

Gate 0 passes: a real request completed and `vllm:prefix_cache_hits_total` increased from 0 to
6,912. TTFT improvement was measured rather than used as a gate.

Two real replicas are feasible to attempt at Gate 1: one process used 1.17 GiB for model loading
plus a 1 GiB KV-cache cap, leaving ample memory, and the 16 CPU cores can be split into two explicit
non-overlapping sets. Gate 1 must still prove ten-minute stability and separate metrics.

## Limitations

The official macOS CPU backend is experimental. This machine has no NVIDIA GPU. All results use
shared Apple Silicon CPU and unified memory; they do not represent independent GPU replicas.
