# E0 and E1 real-vLLM experiments

All measurements are `REAL VLLM` on an Apple M3 Max with 64 GiB unified memory and no accelerator.
The model is `Qwen/Qwen2.5-0.5B-Instruct` at revision
`7ae557604adf67be50417f59c2c2f167def9a775`, bfloat16, served by vLLM commit
`08c86d27333cce0d8ac73c587e562394bf1ae0be`.

## E0 — single-replica calibration

Command:

```bash
.venv/bin/python -m cachet.bench e0 \
  --base-url http://127.0.0.1:8000 \
  --prompt-tokens 4096 \
  --output results/e0-2026-12-01.json
```

Each level used three unique warm-up/measurement pairs. Warm-ups were discarded. Prefix-cache
hits and client-observed TTFT moved together:

- 0% target reuse: 0 cached tokens; TTFT 11.573, 11.667 and 11.607 seconds.
- 25% target reuse: 896 cached tokens; TTFT 9.497, 9.276 and 9.221 seconds.
- 50% target reuse: 2,048 cached tokens; TTFT 6.013, 6.063 and 6.088 seconds.
- 75% target reuse: 3,072 cached tokens; TTFT 3.082, 3.114 and 3.150 seconds.
- 100% target reuse: 3,968 cached tokens; TTFT 0.516, 0.470 and 0.476 seconds.

The 0%-reuse and 100%-reuse median TTFTs were 11.607 and 0.476 seconds. This calibration shows
that prefill dominates this long-prompt CPU setup; it is not a GPU result or a routing result.

## E1 — two-replica routing A/B

Each replica used seven OpenMP cores, a 128 MiB KV-cache cap, a reported 10,880-token cache
capacity and a 128-token block size. The model configuration gives:

```text
24 layers × 2 KV heads × 64 head dimension × 2 (K and V) × 2 bytes = 12,288 bytes/token
```

The workload used four 3,968-token prefixes:

```text
15,872 workload tokens > 10,880 tokens in one replica
15,872 workload tokens < 21,760 tokens across two replicas
```

The corresponding verified byte counts are 195,035,136 bytes of prefix state, 134,217,728 bytes
per replica and 268,435,456 bytes across the two replicas.

Command:

```bash
.venv/bin/python -m cachet.bench e1 \
  --backend replica-1=http://127.0.0.1:8001 \
  --backend replica-2=http://127.0.0.1:8002 \
  --prefix-count 4 --prefix-tokens 3968 --measured-cycles 4 \
  --request-rate 0.5 --seed 11 --seed 22 --seed 33 \
  --kv-cache-memory-bytes 134217728 --kv-cache-capacity-tokens 10880 \
  --output results/e1-2026-12-01.json
```

The same fixed request sequence was used for both policies at each seed. One warm-up cycle per
policy and seed was discarded.

| Seed | Policy | Hit ratio | TTFT p50 | TTFT p95 | Throughput |
|---:|---|---:|---:|---:|---:|
| 11 | round robin | 82.91% | 11.540 s | 18.170 s | 0.448 req/s |
| 11 | prefix affinity | 78.89% | 4.886 s | 15.550 s | 0.375 req/s |
| 22 | round robin | 82.91% | 43.194 s | 51.557 s | 0.201 req/s |
| 22 | prefix affinity | 74.46% | 245.911 s | 256.654 s | 0.055 req/s |
| 33 | round robin | 55.94% | 19.831 s | 55.112 s | 0.177 req/s |
| 33 | prefix affinity | 76.87% | 4.058 s | 14.598 s | 0.365 req/s |

Gate 2 classification: **negative**. Prefix affinity improved both cache reuse and p50 TTFT only
for seed 33, not for at least two of three seeds.

The result is interpretable rather than tuned away, but its main cause is placement skew rather
than the affinity idea itself. Recomputing the policy's unloaded choice for each prefix, using
only the tokenizer and `cachet/policies.py`, gives:

| Prefix | Preferred replica |
|---:|---|
| 0 | replica-2 |
| 1 | replica-2 |
| 2 | replica-1 |
| 3 | replica-2 |

The measured records agree: prefix 2 never left replica 1, and prefixes 0, 1 and 3 reached
replica 1 only by spillover. Replica 2's preferred working set was therefore
3 × 3,968 = 11,904 tokens (93 blocks) against 10,880 tokens (85 blocks), so it evicted its own
prefixes even with perfect affinity. It was also preferred by 75% of arrivals. With two
replicas, the bounded-load rule caps a replica near `ceil(1.25 × total / 2)` outstanding
requests, so spillover was unavoidable once a queue formed. That copied replica 2's prefixes onto
replica 1 too. At the offered 0.5 requests/second, cold 4K-token prefills on the shared CPU
turned this into severe queueing; seed 22 reached ten outstanding requests and routed ten of
sixteen measured requests to replica 2.

The aggregate inequality held but did not test the intended regime. Four uniformly hashed keys
split 2–2 across two replicas with probability 6/16 = 37.5%; 3–1 occurs 50% of the time and 4–0
12.5%. The prompts are identical across seeds, so the three seeds are three request orders over
one placement, not three independent placement trials. New E1 outputs record
`affinity_preferred_replicas`, `affinity_preferred_tokens_per_replica` and
`affinity_preferred_placement_fits` in `workload_window` so this is visible before interpreting
latency.

Client-observed TTFT in the seed-22 prefix-affinity run includes substantial host contention.
vLLM's own `time_to_first_token_seconds` histogram, summed across both replicas, averaged
151.0 s per request, while the client measured 222.3 s. In the other five runs the two means
agree within 0.4 s. The conclusion that affinity was worse for seed 22 still holds, since
vLLM's mean was 32.4 s for round robin, but the published client p50 and p95 for that run
overstate engine-side latency.

`router_overhead_seconds` includes model tokenization, lock waits and policy selection. During
the seed-22 overload it reached 13.9 s, so the benchmark process itself was starved of CPU. It
must not be interpreted as hashing cost.

Each seed ran round robin first and prefix affinity second. Caches were reset between runs, but
policy order was not alternated.

Raw per-request records, metric snapshots and aggregates are in `results/e1-2026-12-01.json`.
The single required chart is `results/e1-2026-12-01.png`, generated with:

```bash
.venv/bin/python -m cachet.bench plot-e1 \
  --input results/e1-2026-12-01.json \
  --output results/e1-2026-12-01.png
```
