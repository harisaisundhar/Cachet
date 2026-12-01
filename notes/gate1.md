# Gate 1 — two real vLLM replicas

Status: passed

## Setup

- Hardware: Apple M3 Max, 64 GiB unified memory, no accelerator.
- Model: `Qwen/Qwen2.5-0.5B-Instruct` at revision
  `7ae557604adf67be50417f59c2c2f167def9a775`, bfloat16.
- Replica 1: port 8001, OpenMP cores 0–6.
- Replica 2: port 8002, OpenMP cores 8–14.
- Each replica: 128 MiB KV-cache cap, 10,880-token reported capacity, 4,608-token maximum
  sequence length and two maximum concurrent sequences.
- Cores 7 and 15 were left out of the OpenMP worker masks for framework and system work.

The exact server commands are recorded in `results/gate1.json`.

## Stability run

Each replica received 24 synthetic 256-input-token, four-output-token requests at 0.04 requests
per second and maximum concurrency one. The two benchmark processes ran concurrently for 600.87
and 600.85 seconds.

- Replica 1 completed 24/24 requests with no failures.
- Replica 2 completed 24/24 requests with no failures.
- Both `/health` endpoints still responded after the run.
- Each `/metrics` endpoint independently recorded 24 TTFT observations and 6,144 queried prompt
  tokens.
- Combined process RSS stayed stable: replica 1 moved from 3,714,976 to 3,663,104 KiB; replica 2
  moved from 3,729,216 to 3,682,416 KiB.
- System `vm_stat` reported zero swap-ins and zero swap-outs before and after the run.

The random prompts intentionally had no reusable prefix, so zero prefix-cache hits in this
stability check are expected. Raw benchmark outputs are in `results/gate1-r1.json` and
`results/gate1-r2.json`.

## Gate ruling

Gate 1 passes. Two real CPU replicas are stable enough for the required E1 experiment. They share
one CPU and one unified-memory system and therefore do not model independent GPU servers.
