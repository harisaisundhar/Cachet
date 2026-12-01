# Learnings

## What vLLM caches

vLLM's automatic prefix cache stores KV state in complete token blocks. A block's identity chains
its parent hash, its own token IDs and relevant extras, so a divergence invalidates that block and
every descendant. LRU eviction removes blocks when the bounded cache fills. On the tested build,
the runtime block size was 128 tokens.

`vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` count prompt tokens, not requests. A hit
avoids prefill computation; it does not speed up autoregressive decoding. E0 made that distinction
visible: as cached prefix tokens rose from zero to 3,968, median client TTFT fell from 11.607 to
0.476 seconds for a roughly 4K-token prompt on this CPU setup.

## macOS CPU findings

The official source build worked on the M3 Max with Python 3.12.16, Apple Clang 21 and vLLM commit
`08c86d2`. `VLLM_CPU_KVCACHE_SPACE` accepted an integer GiB cap; the newer
`--kv-cache-memory-bytes` flag also worked and produced a 10,880-token cache at 128 MiB.
`VLLM_CPU_OMP_THREADS_BIND` accepted macOS-safe core lists. Two seven-core processes remained
healthy for ten minutes, but they still shared one CPU, memory controller and unified-memory pool.

## Why raw completions matter

Cachet routes `/v1/completions` prompts and tokenizes the exact raw text with the model tokenizer.
A chat server can apply a template after routing; hashing the client's message objects would then
produce keys that do not match the token sequence cached by the model server. Production routers
must either render with the same template or obtain token IDs from the serving stack.

## When affinity helped and hurt

The fake-backend test demonstrates the intended capacity mechanism deterministically. Real E1 was
negative overall. Prefix affinity improved both cache reuse and p50 TTFT only for seed 33.

The main lesson is about placement. Consistent hashing balances load in expectation over many
keys, but E1 had four. The ring placed three of them on replica 2, whose preferred working set
(11,904 tokens) exceeded its 10,880-token cache, and 75% of arrivals preferred it. Bounded-load
spillover then copied prefixes onto replica 1, and cold 4K-token prefills on the shared CPU turned
the skew into queueing. Seed 22 reached ten outstanding requests. The aggregate capacity
inequality held throughout; it says nothing about how the hash divides the working set.

This is the useful boundary: affinity helps when stable placement increases reuse without
overloading its preferred replica. With few hot prefixes, placement should be checked or chosen
explicitly, for example by assigning prefixes by size or by consulting an actual cache index,
rather than trusted to a hash. Affinity can be neutral when everything already fits, and harmful
when skew, spillover or a saturated shared resource dominates the saved prefill work.

A second lesson is about keys. Hashing every complete block of the prompt only works when the
unique suffix is shorter than one block, as in E1. Longer suffixes give every request a distinct
key and turn affinity into random placement. `max_prefix_blocks` limits the key to the shared
leading blocks.

## How real systems do it

- vLLM APC is the per-replica engine layer: full-block hashes, eviction and cache metrics.
- SGLang RadixAttention is also an engine/scheduler design: a token radix tree and queue
  reordering inside one runtime. Its gateway uses a separate approximate text-history policy with
  a load fallback.
- llm-d's precise router consumes KV events, indexes block hashes by replica and scores the longest
  consecutive cached prefix. Speculative entries cover the delay between routing and event
  publication.
- Cachet deliberately sits between approximate and precise designs: tokenizer-aligned full blocks,
  consistent-hash affinity and local outstanding counts, but no fleet cache index.

A real GPU evaluation would use independent hosts, avoid CPU contention between the tokenizer and
model workers, calibrate an offered load below saturation, and report event loss/replay behavior.
An event-driven Cachet policy would also need eviction handling, longest-prefix scoring and
speculative indexing before it could claim precise cache awareness.
