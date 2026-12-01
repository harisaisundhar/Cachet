# Acknowledgements

Cachet reproduces known cache-aware routing ideas for learning. Its implementation is independent:
no source code from the projects or papers below was copied or adapted.

## vLLM

- Primary sources:
  - [Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)
  - [Production metrics](https://docs.vllm.ai/en/stable/design/metrics/)
  - [Benchmark CLI](https://docs.vllm.ai/en/stable/cli/bench/serve/)
  - [Source](https://github.com/vllm-project/vllm/tree/08c86d27333cce0d8ac73c587e562394bf1ae0be)
- Code licence: Apache-2.0.
- Ideas used: full-block prefix reuse, parent-chained block hashes, token-level cache query/hit
  metrics, and the shared-prefix/unique-suffix shape of the `prefix_repetition` workload.
- Cachet files: `cachet/policies.py`, `cachet/bench.py`, `notes/gate0.md`,
  `notes/experiments.md`.
- Use: independently implemented routing and measurement code. vLLM itself provides the model
  server and automatic prefix cache.

## SGLang and RadixAttention

- Primary sources:
  - [RadixAttention paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf)
  - [SGLang cache-aware gateway policy](https://github.com/sgl-project/sglang/blob/3b26644b/sgl-model-gateway/src/policies/cache_aware.rs)
- Code licence: Apache-2.0. The paper is cited as scholarly prior work; no paper or source code was
  copied.
- Ideas studied: prefix reuse through a token radix tree, cache-aware queue scheduling, and a
  gateway fallback from prefix affinity to a less-loaded worker.
- Cachet files: `cachet/policies.py`, `docs/LEARNINGS.md`.
- Use: independently implemented. Cachet has neither SGLang's token radix tree nor its raw-text
  gateway tree.

## llm-d

- Primary sources:
  - [Precise prefix-cache routing](https://llm-d.ai/docs/well-lit-paths/foundations/precise-prefix-cache-routing)
  - [Prefix-cache-aware routing architecture](https://llm-d.ai/docs/architecture/kv-management/prefix-cache-aware-routing)
  - [KV-cache indexer](https://llm-d.ai/docs/architecture/kv-management/kv-indexer)
- Code licence: Apache-2.0.
- Ideas studied: consume vLLM KV events, index block hashes by replica, score the longest
  consecutive cached prefix from block zero, and speculate while event delivery catches up.
- Cachet files: `notes/gate0.md`, `docs/LEARNINGS.md`.
- Use: study and attribution only. Cachet proved that token-bearing events are available but did
  not implement an exact-cache index.

## Consistent Hashing with Bounded Loads

- Primary source: Mirrokni, Thorup and Zadimoghaddam,
  [Consistent Hashing with Bounded Loads](https://arxiv.org/abs/1608.01350).
- Licence: scholarly paper citation; no source code was used.
- Idea used: place a key on a hash ring and walk forward when the preferred bin would exceed
  `ceil(c × mean load)`.
- Cachet file: `cachet/policies.py`.
- Use: independently implemented for fixed replicas and local outstanding-request counts. This is
  a small proof-of-concept adaptation, not the paper's complete dynamic algorithm or proof.
