"""Reproducible real-vLLM experiments for Cachet."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import httpx
from transformers import AutoTokenizer

from cachet.policies import PrefixAffinity, RoundRobin
from cachet.router import parse_backends

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
BLOCK_SIZE = 128


def percentile(values: Sequence[float], percentage: float) -> float:
    if not values:
        raise ValueError("at least one value is required")
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def common_prefix_tokens(left: Sequence[int], right: Sequence[int]) -> int:
    count = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        count += 1
    return count


def kv_bytes_per_token(
    *,
    layers: int,
    key_value_heads: int,
    head_dim: int,
    dtype_bytes: int,
) -> int:
    return layers * key_value_heads * head_dim * 2 * dtype_bytes


def request_order(*, prefix_count: int, cycles: int, seed: int) -> list[int]:
    generator = random.Random(seed)
    order = []
    for _ in range(cycles):
        cycle = list(range(prefix_count))
        generator.shuffle(cycle)
        order.extend(cycle)
    return order


def parse_metrics(text: str) -> dict[str, float]:
    names = {
        "vllm:prefix_cache_queries_total": "prefix_cache_queries",
        "vllm:prefix_cache_hits_total": "prefix_cache_hits",
        "vllm:time_to_first_token_seconds_count": "ttft_count",
        "vllm:time_to_first_token_seconds_sum": "ttft_sum",
    }
    values: dict[str, float] = {}
    for line in text.splitlines():
        for prometheus_name, result_name in names.items():
            if line.startswith(f"{prometheus_name}{{"):
                values[result_name] = values.get(result_name, 0) + float(line.rsplit(" ", 1)[1])
    return values


def summarize_requests(
    records: Sequence[Mapping[str, float]],
    *,
    duration_seconds: float,
) -> dict[str, float | int]:
    ttft = [record["client_ttft_seconds"] for record in records]
    overhead = [record["router_overhead_seconds"] for record in records]
    return {
        "requests": len(records),
        "throughput_requests_per_second": len(records) / duration_seconds,
        "client_ttft_p50_seconds": percentile(ttft, 50),
        "client_ttft_p95_seconds": percentile(ttft, 95),
        "router_overhead_mean_seconds": mean(overhead),
        "router_overhead_max_seconds": max(overhead),
        "outstanding_max": int(max(record["outstanding_max"] for record in records)),
        "outstanding_mean": mean(record["outstanding_mean"] for record in records),
    }


def plot_e1(result: Mapping[str, Any], output: str | Path) -> None:
    import matplotlib.pyplot as plt

    policies = (
        ("round_robin", "Round robin", "#6b7280", "o"),
        ("prefix_affinity", "Prefix affinity", "#2563eb", "s"),
    )
    seeds = sorted({run["seed"] for run in result["runs"]})
    seed_positions = {seed: index for index, seed in enumerate(seeds)}
    figure, (latency_axis, hit_axis) = plt.subplots(1, 2, figsize=(10, 4.5))

    for policy_index, (policy, label, color, marker) in enumerate(policies):
        runs = sorted(
            (run for run in result["runs"] if run["policy"] == policy),
            key=lambda run: run["seed"],
        )
        offset = -0.08 if policy_index == 0 else 0.08
        x_values = [seed_positions[run["seed"]] + offset for run in runs]
        latency_axis.scatter(
            x_values,
            [run["summary"]["client_ttft_p50_seconds"] for run in runs],
            color=color,
            marker=marker,
            label=f"{label} p50",
        )
        latency_axis.scatter(
            x_values,
            [run["summary"]["client_ttft_p95_seconds"] for run in runs],
            facecolors="none",
            edgecolors=color,
            marker=marker,
            label=f"{label} p95",
        )
        hit_axis.scatter(
            x_values,
            [run["prefix_cache_hit_ratio"] for run in runs],
            color=color,
            marker=marker,
            label=label,
        )

    for axis in (latency_axis, hit_axis):
        axis.set_xticks(range(len(seeds)), [str(seed) for seed in seeds])
        axis.set_xlabel("Fixed request-sequence seed")
        axis.grid(axis="y", alpha=0.25)
    latency_axis.set_ylabel("Client TTFT (seconds)")
    latency_axis.set_title("Latency: every seeded result")
    latency_axis.legend(fontsize=8)
    hit_axis.set_ylabel("Prefix-cache hit ratio")
    hit_axis.set_ylim(0, 1)
    hit_axis.set_title("Cache reuse: every seeded result")
    hit_axis.legend(fontsize=8)
    machine = result.get("hardware", {}).get("machine", "unrecorded host")
    figure.suptitle(f"E1 — {machine}, {result.get('replicas', '?')} vLLM replicas")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _encode(tokenizer: Any, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def _exact_text(tokenizer: Any, label: str, token_count: int) -> tuple[str, list[int]]:
    source = (f" {label} synthetic cache routing evidence remains reproducible.") * (
        token_count // 4 + 8
    )
    source_ids = _encode(tokenizer, source)
    text = tokenizer.decode(
        source_ids[:token_count],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    roundtrip = _encode(tokenizer, text)
    if roundtrip != source_ids[:token_count]:
        raise RuntimeError("tokenizer decode/encode did not preserve the experiment prefix")
    return text, roundtrip


async def _metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    response = await client.get(f"{base_url}/metrics")
    response.raise_for_status()
    return parse_metrics(response.text)


async def _stream_completion(
    client: httpx.AsyncClient,
    base_url: str,
    prompt: str,
) -> dict[str, float]:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 0,
        "seed": 0,
        "stream": True,
    }
    started = time.perf_counter()
    first_token_at = None
    with_text = 0
    async with client.stream(
        "POST",
        f"{base_url}/v1/completions",
        json=payload,
        timeout=600,
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk["choices"][0].get("text", ""):
                with_text += 1
                if first_token_at is None:
                    first_token_at = time.perf_counter()
    ended = time.perf_counter()
    if first_token_at is None:
        raise RuntimeError("completion stream ended without a generated token")
    return {
        "client_ttft_seconds": first_token_at - started,
        "client_total_seconds": ended - started,
        "response_chunks_with_text": with_text,
    }


def _metric_delta(
    before: Mapping[str, float],
    after: Mapping[str, float],
) -> dict[str, float]:
    return {name: after.get(name, 0) - before.get(name, 0) for name in after}


def _cpu_name() -> str:
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()
    return result.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _metadata() -> dict[str, Any]:
    memory_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "result_type": "REAL VLLM",
        "run_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv),
        "hardware": {
            "machine": _cpu_name(),
            "memory_gib": round(memory_bytes / 2**30),
            "os": platform.platform(),
        },
        "software": {
            "python": platform.python_version(),
            "vllm_installed_in_bench_env": _package_version("vllm"),
            "model": MODEL,
            "model_revision": MODEL_REVISION,
        },
    }


async def run_e0(args: argparse.Namespace) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    levels = (0, 25, 50, 75, 100)
    records = []
    async with httpx.AsyncClient() as client:
        for level in levels:
            for repetition in range(3):
                target_text, target_ids = _exact_text(
                    tokenizer,
                    f"e0-target-{level}-{repetition}",
                    args.prompt_tokens,
                )
                shared_count = args.prompt_tokens * level // 100
                shared_count = shared_count // BLOCK_SIZE * BLOCK_SIZE
                if level == 100:
                    warm_text = target_text
                    warm_ids = target_ids
                else:
                    _, different_ids = _exact_text(
                        tokenizer,
                        f"e0-warm-{level}-{repetition}",
                        args.prompt_tokens,
                    )
                    warm_ids = target_ids[:shared_count] + different_ids[shared_count:]
                    warm_text = tokenizer.decode(
                        warm_ids,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    warm_ids = _encode(tokenizer, warm_text)

                actual_common = common_prefix_tokens(warm_ids, target_ids)
                await _stream_completion(client, args.base_url, warm_text)
                before = await _metrics(client, args.base_url)
                measured = await _stream_completion(client, args.base_url, target_text)
                after = await _metrics(client, args.base_url)
                records.append(
                    {
                        "reuse_target_percent": level,
                        "repetition": repetition,
                        "prompt_tokens": len(target_ids),
                        "actual_common_prefix_tokens": actual_common,
                        **measured,
                        "metric_delta": _metric_delta(before, after),
                    }
                )

    aggregates = {}
    for level in levels:
        level_records = [record for record in records if record["reuse_target_percent"] == level]
        aggregates[str(level)] = {
            "client_ttft_seconds": [record["client_ttft_seconds"] for record in level_records],
            "client_ttft_p50_seconds": percentile(
                [record["client_ttft_seconds"] for record in level_records],
                50,
            ),
            "actual_common_prefix_tokens": [
                record["actual_common_prefix_tokens"] for record in level_records
            ],
            "prefix_cache_hits": [
                record["metric_delta"].get("prefix_cache_hits", 0) for record in level_records
            ],
        }

    result = {
        **_metadata(),
        "experiment": "E0 single-replica calibration",
        "base_url": args.base_url,
        "prompt_tokens_target": args.prompt_tokens,
        "repetitions": 3,
        "warmups_discarded": 15,
        "records": records,
        "aggregates": aggregates,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


async def _reset_caches(client: httpx.AsyncClient, backends: Mapping[str, str]) -> None:
    for base_url in backends.values():
        response = await client.post(f"{base_url}/reset_prefix_cache")
        response.raise_for_status()
        if response.json() != {"success": True}:
            raise RuntimeError(f"cache reset failed for {base_url}: {response.text}")


async def _run_e1_policy(
    *,
    client: httpx.AsyncClient,
    tokenizer: Any,
    backends: Mapping[str, str],
    prompts: Sequence[str],
    policy_name: str,
    seed: int,
    request_rate: float,
    measured_cycles: int,
) -> dict[str, Any]:
    policy = (
        RoundRobin(list(backends))
        if policy_name == "round_robin"
        else PrefixAffinity(list(backends), block_size=BLOCK_SIZE)
    )
    outstanding = dict.fromkeys(backends, 0)
    lock = asyncio.Lock()

    async def dispatch(prefix_id: int, request_index: int) -> dict[str, Any]:
        prompt = f"{prompts[prefix_id]}\nrequest-{seed}-{request_index}"
        started = time.perf_counter()
        token_ids = _encode(tokenizer, prompt)
        async with lock:
            replica = policy.choose(token_ids, outstanding)
            outstanding[replica] += 1
            snapshot = list(outstanding.values())
            router_overhead = time.perf_counter() - started
        try:
            completion = await _stream_completion(client, backends[replica], prompt)
            return {
                "request_index": request_index,
                "prefix_id": prefix_id,
                "replica": replica,
                "prompt_tokens": len(token_ids),
                "router_overhead_seconds": router_overhead,
                "outstanding_max": max(snapshot),
                "outstanding_mean": mean(snapshot),
                **completion,
            }
        finally:
            async with lock:
                outstanding[replica] -= 1

    warmup_order = request_order(prefix_count=len(prompts), cycles=1, seed=seed)
    for request_index, prefix_id in enumerate(warmup_order):
        await dispatch(prefix_id, -len(prompts) + request_index)

    metrics_before = {name: await _metrics(client, base_url) for name, base_url in backends.items()}
    measured_order = request_order(
        prefix_count=len(prompts),
        cycles=measured_cycles,
        seed=seed,
    )
    experiment_started = time.perf_counter()

    async def scheduled(request_index: int, prefix_id: int) -> dict[str, Any]:
        target = experiment_started + request_index / request_rate
        await asyncio.sleep(max(0, target - time.perf_counter()))
        return await dispatch(prefix_id, request_index)

    records = await asyncio.gather(
        *[
            scheduled(request_index, prefix_id)
            for request_index, prefix_id in enumerate(measured_order)
        ]
    )
    duration = time.perf_counter() - experiment_started
    metrics_after = {name: await _metrics(client, base_url) for name, base_url in backends.items()}
    metric_deltas = {
        name: _metric_delta(metrics_before[name], metrics_after[name]) for name in backends
    }
    total_queries = sum(
        metrics.get("prefix_cache_queries", 0) for metrics in metric_deltas.values()
    )
    total_hits = sum(metrics.get("prefix_cache_hits", 0) for metrics in metric_deltas.values())
    return {
        "policy": policy_name,
        "seed": seed,
        "warmup_order": warmup_order,
        "measured_order": measured_order,
        "duration_seconds": duration,
        "records": records,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "metric_deltas": metric_deltas,
        "prefix_cache_hit_ratio": total_hits / total_queries if total_queries else 0,
        "summary": summarize_requests(records, duration_seconds=duration),
    }


async def run_e1(args: argparse.Namespace) -> None:
    if len(set(args.seed)) != len(args.seed):
        raise ValueError("seeds must be unique")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    backends = parse_backends(args.backend)
    prompts = [
        _exact_text(tokenizer, f"e1-prefix-{prefix_id}", args.prefix_tokens)[0]
        for prefix_id in range(args.prefix_count)
    ]
    prefix_lengths = [len(_encode(tokenizer, prompt)) for prompt in prompts]
    affinity = PrefixAffinity(list(backends), block_size=BLOCK_SIZE)
    preferred_replicas = [affinity.choose(_encode(tokenizer, prompt), {}) for prompt in prompts]
    preferred_tokens = {
        name: sum(
            length for length, replica in zip(prefix_lengths, preferred_replicas) if replica == name
        )
        for name in backends
    }
    bytes_per_token = kv_bytes_per_token(
        layers=24,
        key_value_heads=2,
        head_dim=64,
        dtype_bytes=2,
    )
    runs = []
    async with httpx.AsyncClient() as client:
        for seed in args.seed:
            sequence = request_order(
                prefix_count=args.prefix_count,
                cycles=args.measured_cycles,
                seed=seed,
            )
            for policy_name in ("round_robin", "prefix_affinity"):
                await _reset_caches(client, backends)
                run = await _run_e1_policy(
                    client=client,
                    tokenizer=tokenizer,
                    backends=backends,
                    prompts=prompts,
                    policy_name=policy_name,
                    seed=seed,
                    request_rate=args.request_rate,
                    measured_cycles=args.measured_cycles,
                )
                if run["measured_order"] != sequence:
                    raise RuntimeError("policy runs did not use the same request sequence")
                runs.append(run)

    paired = []
    positive_seeds = 0
    for seed in args.seed:
        round_robin = next(
            run for run in runs if run["seed"] == seed and run["policy"] == "round_robin"
        )
        affinity = next(
            run for run in runs if run["seed"] == seed and run["policy"] == "prefix_affinity"
        )
        hit_rate_improved = (
            affinity["prefix_cache_hit_ratio"] > round_robin["prefix_cache_hit_ratio"]
        )
        ttft_improved = (
            affinity["summary"]["client_ttft_p50_seconds"]
            < round_robin["summary"]["client_ttft_p50_seconds"]
        )
        positive_seeds += int(hit_rate_improved and ttft_improved)
        paired.append(
            {
                "seed": seed,
                "hit_rate_improved": hit_rate_improved,
                "p50_ttft_improved": ttft_improved,
            }
        )

    affinity_has_more_hits = all(pair["hit_rate_improved"] for pair in paired)
    if positive_seeds * 2 > len(paired):
        classification = "positive"
    elif affinity_has_more_hits:
        classification = "neutral"
    else:
        classification = "negative"

    capacity_tokens = args.kv_cache_capacity_tokens
    cluster_tokens = len(backends) * capacity_tokens
    workload_tokens = sum(prefix_lengths)
    result = {
        **_metadata(),
        "experiment": "E1 routing A/B",
        "backends": backends,
        "replicas": len(backends),
        "block_size_tokens": BLOCK_SIZE,
        "kv_cache_memory_bytes_per_replica": args.kv_cache_memory_bytes,
        "kv_cache_capacity_tokens_per_replica": capacity_tokens,
        "kv_bytes_per_token": bytes_per_token,
        "prefix_count": args.prefix_count,
        "prefix_tokens": prefix_lengths,
        "workload_window": {
            "workload_tokens": workload_tokens,
            "per_replica_capacity_tokens": capacity_tokens,
            "cluster_capacity_tokens": cluster_tokens,
            "per_replica_exceeded": workload_tokens > capacity_tokens,
            "cluster_capacity_sufficient": workload_tokens < cluster_tokens,
            "affinity_preferred_replicas": preferred_replicas,
            "affinity_preferred_tokens_per_replica": preferred_tokens,
            "affinity_preferred_placement_fits": max(preferred_tokens.values()) <= capacity_tokens,
            "workload_bytes": workload_tokens * bytes_per_token,
            "per_replica_capacity_bytes": args.kv_cache_memory_bytes,
            "cluster_capacity_bytes": len(backends) * args.kv_cache_memory_bytes,
        },
        "request_rate_per_second": args.request_rate,
        "measured_cycles": args.measured_cycles,
        "seeds": args.seed,
        "runs": runs,
        "paired_seed_results": paired,
        "classification": classification,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="experiment", required=True)

    e0 = subparsers.add_parser("e0")
    e0.add_argument("--base-url", default="http://127.0.0.1:8000")
    e0.add_argument("--prompt-tokens", type=int, default=4096)
    e0.add_argument("--output", required=True)

    e1 = subparsers.add_parser("e1")
    e1.add_argument("--backend", action="append", required=True)
    e1.add_argument("--prefix-count", type=int, default=4)
    e1.add_argument("--prefix-tokens", type=int, default=3968)
    e1.add_argument("--measured-cycles", type=int, default=4)
    e1.add_argument("--request-rate", type=float, default=0.5)
    e1.add_argument("--seed", action="append", type=int, required=True)
    e1.add_argument("--kv-cache-memory-bytes", type=int, default=134_217_728)
    e1.add_argument("--kv-cache-capacity-tokens", type=int, default=10_880)
    e1.add_argument("--output", required=True)

    plot = subparsers.add_parser("plot-e1")
    plot.add_argument("--input", required=True)
    plot.add_argument("--output", required=True)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.experiment == "e0":
        asyncio.run(run_e0(args))
    elif args.experiment == "e1":
        asyncio.run(run_e1(args))
    else:
        plot_e1(json.loads(Path(args.input).read_text()), args.output)


if __name__ == "__main__":
    main()
