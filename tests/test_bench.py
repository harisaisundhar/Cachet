import pytest

from cachet.bench import (
    common_prefix_tokens,
    kv_bytes_per_token,
    parse_metrics,
    percentile,
    plot_e1,
    request_order,
    summarize_requests,
)


def test_percentile_interpolates_observations():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)


def test_common_prefix_counts_only_leading_equal_tokens():
    assert common_prefix_tokens([1, 2, 3, 4], [1, 2, 9, 4]) == 2


def test_kv_bytes_per_token_uses_model_dimensions_and_dtype():
    assert (
        kv_bytes_per_token(
            layers=24,
            key_value_heads=2,
            head_dim=64,
            dtype_bytes=2,
        )
        == 12_288
    )


def test_request_order_is_seeded_and_complete_per_cycle():
    first = request_order(prefix_count=4, cycles=3, seed=17)
    second = request_order(prefix_count=4, cycles=3, seed=17)

    assert first == second
    assert len(first) == 12
    assert all(sorted(first[start : start + 4]) == [0, 1, 2, 3] for start in range(0, 12, 4))


def test_parse_metrics_extracts_prefix_and_ttft_values():
    metrics = """
vllm:prefix_cache_queries_total{engine="0"} 4096
vllm:prefix_cache_hits_total{engine="0"} 3072
vllm:time_to_first_token_seconds_count{engine="0"} 2
vllm:time_to_first_token_seconds_sum{engine="0"} 1.25
"""

    assert parse_metrics(metrics) == {
        "prefix_cache_queries": 4096,
        "prefix_cache_hits": 3072,
        "ttft_count": 2,
        "ttft_sum": 1.25,
    }


def test_parse_metrics_sums_every_label_set():
    metrics = """
vllm:prefix_cache_hits_total{engine="0"} 10
vllm:prefix_cache_hits_total{engine="1"} 5
"""

    assert parse_metrics(metrics) == {"prefix_cache_hits": 15}


def test_request_summary_keeps_latency_variance_and_router_overhead():
    records = [
        {
            "client_ttft_seconds": 1.0,
            "router_overhead_seconds": 0.01,
            "outstanding_max": 1,
            "outstanding_mean": 0.5,
        },
        {
            "client_ttft_seconds": 3.0,
            "router_overhead_seconds": 0.03,
            "outstanding_max": 2,
            "outstanding_mean": 1.0,
        },
    ]

    summary = summarize_requests(records, duration_seconds=4)
    p95 = summary.pop("client_ttft_p95_seconds")

    assert summary == {
        "requests": 2,
        "throughput_requests_per_second": 0.5,
        "client_ttft_p50_seconds": 2.0,
        "router_overhead_mean_seconds": 0.02,
        "router_overhead_max_seconds": 0.03,
        "outstanding_max": 2,
        "outstanding_mean": 0.75,
    }
    assert p95 == pytest.approx(2.9)


def test_plot_e1_writes_one_png_with_both_policy_runs(tmp_path):
    result = {
        "runs": [
            {
                "seed": 11,
                "policy": "round_robin",
                "prefix_cache_hit_ratio": 0.25,
                "summary": {
                    "client_ttft_p50_seconds": 2.0,
                    "client_ttft_p95_seconds": 3.0,
                },
            },
            {
                "seed": 11,
                "policy": "prefix_affinity",
                "prefix_cache_hit_ratio": 0.75,
                "summary": {
                    "client_ttft_p50_seconds": 1.0,
                    "client_ttft_p95_seconds": 1.5,
                },
            },
        ]
    }
    output = tmp_path / "e1.png"

    plot_e1(result, output)

    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
