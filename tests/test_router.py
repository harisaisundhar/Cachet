import httpx
import pytest

from cachet.policies import PrefixAffinity, RoundRobin
from cachet.router import CompletionRouter, build_policy, create_app, parse_backends


async def test_request_counter_decreases_after_success():
    observed_outstanding = []
    router = None

    async def backend(request: httpx.Request) -> httpx.Response:
        assert router is not None
        observed_outstanding.append(router.outstanding["one"])
        return httpx.Response(200, json={"choices": [{"text": "ok"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    router = CompletionRouter(
        {"one": "http://one"},
        RoundRobin(["one"]),
        tokenize=lambda prompt: [1, 2, 3],
        client=client,
    )

    result = await router.forward({"prompt": "hello", "max_tokens": 1})

    assert result.status_code == 200
    assert result.json() == {"choices": [{"text": "ok"}]}
    assert result.replica == "one"
    assert result.router_overhead_seconds >= 0
    assert observed_outstanding == [1]
    assert router.outstanding == {"one": 0}
    await client.aclose()


async def test_request_counter_decreases_after_failure():
    async def unavailable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(unavailable))
    router = CompletionRouter(
        {"one": "http://one"},
        RoundRobin(["one"]),
        tokenize=lambda prompt: [1],
        client=client,
    )

    with pytest.raises(httpx.ConnectError, match="offline"):
        await router.forward({"prompt": "hello"})

    assert router.outstanding == {"one": 0}
    await client.aclose()


async def test_proxy_exposes_non_streaming_completions_only():
    async def backend(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"text": "routed"}]})

    backend_client = httpx.AsyncClient(transport=httpx.MockTransport(backend))
    router = CompletionRouter(
        {"one": "http://one"},
        PrefixAffinity(["one"], block_size=4),
        tokenize=lambda prompt: list(prompt.encode()),
        client=backend_client,
    )
    proxy_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(router)),
        base_url="http://cachet",
    )

    response = await proxy_client.post(
        "/v1/completions",
        json={"prompt": "shared prefix", "max_tokens": 1},
    )
    streaming = await proxy_client.post(
        "/v1/completions",
        json={"prompt": "shared prefix", "stream": True},
    )
    chat = await proxy_client.post("/v1/chat/completions", json={"messages": []})
    malformed = await proxy_client.post("/v1/completions", content=b"{not json")
    not_object = await proxy_client.post("/v1/completions", json=["prompt"])

    assert response.status_code == 200
    assert response.json() == {"choices": [{"text": "routed"}]}
    assert response.headers["x-cachet-replica"] == "one"
    assert float(response.headers["x-cachet-router-overhead-seconds"]) >= 0
    assert streaming.status_code == 400
    assert chat.status_code == 404
    assert malformed.status_code == 400
    assert not_object.status_code == 400
    await proxy_client.aclose()
    await backend_client.aclose()


def test_router_policy_configuration_rejects_unknown_names():
    assert isinstance(build_policy("round_robin", ["one"], block_size=128), RoundRobin)
    assert isinstance(
        build_policy("prefix_affinity", ["one"], block_size=128),
        PrefixAffinity,
    )
    with pytest.raises(ValueError, match="unknown policy"):
        build_policy("random", ["one"], block_size=128)


def test_backend_parsing_rejects_malformed_and_duplicate_names():
    assert parse_backends(["one=http://a", "two=http://b?x=1"]) == {
        "one": "http://a",
        "two": "http://b?x=1",
    }
    with pytest.raises(ValueError, match="NAME=BASE_URL"):
        parse_backends(["http://a"])
    with pytest.raises(ValueError, match="duplicate"):
        parse_backends(["one=http://a", "one=http://b"])
