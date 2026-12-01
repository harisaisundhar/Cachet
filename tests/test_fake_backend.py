import httpx

from cachet.fake_backend import FakeBackendState, create_app, tokenize_words
from cachet.policies import PrefixAffinity, RoundRobin
from cachet.router import CompletionRouter


class HostDispatchTransport(httpx.AsyncBaseTransport):
    def __init__(self, apps):
        self.transports = {host: httpx.ASGITransport(app=app) for host, app in apps.items()}

    async def handle_async_request(self, request):
        return await self.transports[request.url.host].handle_async_request(request)

    async def aclose(self):
        for transport in self.transports.values():
            await transport.aclose()


def test_fake_backend_uses_a_bounded_token_block_lru():
    state = FakeBackendState(block_size=2, capacity_blocks=2)
    prompt = tokenize_words("one two three four")

    cold = state.process(prompt)
    warm = state.process(prompt)
    state.process(tokenize_words("five six"))
    evicted = state.process(prompt)

    assert cold == {"hit_tokens": 0, "miss_tokens": 4}
    assert warm == {"hit_tokens": 4, "miss_tokens": 0}
    assert len(state.cache) == 2
    assert evicted["miss_tokens"] > 0


async def test_affinity_has_more_fake_backend_hits_than_round_robin():
    prompts = [
        "alpha shared prefix has exactly eight stable words now",
        "bravo shared prefix has exactly eight stable words now",
        "charlie shared prefix has exactly eight stable words now",
    ]

    async def run(policy):
        states = {
            name: FakeBackendState(block_size=4, capacity_blocks=4) for name in ("one", "two")
        }
        transport = HostDispatchTransport(
            {name: create_app(name, state) for name, state in states.items()}
        )
        client = httpx.AsyncClient(transport=transport)
        router = CompletionRouter(
            {"one": "http://one", "two": "http://two"},
            policy,
            tokenize=tokenize_words,
            client=client,
        )
        for _ in range(4):
            for prompt in prompts:
                result = await router.forward({"prompt": prompt, "max_tokens": 1})
                assert result.status_code == 200
        totals = {
            "hit_tokens": sum(state.hit_tokens for state in states.values()),
            "query_tokens": sum(state.query_tokens for state in states.values()),
        }
        await client.aclose()
        return totals

    round_robin = await run(RoundRobin(["one", "two"]))
    affinity = await run(PrefixAffinity(["one", "two"], block_size=4))

    assert round_robin["query_tokens"] == affinity["query_tokens"] == 108
    assert affinity["hit_tokens"] > round_robin["hit_tokens"]
