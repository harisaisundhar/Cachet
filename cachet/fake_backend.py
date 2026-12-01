"""Deterministic test-only backend with a bounded token-block cache."""

from __future__ import annotations

import asyncio
import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


def tokenize_words(prompt: str) -> list[int]:
    return [
        int.from_bytes(hashlib.blake2b(word.encode(), digest_size=8).digest(), "big")
        for word in prompt.split()
    ]


class FakeBackendState:
    def __init__(
        self,
        *,
        block_size: int,
        capacity_blocks: int,
        delay_per_uncached_token: float = 0,
    ) -> None:
        if block_size <= 0 or capacity_blocks <= 0:
            raise ValueError("block size and cache capacity must be positive")
        self.block_size = block_size
        self.capacity_blocks = capacity_blocks
        self.delay_per_uncached_token = delay_per_uncached_token
        self.cache: OrderedDict[bytes, None] = OrderedDict()
        self.requests = 0
        self.query_tokens = 0
        self.hit_tokens = 0

    def process(self, token_ids: Sequence[int]) -> dict[str, int]:
        self.requests += 1
        self.query_tokens += len(token_ids)
        hit_tokens = 0
        parent = b""
        full_token_count = len(token_ids) // self.block_size * self.block_size

        for start in range(0, full_token_count, self.block_size):
            digest = hashlib.blake2b(digest_size=16)
            digest.update(parent)
            for token_id in token_ids[start : start + self.block_size]:
                digest.update(struct.pack(">Q", token_id))
            block_key = digest.digest()
            parent = block_key

            if block_key in self.cache:
                self.cache.move_to_end(block_key)
                hit_tokens += self.block_size
                continue

            self.cache[block_key] = None
            if len(self.cache) > self.capacity_blocks:
                self.cache.popitem(last=False)

        self.hit_tokens += hit_tokens
        return {
            "hit_tokens": hit_tokens,
            "miss_tokens": len(token_ids) - hit_tokens,
        }


def create_app(name: str, state: FakeBackendState) -> FastAPI:
    app = FastAPI(title=f"Cachet fake backend {name}", docs_url=None, redoc_url=None)

    @app.post("/v1/completions")
    async def completions(request: Request) -> JSONResponse:
        payload = await request.json()
        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            return JSONResponse(status_code=400, content={"error": "prompt must be a string"})
        if payload.get("stream", False):
            return JSONResponse(status_code=400, content={"error": "streaming is not supported"})

        token_ids = tokenize_words(prompt)
        cache = state.process(token_ids)
        if state.delay_per_uncached_token:
            await asyncio.sleep(cache["miss_tokens"] * state.delay_per_uncached_token)

        return JSONResponse(
            {
                "id": f"fake-{state.requests}",
                "object": "text_completion",
                "model": "cachet-fake-backend",
                "choices": [{"index": 0, "text": " test", "finish_reason": "length"}],
                "usage": {
                    "prompt_tokens": len(token_ids),
                    "completion_tokens": 1,
                    "total_tokens": len(token_ids) + 1,
                },
                "_cachet_fake": {
                    "label": "FAKE-BACKEND TEST",
                    "backend": name,
                    "cache_blocks": len(state.cache),
                    **cache,
                },
            }
        )

    @app.get("/metrics")
    async def metrics() -> dict[str, int | str]:
        return {
            "label": "FAKE-BACKEND TEST",
            "backend": name,
            "requests": state.requests,
            "query_tokens": state.query_tokens,
            "hit_tokens": state.hit_tokens,
            "cache_blocks": len(state.cache),
        }

    return app
