"""Minimal non-streaming proxy for OpenAI-compatible completion backends."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from transformers import AutoTokenizer

from cachet.policies import PrefixAffinity, RoundRobin


class RoutingPolicy(Protocol):
    def choose(
        self,
        token_ids: Sequence[int],
        outstanding: Mapping[str, int],
    ) -> str: ...


@dataclass(frozen=True)
class RoutedResponse:
    status_code: int
    content: bytes
    content_type: str
    replica: str
    router_overhead_seconds: float

    def json(self) -> Any:
        return json.loads(self.content)


class CompletionRouter:
    def __init__(
        self,
        backends: Mapping[str, str],
        policy: RoutingPolicy,
        *,
        tokenize: Callable[[str], Sequence[int]],
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = {name: url.rstrip("/") for name, url in backends.items()}
        self.policy = policy
        self.tokenize = tokenize
        self.client = client or httpx.AsyncClient(timeout=600)
        self.outstanding = dict.fromkeys(self.backends, 0)
        self._lock = asyncio.Lock()

    async def forward(self, payload: Mapping[str, Any]) -> RoutedResponse:
        prompt = payload.get("prompt")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if payload.get("stream", False):
            raise ValueError("streaming is not supported")

        started = time.perf_counter()
        token_ids = self.tokenize(prompt)
        async with self._lock:
            replica = self.policy.choose(token_ids, self.outstanding)
            if replica not in self.backends:
                raise ValueError(f"policy selected unknown replica: {replica}")
            self.outstanding[replica] += 1
            overhead = time.perf_counter() - started

        try:
            response = await self.client.post(
                f"{self.backends[replica]}/v1/completions",
                json=dict(payload),
            )
            return RoutedResponse(
                status_code=response.status_code,
                content=response.content,
                content_type=response.headers.get("content-type", "application/json"),
                replica=replica,
                router_overhead_seconds=overhead,
            )
        finally:
            async with self._lock:
                self.outstanding[replica] -= 1


def build_policy(
    name: str,
    replicas: Sequence[str],
    *,
    block_size: int,
    load_factor: float = 1.25,
) -> RoutingPolicy:
    if name == "round_robin":
        return RoundRobin(replicas)
    if name == "prefix_affinity":
        return PrefixAffinity(
            replicas,
            block_size=block_size,
            load_factor=load_factor,
        )
    raise ValueError(f"unknown policy: {name}")


def create_app(router: CompletionRouter) -> FastAPI:
    app = FastAPI(title="Cachet", docs_url=None, redoc_url=None)

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        payload = await request.json()
        try:
            result = await router.forward(payload)
        except (TypeError, ValueError) as error:
            return JSONResponse(status_code=400, content={"error": str(error)})
        except httpx.HTTPError as error:
            return JSONResponse(status_code=502, content={"error": str(error)})

        return Response(
            status_code=result.status_code,
            content=result.content,
            media_type=result.content_type,
            headers={
                "x-cachet-replica": result.replica,
                "x-cachet-router-overhead-seconds": (f"{result.router_overhead_seconds:.9f}"),
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", action="append", required=True, help="NAME=BASE_URL")
    parser.add_argument(
        "--policy",
        choices=("round_robin", "prefix_affinity"),
        required=True,
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--load-factor", type=float, default=1.25)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    backends = dict(item.split("=", 1) for item in args.backend)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    policy = build_policy(
        args.policy,
        list(backends),
        block_size=args.block_size,
        load_factor=args.load_factor,
    )
    router = CompletionRouter(
        backends,
        policy,
        tokenize=lambda prompt: tokenizer.encode(prompt, add_special_tokens=False),
    )

    import uvicorn

    uvicorn.run(create_app(router), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
