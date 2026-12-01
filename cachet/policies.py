"""Routing policies for OpenAI-compatible completion backends."""

from __future__ import annotations

import hashlib
import math
import struct
from bisect import bisect_left
from collections.abc import Mapping, Sequence


def _require_replicas(replicas: Sequence[str]) -> tuple[str, ...]:
    if not replicas:
        raise ValueError("at least one replica is required")
    if len(set(replicas)) != len(replicas):
        raise ValueError("replica names must be unique")
    return tuple(replicas)


class RoundRobin:
    """Choose replicas cyclically."""

    def __init__(self, replicas: Sequence[str]) -> None:
        self.replicas = _require_replicas(replicas)
        self._next = 0

    def choose(
        self,
        token_ids: Sequence[int],
        outstanding: Mapping[str, int],
    ) -> str:
        del token_ids, outstanding
        selected = self.replicas[self._next]
        self._next = (self._next + 1) % len(self.replicas)
        return selected


class PrefixAffinity:
    """Place full token-block prefixes on a consistent-hash ring."""

    def __init__(
        self,
        replicas: Sequence[str],
        *,
        block_size: int,
        load_factor: float = 1.25,
        virtual_nodes: int = 128,
        max_prefix_blocks: int | None = None,
    ) -> None:
        self.replicas = _require_replicas(replicas)
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        if max_prefix_blocks is not None and max_prefix_blocks <= 0:
            raise ValueError("max_prefix_blocks must be positive")
        if load_factor < 1:
            raise ValueError("load_factor must be at least one")
        if virtual_nodes <= 0:
            raise ValueError("virtual_nodes must be positive")

        self.block_size = block_size
        self.load_factor = load_factor
        self.max_prefix_blocks = max_prefix_blocks
        ring = []
        for replica in self.replicas:
            for vnode in range(virtual_nodes):
                point = self._hash_int(f"{replica}:{vnode}".encode())
                ring.append((point, replica))
        self._ring = tuple(sorted(ring))
        self._points = tuple(point for point, _ in self._ring)

    @staticmethod
    def _hash_int(value: bytes) -> int:
        return int.from_bytes(hashlib.blake2b(value, digest_size=16).digest(), "big")

    def prefix_key(self, token_ids: Sequence[int]) -> bytes:
        # Without a cap, any unique suffix of at least one block gives each request its own key.
        full_blocks = len(token_ids) // self.block_size
        if self.max_prefix_blocks is not None:
            full_blocks = min(full_blocks, self.max_prefix_blocks)
        full_token_count = full_blocks * self.block_size
        digest = hashlib.blake2b(digest_size=16)
        for token_id in token_ids[:full_token_count]:
            digest.update(struct.pack(">Q", token_id))
        return digest.digest()

    def choose(
        self,
        token_ids: Sequence[int],
        outstanding: Mapping[str, int],
    ) -> str:
        point = self._hash_int(self.prefix_key(token_ids))
        start = bisect_left(self._points, point) % len(self._ring)
        total_after_assignment = sum(outstanding.get(replica, 0) for replica in self.replicas) + 1
        bound = math.ceil(self.load_factor * total_after_assignment / len(self.replicas))

        seen: set[str] = set()
        for offset in range(len(self._ring)):
            replica = self._ring[(start + offset) % len(self._ring)][1]
            if replica in seen:
                continue
            seen.add(replica)
            if outstanding.get(replica, 0) + 1 <= bound:
                return replica

        raise RuntimeError("no replica satisfies the bounded-load invariant")
