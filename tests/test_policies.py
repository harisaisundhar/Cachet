import math

import pytest

from cachet.policies import PrefixAffinity, RoundRobin

REPLICAS = [f"replica-{index}" for index in range(8)]


def test_round_robin_distributes_in_order():
    policy = RoundRobin(REPLICAS[:3])

    choices = [policy.choose([], {}) for _ in range(7)]

    assert choices == [
        "replica-0",
        "replica-1",
        "replica-2",
        "replica-0",
        "replica-1",
        "replica-2",
        "replica-0",
    ]


def test_prefix_affinity_is_deterministic_across_instances():
    tokens = list(range(256))

    first = PrefixAffinity(REPLICAS, block_size=128)
    second = PrefixAffinity(REPLICAS, block_size=128)

    assert first.choose(tokens, {}) == second.choose(tokens, {})
    assert first.prefix_key(tokens) == second.prefix_key(tokens)


def test_identical_full_block_prefixes_choose_the_same_replica():
    shared = list(range(256))
    policy = PrefixAffinity(REPLICAS, block_size=128)

    left = policy.choose(shared + [10, 11], {})
    right = policy.choose(shared + [99, 100, 101], {})

    assert left == right


def test_difference_after_a_complete_block_affects_placement():
    policy = PrefixAffinity(REPLICAS, block_size=128)
    first = list(range(128)) + [7] * 128
    second = list(range(128)) + [8] * 128

    assert policy.prefix_key(first) != policy.prefix_key(second)
    assert policy.choose(first, {}) != policy.choose(second, {})


def test_incomplete_trailing_block_does_not_change_prefix_key_or_placement():
    complete = list(range(256))
    policy = PrefixAffinity(REPLICAS, block_size=128)

    assert policy.prefix_key(complete + [1]) == policy.prefix_key(complete + [2] * 127)
    assert policy.choose(complete + [1], {}) == policy.choose(complete + [2] * 127, {})


def test_max_prefix_blocks_ignores_unique_suffix_blocks():
    shared = list(range(128))
    first = shared + [7] * 128
    second = shared + [8] * 128
    capped = PrefixAffinity(REPLICAS, block_size=128, max_prefix_blocks=1)

    assert capped.prefix_key(first) == capped.prefix_key(second)
    assert capped.choose(first, {}) == capped.choose(second, {})
    with pytest.raises(ValueError, match="max_prefix_blocks"):
        PrefixAffinity(REPLICAS, block_size=128, max_prefix_blocks=0)


def test_bounded_load_invariant_under_synthetic_arrivals():
    load_factor = 1.25
    replicas = REPLICAS[:4]
    policy = PrefixAffinity(replicas, block_size=128, load_factor=load_factor)
    outstanding = dict.fromkeys(replicas, 0)
    tokens = [42] * 256

    for total in range(1, 101):
        selected = policy.choose(tokens, outstanding)
        outstanding[selected] += 1

        bound = math.ceil(load_factor * total / len(replicas))
        assert max(outstanding.values()) <= bound


def test_policies_require_at_least_one_replica():
    with pytest.raises(ValueError, match="replica"):
        RoundRobin([])
    with pytest.raises(ValueError, match="replica"):
        PrefixAffinity([], block_size=128)
