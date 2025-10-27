"""
LRU Cache implementation for range sum queries with performance comparison.

This module demonstrates the performance benefits of using LRU caching
for repeated range sum queries with occasional updates.
"""

import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Tuple, Callable


@dataclass
class BenchmarkConfig:
    """Configuration parameters for benchmarking."""
    array_size: int = 100_000
    num_queries: int = 50_000
    cache_capacity: int = 1_000
    hot_pool_size: int = 30
    hot_query_probability: float = 0.95
    update_probability: float = 0.03
    max_hot_width: int = 1_000
    random_seed: int = 42


class LRUCache:
    """
    LRU (Least Recently Used) Cache implementation using OrderedDict.

    This cache automatically evicts the least recently used items when capacity is reached.
    Uses OrderedDict.move_to_end() for O(1) reordering operations.
    """

    def __init__(self, capacity: int):
        """
        Initialize LRU cache with given capacity.

        Args:
            capacity: Maximum number of items to store in cache
        """
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key: Tuple[int, int]) -> int:
        """
        Get value from cache and mark as recently used.

        Args:
            key: Cache key to retrieve

        Returns:
            Cached value or -1 if not found
        """
        if key not in self.cache:
            return -1

        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key: Tuple[int, int], value: int) -> None:
        """
        Store key-value pair in cache, evicting LRU item if at capacity.

        Args:
            key: Cache key
            value: Value to store
        """
        if key in self.cache:
            self.cache[key] = value
            self.cache.move_to_end(key)
        else:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)  # Remove least recently used
            self.cache[key] = value

    def invalidate_overlapping_ranges(self, index: int) -> int:
        """
        Remove all cached ranges that contain the given index.

        Args:
            index: Array index that was updated

        Returns:
            Number of cache entries invalidated
        """
        # Collect keys to remove (can't modify dict during iteration)
        keys_to_remove = [
            key for key in self.cache.keys()
            if key[0] <= index <= key[1]
        ]

        for key in keys_to_remove:
            del self.cache[key]

        return len(keys_to_remove)


def generate_queries(
    array_size: int,
    num_queries: int,
    hot_pool_size: int = 30,
    hot_probability: float = 0.95,
    update_probability: float = 0.03,
    max_hot_width: int = 1000
) -> List[Tuple[str, int, int]]:
    """
    Generate a realistic query workload with hot ranges and updates.

    Args:
        array_size: Size of the array being queried
        num_queries: Number of queries to generate
        hot_pool_size: Number of frequently accessed ranges
        hot_probability: Probability of querying a hot range (0-1)
        update_probability: Probability of an update operation (0-1)
        max_hot_width: Maximum width of hot ranges

    Returns:
        List of queries as (operation, param1, param2) tuples
    """
    # Generate hot ranges that will be queried frequently
    hot_ranges = []
    for _ in range(hot_pool_size):
        left = random.randint(0, array_size - 1)
        right = min(array_size - 1, left + random.randint(0, max_hot_width))
        hot_ranges.append((left, right))

    queries = []
    for _ in range(num_queries):
        if random.random() < update_probability:
            # Update operation
            index = random.randint(0, array_size - 1)
            value = random.randint(1, 100)
            queries.append(("Update", index, value))
        else:
            # Range sum query
            if random.random() < hot_probability:
                # Query a hot range
                left, right = random.choice(hot_ranges)
            else:
                # Query a random range
                left = random.randint(0, array_size - 1)
                right = random.randint(left, array_size - 1)
            queries.append(("Range", left, right))

    return queries


def compute_range_sum(array: List[int], left: int, right: int) -> int:
    """Compute sum of array elements in range [left, right]."""
    return sum(array[left:right + 1])


def update_array(array: List[int], index: int, value: int) -> None:
    """Update array element at given index."""
    array[index] = value


def compute_range_sum_cached(
    array: List[int],
    left: int,
    right: int,
    cache: LRUCache
) -> int:
    """
    Compute range sum using LRU cache.

    Args:
        array: Input array
        left: Left boundary of range (inclusive)
        right: Right boundary of range (inclusive)
        cache: LRU cache instance

    Returns:
        Sum of elements in range [left, right]
    """
    key = (left, right)
    cached_value = cache.get(key)

    if cached_value != -1:
        return cached_value

    result = sum(array[left:right + 1])
    cache.put(key, result)
    return result


def update_array_cached(
    array: List[int],
    index: int,
    value: int,
    cache: LRUCache
) -> None:
    """
    Update array element and invalidate affected cache entries.

    Args:
        array: Input array
        index: Index to update
        value: New value
        cache: LRU cache instance
    """
    array[index] = value
    cache.invalidate_overlapping_ranges(index)


@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    elapsed_time: float
    checksum: int
    description: str


def run_benchmark(
    array: List[int],
    queries: List[Tuple[str, int, int]],
    range_func: Callable,
    update_func: Callable,
    description: str
) -> BenchmarkResult:
    """
    Run a benchmark with given query functions.

    Args:
        array: Input array (will be modified by updates)
        queries: List of queries to execute
        range_func: Function to compute range sums
        update_func: Function to update array elements
        description: Description of the benchmark

    Returns:
        BenchmarkResult with timing and checksum
    """
    checksum = 0
    start_time = time.perf_counter()

    for operation, param1, param2 in queries:
        if operation == "Range":
            checksum ^= range_func(array, param1, param2)
        else:  # Update
            update_func(array, param1, param2)

    elapsed_time = time.perf_counter() - start_time

    return BenchmarkResult(
        elapsed_time=elapsed_time,
        checksum=checksum,
        description=description
    )


def print_results(baseline: BenchmarkResult, optimized: BenchmarkResult) -> None:
    """
    Print benchmark comparison results.

    Args:
        baseline: Results from baseline implementation
        optimized: Results from optimized implementation
    """
    speedup = baseline.elapsed_time / optimized.elapsed_time if optimized.elapsed_time > 0 else float('inf')

    print(f"{baseline.description:25s} {baseline.elapsed_time:10.2f} с")
    print(f"{optimized.description:25s} {optimized.elapsed_time:10.2f} с")
    print(f"Прискорення:         ×{speedup:10.2f}\n")
    print("=== ПЕРЕВІРКА КОРЕКТНОСТІ ===")
    print(f"Контрольна сума XOR (без кешу):    {baseline.checksum}")
    print(f"Контрольна сума XOR (з LRU-кешем): {optimized.checksum}")

    if baseline.checksum == optimized.checksum:
        print("✓ Контрольні суми співпадають")
    else:
        print("✗ ПОМИЛКА: Контрольні суми не співпадають!")


def main():
    """Main benchmark execution."""
    config = BenchmarkConfig()
    random.seed(config.random_seed)

    # Generate test data
    array_no_cache = [random.randint(1, 100) for _ in range(config.array_size)]
    array_with_cache = list(array_no_cache)

    # Generate query workload
    queries = generate_queries(
        array_size=config.array_size,
        num_queries=config.num_queries,
        hot_pool_size=config.hot_pool_size,
        hot_probability=config.hot_query_probability,
        update_probability=config.update_probability,
        max_hot_width=config.max_hot_width
    )

    # Benchmark without cache
    baseline_result = run_benchmark(
        array=array_no_cache,
        queries=queries,
        range_func=compute_range_sum,
        update_func=update_array,
        description="Без кешу (База):"
    )

    # Benchmark with LRU cache
    cache = LRUCache(capacity=config.cache_capacity)
    optimized_result = run_benchmark(
        array=array_with_cache,
        queries=queries,
        range_func=lambda arr, l, r: compute_range_sum_cached(arr, l, r, cache),
        update_func=lambda arr, i, v: update_array_cached(arr, i, v, cache),
        description="З LRU-кешем:"
    )

    # Print comparison
    print_results(baseline_result, optimized_result)


if __name__ == "__main__":
    main()