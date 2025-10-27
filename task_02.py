"""
Sliding Window Rate Limiter implementation for message throttling.

This module implements a rate limiter using the sliding window algorithm,
which provides precise control over request rates without the sudden bursts
that fixed window approaches can allow.
"""

import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional


class SlidingWindowRateLimiter:
    """
    Rate limiter using sliding window algorithm.

    This implementation tracks request timestamps for each user and enforces
    a maximum number of requests within a sliding time window. Old requests
    are automatically cleaned up as the window slides forward.

    Time Complexity:
        - can_send_message: O(k) where k is the number of old timestamps to remove
        - record_message: O(k) where k is the number of old timestamps to remove
        - time_until_next_allowed: O(k) where k is the number of old timestamps to remove

    Space Complexity: O(n * m) where n is number of users and m is max_requests
    """

    def __init__(self, window_size: int = 10, max_requests: int = 1):
        """
        Initialize rate limiter.

        Args:
            window_size: Time window in seconds
            max_requests: Maximum number of requests allowed within the window

        Raises:
            ValueError: If window_size or max_requests are not positive
        """
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if max_requests <= 0:
            raise ValueError("max_requests must be positive")

        self.window_size = window_size
        self.max_requests = max_requests
        self.request_history: Dict[str, deque] = {}

    def _cleanup_old_requests(self, user_id: str, current_time: float) -> None:
        """
        Remove requests that are outside the current time window.

        Args:
            user_id: Unique identifier for the user
            current_time: Current timestamp
        """
        user_queue = self.request_history.get(user_id)
        if user_queue is None:
            return

        cutoff_time = current_time - self.window_size

        # Remove all timestamps older than the cutoff
        while user_queue and user_queue[0] <= cutoff_time:
            user_queue.popleft()

        # Clean up empty queues to save memory
        if not user_queue:
            del self.request_history[user_id]

    def can_send_message(self, user_id: str) -> bool:
        """
        Check if a user can send a message without recording it.

        Args:
            user_id: Unique identifier for the user

        Returns:
            True if the user can send a message, False otherwise
        """
        current_time = time.time()
        self._cleanup_old_requests(user_id, current_time)

        user_queue = self.request_history.get(user_id)
        if user_queue is None:
            return True

        return len(user_queue) < self.max_requests

    def record_message(self, user_id: str) -> bool:
        """
        Attempt to record a message for a user.

        This method checks if the user is within rate limits and, if so,
        records the message timestamp and returns True. Otherwise, returns False.

        Args:
            user_id: Unique identifier for the user

        Returns:
            True if message was recorded (within rate limit), False otherwise
        """
        current_time = time.time()
        self._cleanup_old_requests(user_id, current_time)

        # Get or create the user's request queue
        user_queue = self.request_history.setdefault(user_id, deque())

        if len(user_queue) < self.max_requests:
            user_queue.append(current_time)
            return True

        return False

    def time_until_next_allowed(self, user_id: str) -> float:
        """
        Calculate time until the user can send another message.

        Args:
            user_id: Unique identifier for the user

        Returns:
            Seconds to wait before next message is allowed (0.0 if allowed now)
        """
        current_time = time.time()
        self._cleanup_old_requests(user_id, current_time)

        user_queue = self.request_history.get(user_id)

        # User can send immediately if under limit
        if user_queue is None or len(user_queue) < self.max_requests:
            return 0.0

        # Calculate when the oldest request will expire
        oldest_timestamp = user_queue[0]
        time_to_wait = self.window_size - (current_time - oldest_timestamp)

        return max(0.0, time_to_wait)

    def get_user_count(self) -> int:
        """Get the number of users currently being tracked."""
        return len(self.request_history)

    def reset_user(self, user_id: str) -> bool:
        """
        Reset rate limit state for a specific user.

        Args:
            user_id: Unique identifier for the user

        Returns:
            True if user was found and reset, False otherwise
        """
        if user_id in self.request_history:
            del self.request_history[user_id]
            return True
        return False

    def reset_all(self) -> None:
        """Reset rate limit state for all users."""
        self.request_history.clear()


@dataclass
class SimulationConfig:
    """Configuration for rate limiter simulation."""
    window_size: int = 10
    max_requests: int = 1
    num_users: int = 5
    messages_per_phase: int = 10
    min_delay: float = 0.1
    max_delay: float = 1.0
    wait_between_phases: int = 4
    random_seed: Optional[int] = None


def simulate_message_flow(config: SimulationConfig) -> None:
    """
    Simulate a realistic message flow with multiple users.

    Args:
        config: Simulation configuration parameters
    """
    if config.random_seed is not None:
        random.seed(config.random_seed)

    # Create rate limiter
    limiter = SlidingWindowRateLimiter(
        window_size=config.window_size,
        max_requests=config.max_requests
    )

    print("\n=== Симуляція потоку повідомлень ===")
    print(f"Налаштування: {config.max_requests} повідомлення на {config.window_size} секунд\n")

    # Phase 1: Initial burst of messages
    for message_id in range(1, config.messages_per_phase + 1):
        # Rotate through users
        user_id = str((message_id - 1) % config.num_users + 1)

        # Try to send message
        success = limiter.record_message(user_id)
        wait_time = limiter.time_until_next_allowed(user_id)

        # Format output
        status = "✓" if success else f"× (очікування {wait_time:.1f}с)"
        print(f"Повідомлення {message_id:2d} | Користувач {user_id} | {status}")

        # Random delay between messages
        time.sleep(random.uniform(config.min_delay, config.max_delay))

    # Wait between phases
    print(f"\nОчікуємо {config.wait_between_phases} секунди...")
    time.sleep(config.wait_between_phases)

    # Phase 2: Messages after partial window expiration
    print("\n=== Нова серія повідомлень після очікування ===")
    start_id = config.messages_per_phase + 1
    end_id = start_id + config.messages_per_phase

    for message_id in range(start_id, end_id):
        user_id = str((message_id - 1) % config.num_users + 1)

        success = limiter.record_message(user_id)
        wait_time = limiter.time_until_next_allowed(user_id)

        status = "✓" if success else f"× (очікування {wait_time:.1f}с)"
        print(f"Повідомлення {message_id:2d} | Користувач {user_id} | {status}")

        time.sleep(random.uniform(config.min_delay, config.max_delay))

    # Print summary
    print(f"\n=== Підсумок ===")
    print(f"Всього користувачів у системі: {limiter.get_user_count()}")


def main():
    """Main execution function."""
    config = SimulationConfig()
    simulate_message_flow(config)


if __name__ == "__main__":
    main()
