"""
Rate Limiter for Agent Operations

This module implements token bucket and leaky bucket rate limiting algorithms.
"""

import time
import threading
from typing import Optional, Dict
from dataclasses import dataclass
from enum import Enum


class RateLimitStrategy(Enum):
    """Rate limiting strategies."""
    TOKEN_BUCKET = "token_bucket"
    LEAKY_BUCKET = "leaky_bucket"
    FIXED_WINDOW = "fixed_window"
    SLIDING_WINDOW = "sliding_window"


@dataclass
class RateLimitConfig:
    """Configuration for rate limiting."""
    requests_per_second: float = 10.0
    burst_size: int = 20
    window_size: float = 60.0  # seconds
    strategy: RateLimitStrategy = RateLimitStrategy.TOKEN_BUCKET


class TokenBucket:
    """
    Token bucket rate limiter.
    
    - Tokens are added at a fixed rate
    - Requests consume tokens
    - Bucket has maximum capacity (burst size)
    - Excess requests are rejected
    """
    
    def __init__(
        self,
        rate: float,
        capacity: int,
        refill_interval: float = 0.1
    ):
        """
        Initialize token bucket.
        
        Args:
            rate: Tokens added per second
            capacity: Maximum tokens in bucket (burst size)
            refill_interval: How often to refill tokens (seconds)
        """
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.last_refill = time.time()
        self.refill_interval = refill_interval
        self.lock = threading.Lock()
    
    def consume(self, tokens: int = 1) -> bool:
        """
        Try to consume tokens.
        
        Args:
            tokens: Number of tokens to consume
        
        Returns:
            True if tokens were consumed, False if rate limited
        """
        with self.lock:
            self._refill()
            
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False
    
    def _refill(self):
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_refill
        
        tokens_to_add = elapsed * self.rate
        self.tokens = min(self.capacity, self.tokens + tokens_to_add)
        self.last_refill = now
    
    def wait_time(self) -> float:
        """
        Get time until next token is available.
        
        Returns:
            Seconds to wait (0 if tokens available)
        """
        with self.lock:
            self._refill()
            
            if self.tokens >= 1:
                return 0.0
            
            tokens_needed = 1 - self.tokens
            return tokens_needed / self.rate


class LeakyBucket:
    """
    Leaky bucket rate limiter.
    
    - Requests fill a bucket
    - Bucket "leaks" at a constant rate
    - Overflow (bucket full) rejects requests
    - Provides smoother rate limiting than token bucket
    """
    
    def __init__(
        self,
        rate: float,
        capacity: int
    ):
        """
        Initialize leaky bucket.
        
        Args:
            rate: Requests leaked per second
            capacity: Maximum requests in bucket
        """
        self.rate = rate
        self.capacity = capacity
        self.water = 0.0
        self.last_leak = time.time()
        self.lock = threading.Lock()
    
    def add(self) -> bool:
        """
        Try to add a request to the bucket.
        
        Returns:
            True if request accepted, False if rate limited
        """
        with self.lock:
            self._leak()
            
            if self.water < self.capacity:
                self.water += 1.0
                return True
            return False
    
    def _leak(self):
        """Leak water based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_leak
        
        water_leaked = elapsed * self.rate
        self.water = max(0, self.water - water_leaked)
        self.last_leak = now
    
    def wait_time(self) -> float:
        """
        Get time until bucket has space.
        
        Returns:
            Seconds to wait (0 if space available)
        """
        with self.lock:
            self._leak()
            
            if self.water < self.capacity:
                return 0.0
            
            water_over = self.water - self.capacity
            return water_over / self.rate


class AdaptiveRateLimiter:
    """
    Adaptive rate limiter that adjusts based on API responses.
    
    - Tracks success/failure rates
    - Reduces rate when errors increase
    - Increases rate when healthy
    """
    
    def __init__(
        self,
        base_rate: float = 10.0,
        min_rate: float = 1.0,
        max_rate: float = 100.0,
        decay_factor: float = 0.5,
        recovery_factor: float = 1.1
    ):
        """
        Initialize adaptive rate limiter.
        
        Args:
            base_rate: Starting rate (requests/second)
            min_rate: Minimum rate
            max_rate: Maximum rate
            decay_factor: Rate reduction on failure
            recovery_factor: Rate increase on success
        """
        self.base_rate = base_rate
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.decay_factor = decay_factor
        self.recovery_factor = recovery_factor
        
        self.current_rate = base_rate
        self.success_count = 0
        self.failure_count = 0
        self.lock = threading.Lock()
    
    def record_success(self):
        """Record a successful request."""
        with self.lock:
            self.success_count += 1
            self.current_rate = min(
                self.max_rate,
                self.current_rate * self.recovery_factor
            )
    
    def record_failure(self):
        """Record a failed request."""
        with self.lock:
            self.failure_count += 1
            self.current_rate = max(
                self.min_rate,
                self.current_rate * self.decay_factor
            )
    
    def get_rate(self) -> float:
        """Get current rate."""
        return self.current_rate
    
    def get_failure_rate(self) -> float:
        """Get current failure rate."""
        total = self.success_count + self.failure_count
        if total == 0:
            return 0.0
        return self.failure_count / total


class RateLimiter:
    """
    Unified rate limiter supporting multiple strategies.
    """
    
    def __init__(self, config: RateLimitConfig):
        """Initialize rate limiter."""
        self.config = config
        
        if config.strategy == RateLimitStrategy.TOKEN_BUCKET:
            self.limiter = TokenBucket(
                rate=config.requests_per_second,
                capacity=config.burst_size
            )
        elif config.strategy == RateLimitStrategy.LEAKY_BUCKET:
            self.limiter = LeakyBucket(
                rate=config.requests_per_second,
                capacity=config.burst_size
            )
        else:
            raise ValueError(f"Unsupported strategy: {config.strategy}")
    
    def acquire(self) -> bool:
        """
        Try to acquire a rate limit token.
        
        Returns:
            True if allowed, False if rate limited
        """
        return self.limiter.consume() if isinstance(self.limiter, TokenBucket) else self.limiter.add()
    
    def wait(self, timeout: Optional[float] = None) -> bool:
        """
        Wait for rate limit token.
        
        Args:
            timeout: Maximum wait time (None = wait forever)
        
        Returns:
            True if acquired, False if timeout
        """
        wait_time = self.limiter.wait_time()
        
        if wait_time == 0:
            return True
        
        if timeout is not None and wait_time > timeout:
            return False
        
        time.sleep(wait_time)
        return self.acquire()
    
    def get_wait_time(self) -> float:
        """Get estimated wait time."""
        return self.limiter.wait_time()


# Global rate limiter example
class GlobalRateLimiter:
    """Manages rate limiting across multiple users/clients."""
    
    def __init__(self, global_rate: float = 100.0):
        """Initialize global rate limiter."""
        self.global_bucket = TokenBucket(rate=global_rate, capacity=int(global_rate * 2))
        self.user_limits: Dict[str, TokenBucket] = {}
        self.user_rate = 10.0  # Per-user rate
        self.lock = threading.Lock()
    
    def check_user(self, user_id: str) -> bool:
        """Check if user can make request."""
        with self.lock:
            # Check global limit
            if not self.global_bucket.consume():
                return False
            
            # Check user limit
            if user_id not in self.user_limits:
                self.user_limits[user_id] = TokenBucket(
                    rate=self.user_rate,
                    capacity=int(self.user_rate * 2)
                )
            
            return self.user_limits[user_id].consume()
    
    def get_wait_time(self, user_id: str) -> float:
        """Get combined wait time for user."""
        with self.lock:
            global_wait = self.global_bucket.wait_time()
            
            if user_id not in self.user_limits:
                return global_wait
            
            user_wait = self.user_limits[user_id].wait_time()
            return max(global_wait, user_wait)


def main():
    """Run rate limiter examples."""
    print("="*60)
    print("Rate Limiter Examples")
    print("="*60)
    
    # Example 1: Token bucket
    print("\n--- Example 1: Token bucket ---")
    bucket = TokenBucket(rate=5.0, capacity=10)
    
    print("Burst 10 requests:")
    for i in range(12):
        result = bucket.consume()
        print(f"  Request {i+1}: {'allowed' if result else 'rate limited'}")
    
    print("\nWait 2 seconds, then burst again:")
    time.sleep(2)
    for i in range(5):
        result = bucket.consume()
        print(f"  Request {i+1}: {'allowed' if result else 'rate limited'}")
    
    # Example 2: Leaky bucket
    print("\n--- Example 2: Leaky bucket ---")
    leaky = LeakyBucket(rate=2.0, capacity=5)
    
    print("Add 7 requests rapidly:")
    for i in range(7):
        result = leaky.add()
        print(f"  Request {i+1}: {'accepted' if result else 'rejected'}")
    
    print("\nWait 2 seconds, then add more:")
    time.sleep(2)
    for i in range(5):
        result = leaky.add()
        print(f"  Request {i+1}: {'accepted' if result else 'rejected'}")
    
    # Example 3: Rate limiter with strategy
    print("\n--- Example 3: Unified rate limiter ---")
    config = RateLimitConfig(
        requests_per_second=5.0,
        burst_size=10,
        strategy=RateLimitStrategy.TOKEN_BUCKET
    )
    limiter = RateLimiter(config)
    
    print("Making 15 rapid requests:")
    for i in range(15):
        result = limiter.acquire()
        print(f"  Request {i+1}: {'allowed' if result else 'rate limited'}")
    
    # Example 4: Global rate limiter
    print("\n--- Example 4: Global rate limiter ---")
    global_limiter = GlobalRateLimiter(global_rate=20.0)
    
    print("Simulating multiple users:")
    users = ["user1", "user2", "user3"]
    
    for i in range(25):
        user = users[i % 3]
        result = global_limiter.check_user(user)
        print(f"  {user} request {i+1}: {'allowed' if result else 'rate limited'}")


if __name__ == "__main__":
    main()