"""
Retry Policy with Exponential Backoff

This module implements a robust retry policy with exponential backoff,
jitter, and error filtering for agent tool calls.
"""

import time
import random
from typing import Callable, Any, Optional, TypeVar, cast
from functools import wraps

T = TypeVar('T')


class RetryError(Exception):
    """Raised when all retry attempts have been exhausted."""
    def __init__(self, message: str, last_error: Optional[Exception] = None):
        super().__init__(message)
        self.last_error = last_error


def retry(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    retryable_exceptions: tuple = (ConnectionError, TimeoutError),
    retryable_error_codes: Optional[list] = None
):
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        jitter: Whether to add random jitter to delays
        retryable_exceptions: Tuple of exceptions that should trigger a retry
        retryable_error_codes: List of error codes that should trigger a retry
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_error = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_error = e
                    if attempt < max_retries:
                        delay = calculate_delay(
                            attempt, base_delay, max_delay, jitter
                        )
                        print(f"Attempt {attempt + 1} failed: {e}. "
                              f"Retrying in {delay:.2f}s...")
                        time.sleep(delay)
                    else:
                        raise RetryError(
                            f"All {max_retries + 1} attempts failed",
                            last_error=last_error
                        )
                except Exception as e:
                    # Non-retryable exception, fail fast
                    if retryable_error_codes:
                        error_code = getattr(e, 'code', None)
                        if error_code is None or error_code not in retryable_error_codes:
                            raise
                    last_error = e
                    raise
            
            raise RetryError(
                f"All {max_retries + 1} attempts failed",
                last_error=last_error
            )
        
        return wrapper
    return decorator


def calculate_delay(
    attempt: int,
    base_delay: float,
    max_delay: float,
    jitter: bool = True
) -> float:
    """
    Calculate delay for current attempt using exponential backoff.
    
    Args:
        attempt: Current attempt number (0-indexed)
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        jitter: Whether to add random jitter
    
    Returns:
        Delay in seconds
    """
    # Exponential backoff: base_delay * 2^attempt
    delay = base_delay * (2 ** attempt)
    
    # Cap at max_delay
    delay = min(delay, max_delay)
    
    # Add jitter to prevent thundering herd
    if jitter:
        jitter_amount = delay * 0.1 * random.random()
        delay = delay + jitter_amount
    
    return delay


# Example usage with a simulated API call
class MockAPIClient:
    """Mock API client that simulates intermittent failures."""
    
    def __init__(self, failure_rate: float = 0.3):
        self.failure_rate = failure_rate
        self.attempt_count = 0
    
    @retry(
        max_retries=3,
        base_delay=0.5,
        max_delay=10.0,
        retryable_exceptions=(ConnectionError, TimeoutError)
    )
    def call_api(self, endpoint: str) -> dict:
        """Simulate an API call with intermittent failures."""
        self.attempt_count += 1
        
        # Simulate failure
        if random.random() < self.failure_rate:
            raise ConnectionError(f"Simulated connection failure on attempt {self.attempt_count}")
        
        return {
            "endpoint": endpoint,
            "attempt": self.attempt_count,
            "success": True
        }


def main():
    """Run retry policy examples."""
    print("=" * 60)
    print("Retry Policy with Exponential Backoff")
    print("=" * 60)
    
    # Example 1: Successful retry
    print("\n--- Example 1: Successful retry (low failure rate) ---")
    client1 = MockAPIClient(failure_rate=0.2)
    try:
        result = client1.call_api("/data")
        print(f"Success: {result}")
    except RetryError as e:
        print(f"Failed after all retries: {e}")
    
    # Example 2: Persistent failure
    print("\n--- Example 2: Persistent failure (high failure rate) ---")
    client2 = MockAPIClient(failure_rate=0.9)
    try:
        result = client2.call_api("/data")
        print(f"Success: {result}")
    except RetryError as e:
        print(f"Failed after all retries: {e}")
        print(f"Last error: {e.last_error}")
    
    # Example 3: Custom error filtering
    print("\n--- Example 3: Custom error filtering ---")
    
    class CustomAPIError(Exception):
        """Custom exception with error code."""
        def __init__(self, code: str, message: str):
            super().__init__(message)
            self.code = code
    
    class CustomErrorFilter:
        def __init__(self):
            self.retry_count = 0
        
        @retry(
            max_retries=2,
            base_delay=0.1,
            retryable_exceptions=(CustomAPIError,),
            retryable_error_codes=["RATE_LIMIT", "TRANSIENT"]
        )
        def process_request(self, error_type: str):
            """Process request that may fail with different error types."""
            self.retry_count += 1
            
            if error_type == "RATE_LIMIT":
                raise CustomAPIError("RATE_LIMIT", "Rate limit exceeded")
            elif error_type == "PERMANENT":
                raise CustomAPIError("PERMANENT", "Permanent error")
            elif error_type == "TRANSIENT":
                raise CustomAPIError("TRANSIENT", "Transient error")
            else:
                return {"status": "success"}
    
    # Test RATE_LIMIT (should retry)
    print("Processing RATE_LIMIT error...")
    try:
        client = CustomErrorFilter()
        result = client.process_request("RATE_LIMIT")
        print(f"Success: {result}")
    except RetryError as e:
        print(f"Failed: {e}")
    
    # Test PERMANENT (should fail fast)
    print("\nProcessing PERMANENT error...")
    try:
        client = CustomErrorFilter()
        result = client.process_request("PERMANENT")
        print(f"Success: {result}")
    except RetryError as e:
        print(f"Failed: {e}")


if __name__ == "__main__":
    main()