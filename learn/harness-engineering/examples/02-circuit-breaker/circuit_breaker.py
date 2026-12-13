"""
Circuit Breaker Pattern

This module implements a circuit breaker for agent tool calls.
"""

import time
from enum import Enum
from typing import Callable, Optional, TypeVar
from functools import wraps
from threading import Lock


T = TypeVar('T')


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Circuit tripped, reject requests
    HALF_OPEN = "half_open"  # Testing if service recovered


class CircuitBreakerError(Exception):
    """Raised when circuit breaker is open."""
    pass


class CircuitBreaker:
    """
    Circuit breaker implementation for protecting against cascading failures.
    
    States:
    - CLOSED: Normal operation, requests pass through
    - OPEN: Circuit tripped, requests immediately fail
    - HALF_OPEN: Testing if service recovered, allow one request
    
    Transitions:
    - CLOSED -> OPEN: After consecutive failures exceed threshold
    - OPEN -> HALF_OPEN: After recovery timeout
    - HALF_OPEN -> CLOSED: If test request succeeds
    - HALF_OPEN -> OPEN: If test request fails
    """
    
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        failure_rate_threshold: Optional[float] = None,
        minimum_calls_for_failure_rate: int = 10
    ):
        """
        Initialize circuit breaker.
        
        Args:
            name: Name of the circuit breaker
            failure_threshold: Number of consecutive failures to trip circuit
            recovery_timeout: Seconds to wait before attempting recovery
            half_open_max_calls: Max calls allowed in half-open state
            failure_rate_threshold: Overall failure rate to trip circuit (optional)
            minimum_calls_for_failure_rate: Min calls to evaluate failure rate
        """
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = Lock()
        
        # For failure rate calculation
        self._failure_rate_threshold = failure_rate_threshold
        self._minimum_calls_for_failure_rate = minimum_calls_for_failure_rate
        self._recent_calls: list[tuple[bool, float]] = []  # (success, timestamp)
    
    @property
    def state(self) -> CircuitState:
        """Get current circuit state."""
        with self._lock:
            self._check_state_timeout()
            return self._state
    
    @property
    def failure_count(self) -> int:
        """Get current failure count."""
        return self._failure_count
    
    @property
    def success_count(self) -> int:
        """Get current success count."""
        return self._success_count
    
    def _check_state_timeout(self):
        """Check if circuit should transition from OPEN to HALF_OPEN."""
        if self._state == CircuitState.OPEN and self._last_failure_time:
            elapsed = time.time() - self._last_failure_time
            if elapsed >= self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_calls = 0
    
    def _record_result(self, success: bool):
        """Record a call result."""
        now = time.time()
        
        with self._lock:
            if success:
                self._success_count += 1
                self._failure_count = 0
            else:
                self._failure_count += 1
                self._last_failure_time = now
            
            # For failure rate calculation
            self._recent_calls.append((success, now))
            self._cleanup_old_calls(now)
            
            # Check failure rate threshold
            if self._failure_rate_threshold:
                total_calls = sum(1 for _ in self._recent_calls)
                if total_calls >= self._minimum_calls_for_failure_rate:
                    failure_rate = sum(1 for s, _ in self._recent_calls if not s) / total_calls
                    if failure_rate >= self._failure_rate_threshold:
                        self._state = CircuitState.OPEN
    
    def _cleanup_old_calls(self, now: float, max_age: float = 60.0):
        """Remove old call records."""
        self._recent_calls = [
            (s, t) for s, t in self._recent_calls
            if now - t < max_age
        ]
    
    def _increment_half_open_calls(self) -> bool:
        """Increment half-open call count, return False if max reached."""
        if self._state == CircuitState.HALF_OPEN:
            if self._half_open_calls >= self.half_open_max_calls:
                return False
            self._half_open_calls += 1
        return True
    
    def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """
        Execute function through circuit breaker.
        
        Args:
            func: Function to execute
            *args: Positional arguments
            **kwargs: Keyword arguments
        
        Returns:
            Function result
        
        Raises:
            CircuitBreakerError: If circuit is open
        """
        with self._lock:
            self._check_state_timeout()
            
            if self._state == CircuitState.OPEN:
                raise CircuitBreakerError(
                    f"Circuit '{self.name}' is OPEN. Rejecting request."
                )
            
            if not self._increment_half_open_calls():
                raise CircuitBreakerError(
                    f"Circuit '{self.name}' in HALF_OPEN, max calls reached."
                )
        
        try:
            result = func(*args, **kwargs)
            self._record_result(True)
            
            if self._state == CircuitState.HALF_OPEN:
                with self._lock:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
            
            return result
        
        except Exception as e:
            self._record_result(False)
            
            if self._state == CircuitState.HALF_OPEN:
                with self._lock:
                    self._state = CircuitState.OPEN
                    self._half_open_calls = 0
            
            raise


# Decorator for easy use
def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 30.0,
    name: Optional[str] = None
):
    """
    Decorator to add circuit breaker to a function.
    
    Args:
        failure_threshold: Number of consecutive failures to trip circuit
        recovery_timeout: Seconds to wait before attempting recovery
        name: Name of the circuit breaker (defaults to function name)
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        cb_name = name or func.__name__
        circuit = CircuitBreaker(cb_name, failure_threshold, recovery_timeout)
        
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            return circuit.call(func, *args, **kwargs)
        
        wrapper.circuit_breaker = circuit
        return wrapper
    
    return decorator


# Example usage
class ExternalService:
    """Simulates an external service with intermittent failures."""
    
    def __init__(self, failure_rate: float = 0.3):
        self.failure_rate = failure_rate
        self.call_count = 0
        self.success_count = 0
        self.failure_count = 0
    
    def do_work(self, work: str) -> dict:
        """Simulate work that may fail."""
        self.call_count += 1
        
        if self.call_count % 10 == 0:  # Simulate recovery after failures
            self.failure_rate = 0.1
        
        if self.call_count > 15 and self.call_count < 25:  # Simulate failure window
            self.failure_rate = 0.8
        
        if self.call_count >= 25:  # Simulate recovery
            self.failure_rate = 0.1
        
        if self.call_count > 30:
            self.failure_rate = 0.05  # Stable operation
        
        if self.call_count < 3:
            self.failure_rate = 0.0  # Initial success
        
        import random
        if random.random() < self.failure_rate:
            self.failure_count += 1
            raise ConnectionError(f"Service error for work: {work}")
        
        self.success_count += 1
        return {
            "work": work,
            "status": "success",
            "total_calls": self.call_count
        }


def main():
    """Run circuit breaker examples."""
    print("="*60)
    print("Circuit Breaker Pattern")
    print("="*60)
    
    # Example 1: Basic circuit breaker usage
    print("\n--- Example 1: Basic circuit breaker ---")
    
    service = ExternalService(failure_rate=0.7)
    cb = CircuitBreaker(
        name="external_service",
        failure_threshold=3,
        recovery_timeout=2.0
    )
    
    for i in range(10):
        try:
            result = cb.call(service.do_work, f"task_{i}")
            print(f"Success: {result}")
        except CircuitBreakerError as e:
            print(f"Circuit breaker open: {e}")
        except Exception as e:
            print(f"Error: {e}")
    
    # Example 2: Circuit breaker with decorator
    print("\n--- Example 2: Circuit breaker with decorator ---")
    
    @circuit_breaker(failure_threshold=2, recovery_timeout=1.0, name="api_client")
    def make_api_call(endpoint: str) -> dict:
        import random
        if random.random() < 0.6:
            raise ConnectionError(f"API error for endpoint: {endpoint}")
        return {"endpoint": endpoint, "status": "success"}
    
    for i in range(6):
        try:
            result = make_api_call(f"/api/endpoint_{i}")
            print(f"Success: {result}")
        except CircuitBreakerError as e:
            print(f"Circuit breaker open: {e}")
        except Exception as e:
            print(f"Error: {e}")
    
    # Example 3: Circuit breaker recovery
    print("\n--- Example 3: Circuit breaker recovery ---")
    
    service = ExternalService(failure_rate=0.8)
    cb = CircuitBreaker(
        name="recovery_test",
        failure_threshold=3,
        recovery_timeout=1.0
    )
    
    print("Making requests during failure window...")
    for i in range(8):
        try:
            result = cb.call(service.do_work, f"task_{i}")
            print(f"Success: {result}")
        except CircuitBreakerError as e:
            print(f"Circuit breaker open: {e}")
        except Exception as e:
            print(f"Error: {e}")
    
    print(f"\nCircuit breaker state: {cb.state.value}")
    print(f"Failure count: {cb.failure_count}")
    
    # Wait for recovery timeout
    print("\nWaiting for recovery timeout...")
    time.sleep(1.5)
    
    print(f"\nCircuit breaker state after timeout: {cb.state.value}")
    
    # Try again after recovery
    print("\nTrying after recovery...")
    try:
        result = cb.call(service.do_work, "task_after_recovery")
        print(f"Success: {result}")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()