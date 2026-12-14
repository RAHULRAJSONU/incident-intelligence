"""
Tests for Retry Logic

Run with: python -m pytest test_retry.py -v
"""

import pytest
import time
from unittest.mock import patch
from retry_policy import retry, RetryError, calculate_delay, MockAPIClient


class TestCalculateDelay:
    """Tests for the calculate_delay function."""
    
    def test_delay_increases_exponentially(self):
        """Verify delay increases with each attempt."""
        base_delay = 1.0
        max_delay = 60.0
        
        delay_0 = calculate_delay(0, base_delay, max_delay, jitter=False)
        delay_1 = calculate_delay(1, base_delay, max_delay, jitter=False)
        delay_2 = calculate_delay(2, base_delay, max_delay, jitter=False)
        
        assert delay_1 > delay_0
        assert delay_2 > delay_1
        assert delay_1 == 2.0  # 1.0 * 2^1
        assert delay_2 == 4.0  # 1.0 * 2^2
    
    def test_delay_capped_at_max(self):
        """Verify delay is capped at max_delay."""
        base_delay = 1.0
        max_delay = 5.0
        
        delay = calculate_delay(10, base_delay, max_delay, jitter=False)
        assert delay == max_delay
    
    def test_jitter_added(self):
        """Verify jitter is added to delay."""
        base_delay = 1.0
        max_delay = 60.0
        
        delays = [calculate_delay(0, base_delay, max_delay, jitter=True) for _ in range(10)]
        
        # All delays should be slightly above base_delay
        assert all(d > base_delay for d in delays)
        # Delays should vary slightly due to jitter
        assert len(set(delays)) > 1


class TestRetryDecorator:
    """Tests for the retry decorator."""
    
    def test_success_on_first_attempt(self):
        """Verify function succeeds on first attempt."""
        @retry(max_retries=3, base_delay=0.01)
        def always_succeeds():
            return "success"
        
        result = always_succeeds()
        assert result == "success"
    
    def test_success_after_retry(self):
        """Verify function succeeds after retries."""
        attempts = 0
        
        @retry(max_retries=3, base_delay=0.01)
        def succeeds_on_third_attempt():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise ConnectionError("Transient failure")
            return "success"
        
        result = succeeds_on_third_attempt()
        assert result == "success"
        assert attempts == 3
    
    def test_failure_after_max_retries(self):
        """Verify RetryError after max retries."""
        attempts = 0
        
        @retry(max_retries=2, base_delay=0.01)
        def always_fails():
            nonlocal attempts
            attempts += 1
            raise ConnectionError("Always fails")
        
        with pytest.raises(RetryError) as exc_info:
            always_fails()
        
        assert "All 3 attempts failed" in str(exc_info.value)
        assert attempts == 3
        assert isinstance(exc_info.value.last_error, ConnectionError)
    
    def test_non_retryable_exception(self):
        """Verify non-retryable exceptions fail immediately."""
        attempts = 0
        
        @retry(
            max_retries=3,
            base_delay=0.01,
            retryable_exceptions=(ConnectionError,)
        )
        def raises_value_error():
            nonlocal attempts
            attempts += 1
            raise ValueError("Not retryable")
        
        with pytest.raises(ValueError):
            raises_value_error()
        
        assert attempts == 1  # Fail immediately
    
    def test_delay_calculation(self):
        """Verify delay increases correctly."""
        start_time = time.time()
        
        @retry(max_retries=2, base_delay=0.05)
        def fails_twice():
            if attempts[0] < 2:
                attempts[0] += 1
                raise ConnectionError("Fail")
            return "success"
        
        attempts = [0]
        result = fails_twice()
        
        elapsed = time.time() - start_time
        assert result == "success"
        # Should have taken at least 0.05 + 0.1 = 0.15 seconds
        assert elapsed >= 0.1


class TestMockAPIClient:
    """Tests for the mock API client."""
    
    def test_client_with_high_success_rate(self):
        """Verify client succeeds deterministically when RNG exceeds failure_rate."""
        client = MockAPIClient(failure_rate=0.1)
        with patch("retry_policy.random.random", return_value=0.5), patch("retry_policy.time.sleep"):
            result = client.call_api("/test")
        
        assert result["success"] is True
        assert result["endpoint"] == "/test"
    
    def test_client_with_low_success_rate(self):
        """Verify client raises RetryError when every attempt fails."""
        client = MockAPIClient(failure_rate=0.9)
        
        with patch("retry_policy.random.random", return_value=0.1), patch("retry_policy.time.sleep"):
            with pytest.raises(RetryError):
                client.call_api("/test")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])