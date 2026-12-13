# Practical Examples

This directory contains hands-on implementations of reliability patterns.

## Examples

### 1. Retry Logic (`01-retry-logic/`)
- `retry_policy.py` - Retry policy with exponential backoff
- `agent_with_retry.py` - Agent using retry logic
- `test_retry.py` - Unit tests

### 2. Circuit Breaker (`02-circuit-breaker/`)
- `circuit_breaker.py` - Circuit breaker implementation
- Decorator pattern for easy integration

## Running Examples

```bash
# Example 1: Retry Logic
cd 01-retry-logic
python retry_policy.py
python agent_with_retry.py

# Example 2: Circuit Breaker
cd 02-circuit-breaker
python circuit_breaker.py
```

## Requirements

- Python 3.10+
- pytest (for tests)

## Next Steps

After completing these examples, return to the main curriculum to learn about production failure case studies.