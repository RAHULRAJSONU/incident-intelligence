# Example 4: Rate Limiting & Throttling

This example demonstrates rate limiting for agent operations.

## What You'll Learn

- Token bucket algorithm implementation
- Leaky bucket algorithm implementation
- Adaptive rate limiting based on API responses
- Per-user and global rate limiting

## Files

- `rate_limiter.py` - Rate limiting implementation
- `agent_with_rate_limit.py` - Agent with rate limiting
- `test_rate_limit.py` - Unit tests

## Run the Examples

```bash
# Run the rate limiter demo
python rate_limiter.py

# Run the agent example
python agent_with_rate_limit.py

# Run tests
py -m pytest test_rate_limit.py -v
```