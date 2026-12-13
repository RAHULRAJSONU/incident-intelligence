# Example 1: Retry Logic with Exponential Backoff

This example demonstrates how to implement retry logic with exponential backoff for agent tool calls.

## What You'll Learn

- How to implement retry logic with exponential backoff
- How to add jitter to prevent thundering herd
- How to filter errors for retry eligibility
- How to set max retry limits

## Files

- `retry_policy.py` - Retry policy implementation
- `agent_with_retry.py` - Agent using the retry policy
- `test_retry.py` - Unit tests for retry logic

## Run the Examples

```bash
# Run the retry policy demo
python retry_policy.py

# Run the agent example
python agent_with_retry.py

# Run tests
python -m pytest test_retry.py
```