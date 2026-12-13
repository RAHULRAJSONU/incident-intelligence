# Example 3: Context Pruning & Summarization

This example demonstrates how to dynamically manage context size in agent conversations.

## What You'll Learn

- How to implement sliding window context management
- How to create conversation summaries
- How to score and filter message relevance
- How to enforce token budgets

## Files

- `context_manager.py` - Context management implementation
- `summarizer.py` - Conversation summarization
- `agent_with_context.py` - Agent using context management
- `test_context.py` - Unit tests

## Run the Examples

```bash
# Run the context manager demo
python context_manager.py

# Run the agent example
python agent_with_context.py

# Run tests
py -m pytest test_context.py -v
```