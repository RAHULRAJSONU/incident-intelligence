# Contributing to NaiveRAG Learning Materials

Thank you for your interest in improving these learning materials!

## Structure

```
learn/naiverag/
├── README.md                 # Main guide
├── cheatsheet.md             # Quick reference
├── CONTRIBUTING.md           # This file
├── modules/                  # Learning modules
│   ├── 01-architecture/      # System architecture
│   ├── 02-ingestion/         # Document ingestion
│   ├── 03-retrieval/         # Query retrieval
│   ├── 04-generation/        # Answer generation
│   ├── 05-production/        # Production deployment
│   └── 06-implementation/    # Implementation details
```

## Adding New Content

1. **Choose the right module** based on the topic
2. **Follow existing patterns** for code examples and formatting
3. **Include code snippets** in Python with proper syntax highlighting
4. **Add mermaid diagrams** for visual concepts where helpful
5. **Include tests** for code examples

## Code Examples

```python
# Always include complete, working examples
def example_function():
    """Example function with docstring."""
    pass
```

## Testing

Run tests to verify examples:

```bash
# Test Python code examples
pytest tests/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests
5. Submit a pull request

## Style Guide

- Use active voice
- Keep sentences concise
- Include practical examples
- Add diagrams for complex concepts
- Document all public APIs

## Questions?

Open an issue for discussion.