# Implementation Modules

This folder contains detailed guides for implementing and extending NaiveRAG.

## Modules

### 01 - Code Structure
- Directory layout
- Module relationships
- Core classes and interfaces
- Extension points

### 02 - Configuration
- Environment variables
- Configuration reference
- Common patterns
- Validation and testing

### 03 - API Design
- Endpoint documentation
- Request/response formats
- Authentication
- Error handling

## Learning Path

1. Start with **Code Structure** to understand the system
2. Learn **Configuration** for customization
3. Master **API Design** for integration

## Key Concepts

| Concept | Purpose |
|---------|---------|
| Settings | Centralized configuration |
| Models | Domain data structures |
| Services | Business logic |
| Endpoints | HTTP interfaces |
| CLI | Command-line operations |

## Extension Points

- **New document loaders**: Use `@register` decorator
- **New embedding providers**: Implement `Embedder` interface
- **New vector stores**: Implement `VectorStore` interface
- **New LLM providers**: Implement `BaseLLM` interface
- **New retrieval strategies**: Extend `Retriever` class

## Best Practices

- Follow clean architecture principles
- Use dependency injection
- Type hint all function signatures
- Test with pytest fixtures
- Log with structured JSON