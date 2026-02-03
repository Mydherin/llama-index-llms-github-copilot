# Test Suite

This directory contains all tests for `llama-index-llms-github-copilot`.

## Test Files

### Unit Tests

- **`test_base.py`** - Unit tests for the `GithubCopilot` LLM class
  - Tests model initialization
  - Tests parameter validation
  - Tests metadata methods

- **`test_utils.py`** - Unit tests for utility functions
  - Message conversion functions
  - Model metadata helpers
  - Context window calculations

### Integration Tests

- **`test_integration.py`** - Basic integration test
  - Package import verification
  - LLM initialization
  - Single API call test
  - Metadata retrieval

- **`test_comprehensive.py`** - Comprehensive integration test suite
  - ✅ Sync completion
  - ✅ Sync chat
  - ✅ Sync streaming (complete + chat)
  - ✅ Async completion
  - ✅ Async chat
  - ✅ Async streaming (complete + chat)
  - ✅ Parallel async requests
  - ✅ Metadata verification

## Running Tests

### All Tests
```bash
# Run with pytest (when pytest is installed)
pytest tests/

# Or run individual test files
python tests/test_integration.py
python tests/test_comprehensive.py
```

### Individual Tests
```bash
# Quick integration test
python tests/test_integration.py

# Comprehensive test suite (all functionality)
python tests/test_comprehensive.py

# Unit tests only
pytest tests/test_base.py tests/test_utils.py
```

## Prerequisites

Before running tests, ensure you're authenticated:

```bash
# Check authentication status
python -m llama_index.llms.github_copilot status

# If not authenticated, run setup
python -m llama_index.llms.github_copilot setup
```

## Test Configuration

- **`conftest.py`** - Pytest configuration and fixtures
- **`__init__.py`** - Marks the directory as a Python package

## Coverage

The test suite covers:
- ✅ OAuth authentication flow
- ✅ Token caching and refresh
- ✅ Sync/async operations
- ✅ Streaming responses
- ✅ Message conversion
- ✅ Error handling
- ✅ Parallel requests
- ✅ Model metadata

## Notes

- Integration tests require valid GitHub Copilot authentication
- Tests make real API calls to GitHub Enterprise
- Comprehensive tests may take 30-60 seconds due to API calls
