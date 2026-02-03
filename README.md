# LlamaIndex LLMs Integration: GitHub Copilot

LlamaIndex integration for GitHub Copilot LLM on GitHub Enterprise.

## Installation

### Global Installation

```bash
# Using pip (system-wide)
pip install llama-index-llms-github-copilot

# Using uv (global tool installation)
uv tool install llama-index-llms-github-copilot
```

### Local Development Installation

To use this package from a local path in your project:

```bash
# From your target project directory
uv add --editable ../path/to/llama-index-llms-github-copilot
```

This will add to your `pyproject.toml`:

```toml
[project]
dependencies = [
    "llama-index-llms-github-copilot",
]

[tool.uv.sources]
llama-index-llms-github-copilot = { path = "../path/to/llama-index-llms-github-copilot", editable = true }
```

## Authentication Setup

Before using the library, you need to authenticate with GitHub Copilot:

```bash
# Run authentication setup (generates .copilot_token_cache.json)
python setup_copilot_auth.py

# Check authentication status
python setup_copilot_auth.py status

# Clear saved tokens
python setup_copilot_auth.py clear
```

The script will guide you through the OAuth2 device flow:
1. It will display a user code
2. Open the verification URL in your browser
3. Enter the code and authorize the application
4. Tokens will be saved to `.copilot_token_cache.json`

### Environment Variables

- `GITHUB_ENTERPRISE_URL`: Your GitHub Enterprise URL (default: `https://caixabank.ghe.com`)
- `GITHUB_COPILOT_TOKEN`: OAuth token (if you already have one)

## Usage

### Basic Example

```python
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(
    model="gpt-4",
    temperature=0.1,
)

response = llm.complete("Explain quantum computing in simple terms")
print(response)
```

### Chat Example

```python
from llama_index.core.llms import ChatMessage
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(model="gpt-4")

messages = [
    ChatMessage(role="system", content="You are a helpful assistant."),
    ChatMessage(role="user", content="What is the capital of France?"),
]

response = llm.chat(messages)
print(response.message.content)
```

### Streaming Example

```python
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(model="gpt-4")

response = llm.stream_complete("Write a short poem about Python programming")
for chunk in response:
    print(chunk.delta, end="", flush=True)
```

### Async Example

```python
import asyncio
from llama_index.llms.github_copilot import GithubCopilot

async def main():
    llm = GithubCopilot(model="gpt-4")
    response = await llm.acomplete("What is machine learning?")
    print(response)

asyncio.run(main())
```

## List Available Models

To see all available models in your GitHub Copilot instance:

```bash
python list_copilot_models.py
```

This will display all available models with their capabilities, context limits, and features.

## Development

### Running Tests

```bash
# Install dependencies with uv
uv sync

# Run all tests
uv run tests

# Or use pytest directly
uv run pytest tests/ -v
```

All tests are located in the `tests/` directory and cover:
- Basic LLM functionality
- Streaming (sync and async)
- Chat completions
- Message format conversion
- Authentication handling

### Project Structure

```
llama-index-llms-github-copilot/
├── llama_index/
│   └── llms/
│       └── github_copilot/
│           ├── __init__.py
│           ├── base.py           # Main GithubCopilot LLM class
│           ├── auth.py           # Authentication and token management
│           └── utils.py          # Utility functions
├── tests/                        # Test suite
├── examples/                     # Usage examples
├── setup_copilot_auth.py        # Authentication setup script
├── list_copilot_models.py       # List available models
└── README.md
```

## Configuration

### Custom GitHub Enterprise URL

```python
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(
    model="gpt-4",
    base_url="https://your-company.ghe.com",
)
```

### Custom Token Cache

```python
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(
    model="gpt-4",
    token_cache_file=".my_copilot_cache.json",
)
```

## Available Models

Common models include:
- `gpt-4`, `gpt-4o`, `gpt-4o-mini`
- `gpt-5`, `gpt-5-mini`
- `claude-sonnet-4`, `claude-sonnet-4.5`
- `gemini-2.5-pro`

Run `python list_copilot_models.py` to see the complete list with capabilities.

## License

See LICENSE file.
