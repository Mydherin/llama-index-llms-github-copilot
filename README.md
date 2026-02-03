# LlamaIndex LLMs Integration: GitHub Copilot

LlamaIndex integration for GitHub Copilot on **GitHub Enterprise (GHE)**. Uses OAuth Device Flow for authentication and provides seamless integration with LlamaIndex workflows.

## Installation

```bash
pip install llama-index-llms-github-copilot
```

## Quick Start

### 1. Authentication Setup

First, authenticate with GitHub Copilot using OAuth Device Flow:

```bash
python -m llama_index.llms.github_copilot setup
```

This will:
1. Display a device code and URL
2. Wait for you to authorize the application
3. Save the tokens locally

### 2. Basic Usage

```python
from llama_index.llms.github_copilot import GithubCopilot

# Initialize the LLM
llm = GithubCopilot(model="gpt-4", temperature=0.7)

# Simple completion
response = llm.complete("Explain Python in one sentence")
print(response.text)

# Chat interface
from llama_index.core.llms import ChatMessage

messages = [
    ChatMessage(role="system", content="You are a helpful assistant."),
    ChatMessage(role="user", content="What is LlamaIndex?"),
]
response = llm.chat(messages)
print(response.message.content)
```

### 3. Streaming

```python
# Stream completions
for chunk in llm.stream_complete("Write a haiku about coding"):
    print(chunk.delta, end="", flush=True)

# Stream chat
messages = [ChatMessage(role="user", content="Count from 1 to 5")]
for chunk in llm.stream_chat(messages):
    print(chunk.delta, end="", flush=True)
```

### 4. Async Support

```python
import asyncio

async def main():
    llm = GithubCopilot(model="gpt-4")
    
    # Async completion
    response = await llm.acomplete("What is AI?")
    print(response.text)
    
    # Async streaming
    async for chunk in await llm.astream_complete("Explain async programming"):
        print(chunk.delta, end="", flush=True)

asyncio.run(main())
```

## Configuration

### Environment Variables

```bash
# Required: GitHub Enterprise URL (default: https://caixabank.ghe.com)
export GITHUB_ENTERPRISE_URL=https://your-company.ghe.com

# Optional: OAuth token (if not using interactive setup)
export GITHUB_COPILOT_TOKEN=gho_xxxxxxxxxxxx
```

### Custom Configuration

```python
from llama_index.llms.github_copilot import GithubCopilot

llm = GithubCopilot(
    model="gpt-4",
    temperature=0.7,
    max_tokens=1000,
    base_url="https://your-company.ghe.com",
    token_cache_file=".custom_token_cache.json",
    timeout=120.0,
)
```

## Available Models

The integration supports all models available through GitHub Copilot:
- `gpt-4`
- `gpt-4-turbo`
- `gpt-3.5-turbo`
- `claude-3.5-sonnet`
- And more...

Check with your GitHub Enterprise administrator for available models.

## Advanced Features

### Reasoning Token Support

For advanced reasoning models (Claude 4.5, o1, o3), the integration captures reasoning tokens:

```python
response = llm.complete("Solve this complex problem...")
if hasattr(response, 'raw') and 'reasoning' in response.raw:
    print("Reasoning:", response.raw['reasoning'])
```

### Automatic Token Refresh

Tokens are automatically refreshed when expired (401 errors). The integration handles this transparently.

### Custom Retry Configuration

```python
llm = GithubCopilot(
    model="gpt-4",
    max_retries=3,  # Number of retries on token expiration
)
```

## CLI Commands

```bash
# Setup authentication
python -m llama_index.llms.github_copilot setup

# Check token status
python -m llama_index.llms.github_copilot status

# Logout (clear tokens)
python -m llama_index.llms.github_copilot logout
```

## Architecture

This integration follows the same architecture as `langchain-github-copilot`:

1. **OAuth Token** (long-lived): Stored in environment variable or `.env` file
2. **Copilot API Token** (short-lived): Cached in `.copilot_token_cache.json`, auto-refreshed

The integration uses OAuth Device Flow (not Personal Access Tokens) for authentication.

## Troubleshooting

### "No authentication tokens found"

Run the setup command first:
```bash
python -m llama_index.llms.github_copilot setup
```

Or set the environment variable:
```bash
export GITHUB_COPILOT_TOKEN=gho_xxxxxxxxxxxx
```

### "ModuleNotFoundError: llama_index.core"

Make sure `llama-index-core` is installed:
```bash
pip install llama-index-core
```

### Token expired (401 error)

The integration automatically refreshes expired tokens. If you continue to get 401 errors:
```bash
python -m llama_index.llms.github_copilot logout
python -m llama_index.llms.github_copilot setup
```

### Streaming not working

Make sure you're using the latest version. Streaming requires the context managers to be properly handled in the generator functions.

## Examples

See the `examples/` directory for more comprehensive examples:
- `basic_usage.py` - Basic completion, chat, and streaming
- `async_usage.py` - Async operations and parallel requests
- `rag_example.py` - RAG pipeline integration

## License

MIT
