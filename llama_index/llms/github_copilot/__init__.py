"""LlamaIndex LLMs Integration for GitHub Copilot."""

from llama_index.llms.github_copilot.base import GithubCopilot
from llama_index.llms.github_copilot.auth import CopilotAuth, AuthenticationError

__all__ = ["GithubCopilot", "CopilotAuth", "AuthenticationError"]
