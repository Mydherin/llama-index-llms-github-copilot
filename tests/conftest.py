"""Pytest configuration for llama-index-llms-github-copilot tests."""

import pytest
from llama_index.llms.github_copilot import GithubCopilot


@pytest.fixture()
def mock_copilot_token(monkeypatch):
    """Mock GitHub Copilot authentication token."""
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN", "gho_test_token")
    monkeypatch.setenv("GITHUB_ENTERPRISE_URL", "https://test.ghe.com")


@pytest.fixture()
def llm():
    """Create a GithubCopilot LLM instance for testing."""
    return GithubCopilot(model="gpt-4", temperature=0.1)
