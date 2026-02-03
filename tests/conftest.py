"""Pytest configuration for llama-index-llms-github-copilot tests."""

import pytest


@pytest.fixture()
def mock_copilot_token(monkeypatch):
    """Mock GitHub Copilot authentication token."""
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN", "gho_test_token")
    monkeypatch.setenv("GITHUB_ENTERPRISE_URL", "https://test.ghe.com")
