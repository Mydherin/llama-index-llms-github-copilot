"""Tests for GitHub Copilot LLM base functionality."""

import pytest
from unittest.mock import Mock, patch, MagicMock

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.github_copilot import GithubCopilot
from llama_index.llms.github_copilot.auth import AuthenticationError


class TestGithubCopilot:
    """Test suite for GithubCopilot LLM."""

    def test_class_name(self):
        """Test class name method."""
        assert GithubCopilot.class_name() == "github_copilot_llm"

    def test_metadata(self, mock_copilot_token):
        """Test LLM metadata."""
        with patch("llama_index.llms.github_copilot.base.CopilotAuth"):
            llm = GithubCopilot(model="gpt-4")
            metadata = llm.metadata

            assert metadata.model_name == "gpt-4"
            assert metadata.context_window > 0
            assert metadata.is_chat_model is True
            assert metadata.system_role == MessageRole.SYSTEM

    def test_initialization_without_auth(self):
        """Test that initialization fails without authentication."""
        with patch(
            "llama_index.llms.github_copilot.base.CopilotAuth"
        ) as mock_auth_class:
            mock_auth = Mock()
            mock_auth.is_authenticated = False
            mock_auth_class.return_value = mock_auth

            with pytest.raises(AuthenticationError):
                GithubCopilot()

    def test_custom_parameters(self, mock_copilot_token):
        """Test initialization with custom parameters."""
        with patch("llama_index.llms.github_copilot.base.CopilotAuth"):
            llm = GithubCopilot(
                model="gpt-3.5-turbo",
                temperature=0.5,
                max_tokens=500,
                timeout=30.0,
            )

            assert llm.model == "gpt-3.5-turbo"
            assert llm.temperature == 0.5
            assert llm.max_tokens == 500
            assert llm.timeout == 30.0

    @patch("llama_index.llms.github_copilot.base.httpx.post")
    def test_chat_basic(self, mock_post, mock_copilot_token):
        """Test basic chat functionality."""
        # Mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"total_tokens": 10},
        }
        mock_post.return_value = mock_response

        with patch("llama_index.llms.github_copilot.base.CopilotAuth") as mock_auth_class:
            mock_auth = Mock()
            mock_auth.is_authenticated = True
            mock_auth.get_token.return_value = "test_token"
            mock_auth.api_endpoint = "https://test.api.com"
            mock_auth_class.return_value = mock_auth

            llm = GithubCopilot()
            messages = [ChatMessage(role=MessageRole.USER, content="Hi")]
            response = llm.chat(messages)

            assert response.message.content == "Hello!"
            assert response.message.role == MessageRole.ASSISTANT

    def test_build_payload(self, mock_copilot_token):
        """Test payload building."""
        with patch("llama_index.llms.github_copilot.base.CopilotAuth"):
            llm = GithubCopilot(model="gpt-4", temperature=0.7)

            messages = [{"role": "user", "content": "Test"}]
            payload = llm._build_payload(messages, stream=False)

            assert payload["model"] == "gpt-4"
            assert payload["temperature"] == 0.7
            assert payload["messages"] == messages
            assert payload["stream"] is False
