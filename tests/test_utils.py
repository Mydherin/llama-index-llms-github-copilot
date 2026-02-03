"""Tests for utility functions."""

import pytest

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.core.base.llms.types import TextBlock, ImageBlock
from llama_index.llms.github_copilot.utils import (
    get_model_context_size,
    is_chat_model,
    is_function_calling_model,
    to_copilot_message_dicts,
    from_copilot_message,
)


class TestUtils:
    """Test suite for utility functions."""

    def test_get_model_context_size(self):
        """Test getting model context size."""
        assert get_model_context_size("gpt-4") == 8192
        assert get_model_context_size("gpt-4-turbo") == 128000
        assert get_model_context_size("claude-3.5-sonnet") == 200000
        assert get_model_context_size("unknown-model") == 8192  # default

    def test_is_chat_model(self):
        """Test chat model detection."""
        assert is_chat_model("gpt-4") is True
        assert is_chat_model("gpt-3.5-turbo") is True
        assert is_chat_model("any-model") is True  # All Copilot models support chat

    def test_is_function_calling_model(self):
        """Test function calling model detection."""
        assert is_function_calling_model("gpt-4") is True
        assert is_function_calling_model("gpt-3.5-turbo") is True
        assert is_function_calling_model("o1-preview") is False
        assert is_function_calling_model("o1-mini") is False

    def test_to_copilot_message_dicts_simple(self):
        """Test converting simple messages to Copilot format."""
        messages = [
            ChatMessage(role=MessageRole.SYSTEM, content="You are helpful."),
            ChatMessage(role=MessageRole.USER, content="Hello!"),
            ChatMessage(role=MessageRole.ASSISTANT, content="Hi there!"),
        ]

        result = to_copilot_message_dicts(messages)

        assert len(result) == 3
        assert result[0] == {"role": "system", "content": "You are helpful."}
        assert result[1] == {"role": "user", "content": "Hello!"}
        assert result[2] == {"role": "assistant", "content": "Hi there!"}

    def test_to_copilot_message_dicts_with_blocks(self):
        """Test converting messages with content blocks."""
        messages = [
            ChatMessage(
                role=MessageRole.USER,
                content=[
                    TextBlock(text="What is this?"),
                    ImageBlock(url="https://example.com/image.png"),
                ],
            )
        ]

        result = to_copilot_message_dicts(messages)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert len(result[0]["content"]) == 2
        assert result[0]["content"][0]["type"] == "text"
        assert result[0]["content"][1]["type"] == "image_url"

    def test_from_copilot_message(self):
        """Test converting Copilot message to ChatMessage."""
        message_dict = {
            "role": "assistant",
            "content": "Hello!",
        }

        result = from_copilot_message(message_dict)

        assert result.role == MessageRole.ASSISTANT
        assert result.content == "Hello!"

    def test_from_copilot_message_with_reasoning(self):
        """Test converting message with reasoning tokens."""
        message_dict = {
            "role": "assistant",
            "content": "The answer is 42.",
            "reasoning": "I thought about this deeply...",
        }

        result = from_copilot_message(message_dict)

        assert result.role == MessageRole.ASSISTANT
        assert result.content == "The answer is 42."
        assert result.additional_kwargs["reasoning"] == "I thought about this deeply..."
