"""
Utility functions for GitHub Copilot LLM integration.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llama_index.core.base.llms.generic_utils import get_from_param_or_env
from llama_index.core.base.llms.types import (
    ChatMessage,
    ContentBlock,
    ImageBlock,
    MessageRole,
    TextBlock,
    ToolCallBlock,
)

logger = logging.getLogger(__name__)

# GitHub Copilot models and their context sizes
COPILOT_MODELS: Dict[str, int] = {
    "gpt-4": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-turbo": 128000,
    "gpt-4-turbo-preview": 128000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-3.5-turbo": 16384,
    "gpt-3.5-turbo-16k": 16384,
    "claude-3.5-sonnet": 200000,
    "claude-3-opus": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-haiku": 200000,
    # Reasoning models
    "o1": 200000,
    "o1-mini": 128000,
    "o1-preview": 128000,
    "o3-mini": 200000,
}


def get_model_context_size(model_name: str) -> int:
    """
    Get the context size for a GitHub Copilot model.

    Args:
        model_name: Name of the model

    Returns:
        Context size in tokens
    """
    return COPILOT_MODELS.get(model_name, 8192)


def is_chat_model(model: str) -> bool:
    """
    Check if a model supports chat interface.

    All GitHub Copilot models support chat.

    Args:
        model: Model name

    Returns:
        True if model supports chat
    """
    return True


def is_function_calling_model(model: str) -> bool:
    """
    Check if a model supports function calling.

    Args:
        model: Model name

    Returns:
        True if model supports function calling
    """
    # Most modern models support function calling
    # Exclude reasoning-only models
    reasoning_only = {"o1-preview", "o1-mini"}
    return model not in reasoning_only


def to_copilot_message_dicts(messages: Sequence[ChatMessage]) -> List[Dict[str, Any]]:
    """
    Convert LlamaIndex ChatMessage objects to GitHub Copilot API format.

    Args:
        messages: Sequence of ChatMessage objects

    Returns:
        List of message dictionaries in chat completions format
    """
    message_dicts = []

    for message in messages:
        role = message.role
        if role == MessageRole.SYSTEM:
            role_str = "system"
        elif role == MessageRole.USER:
            role_str = "user"
        elif role == MessageRole.ASSISTANT:
            role_str = "assistant"
        elif role == MessageRole.FUNCTION:
            role_str = "function"
        elif role == MessageRole.TOOL:
            role_str = "tool"
        else:
            role_str = "user"

        # Handle different content types
        # Check for multi-modal content (multiple blocks or non-text blocks)
        if hasattr(message, "blocks") and message.blocks:
            # Only use structured blocks format if:
            # 1. There are multiple blocks, OR
            # 2. There's a single block that's not a TextBlock
            if len(message.blocks) > 1 or not all(isinstance(block, TextBlock) for block in message.blocks):
                content_parts = []
                for block in message.blocks:
                    if isinstance(block, TextBlock):
                        content_parts.append({"type": "text", "text": block.text})
                    elif isinstance(block, ImageBlock):
                        content_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": block.url or block.path},
                            }
                        )
                    elif isinstance(block, dict):
                        content_parts.append(block)
                message_dict = {
                    "role": role_str,
                    "content": content_parts,
                }
            else:
                # Single TextBlock - use simple string content
                message_dict = {
                    "role": role_str,
                    "content": message.content,
                }
        elif isinstance(message.content, str):
            message_dict = {
                "role": role_str,
                "content": message.content,
            }
        elif isinstance(message.content, list):
            content_parts = []
            for block in message.content:
                if isinstance(block, TextBlock):
                    content_parts.append({"type": "text", "text": block.text})
                elif isinstance(block, ImageBlock):
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": block.url or block.path},
                        }
                    )
                elif isinstance(block, dict):
                    content_parts.append(block)
            message_dict = {
                "role": role_str,
                "content": content_parts,
            }
        else:
            message_dict = {
                "role": role_str,
                "content": str(message.content),
            }

        # Add additional fields if present
        if message.additional_kwargs:
            # Handle function/tool calls
            if "tool_calls" in message.additional_kwargs:
                message_dict["tool_calls"] = message.additional_kwargs["tool_calls"]
            if "function_call" in message.additional_kwargs:
                message_dict["function_call"] = message.additional_kwargs["function_call"]
            if "name" in message.additional_kwargs:
                message_dict["name"] = message.additional_kwargs["name"]
            # Handle tool_call_id for tool response messages (CRITICAL for chat completions API)
            if "tool_call_id" in message.additional_kwargs and role_str == "tool":
                message_dict["tool_call_id"] = message.additional_kwargs["tool_call_id"]

        message_dicts.append(message_dict)

    return message_dicts


def from_copilot_message(message_dict: Dict[str, Any]) -> ChatMessage:
    """
    Convert GitHub Copilot API message to LlamaIndex ChatMessage.

    Args:
        message_dict: Message dictionary from API

    Returns:
        ChatMessage object
    """
    role_str = message_dict.get("role", "assistant")

    if role_str == "system":
        role = MessageRole.SYSTEM
    elif role_str == "user":
        role = MessageRole.USER
    elif role_str == "assistant":
        role = MessageRole.ASSISTANT
    elif role_str == "function":
        role = MessageRole.FUNCTION
    elif role_str == "tool":
        role = MessageRole.TOOL
    else:
        role = MessageRole.ASSISTANT

    content = message_dict.get("content", "")

    # Extract additional fields
    additional_kwargs = {}
    if "tool_calls" in message_dict:
        additional_kwargs["tool_calls"] = message_dict["tool_calls"]
    if "function_call" in message_dict:
        additional_kwargs["function_call"] = message_dict["function_call"]
    if "name" in message_dict:
        additional_kwargs["name"] = message_dict["name"]

    # Extract reasoning tokens if present (for advanced models)
    if "reasoning" in message_dict:
        additional_kwargs["reasoning"] = message_dict["reasoning"]
    if "thought" in message_dict:
        additional_kwargs["reasoning"] = message_dict["thought"]

    return ChatMessage(
        role=role,
        content=content,
        additional_kwargs=additional_kwargs,
    )


def create_retry_decorator(
    max_retries: int = 3,
    min_wait: float = 1.0,
    max_wait: float = 60.0,
) -> Callable[[Any], Any]:
    """
    Create a retry decorator for API calls.

    Args:
        max_retries: Maximum number of retry attempts
        min_wait: Minimum wait time between retries (seconds)
        max_wait: Maximum wait time between retries (seconds)

    Returns:
        Retry decorator
    """
    return retry(
        reraise=True,
        stop=stop_after_attempt(max_retries),
        wait=wait_exponential(multiplier=1, min=min_wait, max=max_wait),
        retry=retry_if_exception_type(
            (
                Exception,  # Catch all exceptions for now
            )
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
    )


def resolve_copilot_credentials(
    base_url: Optional[str] = None,
    token_cache_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve GitHub Copilot credentials from parameters or environment.

    Args:
        base_url: GitHub Enterprise base URL
        token_cache_file: Path to token cache file

    Returns:
        Dictionary with resolved credentials
    """
    return {
        "base_url": get_from_param_or_env(
            "base_url",
            base_url,
            "GITHUB_ENTERPRISE_URL",
            "https://caixabank.ghe.com",
        ),
        "token_cache_file": token_cache_file or ".copilot_token_cache.json",
    }


def get_additional_kwargs(
    response_dict: Dict[str, Any],
    exclude: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Extract additional kwargs from API response.

    Args:
        response_dict: Response dictionary from API
        exclude: List of keys to exclude

    Returns:
        Dictionary with additional kwargs
    """
    exclude = exclude or []
    additional_kwargs = {}

    # Extract reasoning/thinking tokens
    if "reasoning" in response_dict and "reasoning" not in exclude:
        additional_kwargs["reasoning"] = response_dict["reasoning"]
    if "thought" in response_dict and "thought" not in exclude:
        additional_kwargs["reasoning"] = response_dict["thought"]

    # Extract tool calls
    if "tool_calls" in response_dict and "tool_calls" not in exclude:
        additional_kwargs["tool_calls"] = response_dict["tool_calls"]

    # Extract function call
    if "function_call" in response_dict and "function_call" not in exclude:
        additional_kwargs["function_call"] = response_dict["function_call"]

    return additional_kwargs


def force_single_tool_call(response: Any) -> None:
    """
    Enforce that response contains at most one tool call.
    
    Modifies response in place to keep only the first tool call if multiple exist.
    
    Args:
        response: ChatResponse object to validate
    """
    from llama_index.core.base.llms.types import ChatResponse, ToolCallBlock
    
    if not isinstance(response, ChatResponse):
        return
    
    # Check blocks for tool calls
    tool_call_blocks = [
        block for block in response.message.blocks
        if isinstance(block, ToolCallBlock)
    ]
    
    if len(tool_call_blocks) > 1:
        # Keep only the first tool call block
        new_blocks = []
        tool_call_seen = False
        for block in response.message.blocks:
            if isinstance(block, ToolCallBlock):
                if not tool_call_seen:
                    new_blocks.append(block)
                    tool_call_seen = True
            else:
                new_blocks.append(block)
        response.message.blocks = new_blocks
    
    # Also check additional_kwargs for backward compatibility
    if "tool_calls" in response.message.additional_kwargs:
        tool_calls = response.message.additional_kwargs["tool_calls"]
        if isinstance(tool_calls, list) and len(tool_calls) > 1:
            response.message.additional_kwargs["tool_calls"] = [tool_calls[0]]
