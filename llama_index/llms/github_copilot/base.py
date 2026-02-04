"""
GitHub Copilot LLM integration for LlamaIndex.
"""

import json
import logging
from json.decoder import JSONDecodeError
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    Generator,
    List,
    Optional,
    Sequence,
    Union,
)

import httpx
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
    ToolCallBlock,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks import CallbackManager
from llama_index.core.constants import DEFAULT_TEMPERATURE
from llama_index.core.llms.callbacks import (
    llm_chat_callback,
    llm_completion_callback,
)
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.llms.utils import parse_partial_json
from llama_index.core.base.llms.generic_utils import (
    chat_to_completion_decorator,
    stream_chat_to_completion_decorator,
    achat_to_completion_decorator,
    astream_chat_to_completion_decorator,
)
from llama_index.core.types import BaseOutputParser, PydanticProgramMode

from llama_index.llms.github_copilot.auth import AuthenticationError, CopilotAuth
from llama_index.llms.github_copilot.utils import (
    force_single_tool_call,
    from_copilot_message,
    get_additional_kwargs,
    get_model_context_size,
    is_chat_model,
    is_function_calling_model,
    resolve_copilot_credentials,
    to_copilot_message_dicts,
)

if TYPE_CHECKING:
    from llama_index.core.tools.types import BaseTool

logger = logging.getLogger(__name__)

DEFAULT_COPILOT_MODEL = "gpt-4"


class GithubCopilot(FunctionCallingLLM):
    """
    GitHub Copilot LLM for LlamaIndex.

    Supports GitHub Enterprise (GHE) environments using OAuth Device Flow.

    Args:
        model: Name of the model to use (gpt-4, gpt-3.5-turbo, claude-3.5-sonnet, etc.)
        temperature: Temperature for generation (0.0 to 2.0)
        max_tokens: Maximum number of tokens to generate
        additional_kwargs: Additional parameters to pass to the API
        max_retries: Number of retries on 401 error (expired token)
        timeout: HTTP request timeout in seconds
        base_url: GitHub Enterprise base URL
        token_cache_file: Path to token cache file
        callback_manager: Callback manager for observability
        system_prompt: System prompt to use for generation
        messages_to_prompt: Function to convert messages to prompt
        completion_to_prompt: Function to convert completion to prompt
        pydantic_program_mode: Mode for Pydantic program
        output_parser: Output parser to use

    Examples:
        ```python
        from llama_index.llms.github_copilot import GithubCopilot
        from llama_index.core.llms import ChatMessage

        # Simple usage (requires prior authentication)
        llm = GithubCopilot(model="gpt-4")
        response = llm.complete("Explain Python in one sentence")
        print(response.text)

        # Chat interface
        messages = [
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content="What is LlamaIndex?"),
        ]
        response = llm.chat(messages)
        print(response.message.content)

        # Streaming
        for chunk in llm.stream_complete("Write a haiku"):
            print(chunk.delta, end="", flush=True)

        # Async
        import asyncio
        async def main():
            response = await llm.acomplete("What is AI?")
            print(response.text)
        asyncio.run(main())
        ```
    """

    model: str = Field(
        default=DEFAULT_COPILOT_MODEL,
        description="The GitHub Copilot model to use.",
    )
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE,
        description="The temperature to use during generation.",
        ge=0.0,
        le=2.0,
    )
    max_tokens: Optional[int] = Field(
        default=None,
        description="The maximum number of tokens to generate.",
        gt=0,
    )
    additional_kwargs: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional kwargs for the GitHub Copilot API.",
    )
    max_retries: int = Field(
        default=1,
        description="The maximum number of API retries on token expiration.",
        ge=0,
    )
    timeout: float = Field(
        default=60.0,
        description="The timeout, in seconds, for API requests.",
        ge=0,
    )
    base_url: str = Field(
        default="https://caixabank.ghe.com",
        description="The GitHub Enterprise base URL.",
    )
    token_cache_file: str = Field(
        default=".copilot_token_cache.json",
        description="Path to token cache file.",
    )

    # Private attributes
    _auth: CopilotAuth = PrivateAttr()

    def __init__(
        self,
        model: str = DEFAULT_COPILOT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = None,
        additional_kwargs: Optional[Dict[str, Any]] = None,
        max_retries: int = 1,
        timeout: float = 60.0,
        base_url: Optional[str] = None,
        token_cache_file: Optional[str] = None,
        callback_manager: Optional[CallbackManager] = None,
        system_prompt: Optional[str] = None,
        messages_to_prompt: Optional[Callable[[Sequence[ChatMessage]], str]] = None,
        completion_to_prompt: Optional[Callable[[str], str]] = None,
        pydantic_program_mode: PydanticProgramMode = PydanticProgramMode.DEFAULT,
        output_parser: Optional[BaseOutputParser] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize GitHub Copilot LLM."""
        additional_kwargs = additional_kwargs or {}

        # Resolve credentials
        credentials = resolve_copilot_credentials(
            base_url=base_url,
            token_cache_file=token_cache_file,
        )

        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            additional_kwargs=additional_kwargs,
            max_retries=max_retries,
            timeout=timeout,
            base_url=credentials["base_url"],
            token_cache_file=credentials["token_cache_file"],
            callback_manager=callback_manager,
            system_prompt=system_prompt,
            messages_to_prompt=messages_to_prompt,
            completion_to_prompt=completion_to_prompt,
            pydantic_program_mode=pydantic_program_mode,
            output_parser=output_parser,
            **kwargs,
        )

        # Initialize authentication
        self._auth = CopilotAuth(
            base_url=self.base_url,
            token_cache_file=self.token_cache_file,
        )

        if not self._auth.is_authenticated:
            raise AuthenticationError(
                "No authentication tokens found. "
                "Run 'python setup_copilot_auth.py setup' first."
            )

    @classmethod
    def class_name(cls) -> str:
        """Get class name."""
        return "github_copilot_llm"

    @property
    def metadata(self) -> LLMMetadata:
        """Get LLM metadata."""
        return LLMMetadata(
            context_window=get_model_context_size(self.model),
            num_output=self.max_tokens or -1,
            is_chat_model=is_chat_model(self.model),
            is_function_calling_model=is_function_calling_model(self.model),
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )

    def _get_headers(self, token: str) -> Dict[str, str]:
        """Get headers for API requests."""
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Editor-Version": "vscode/1.102.0",
            "Editor-Plugin-Version": "copilot/1.250.0",
            "User-Agent": "GithubCopilot/1.250.0",
        }

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        stream: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Build API request payload."""
        payload = {
            "messages": messages,
            "model": self.model,
            "temperature": kwargs.get("temperature", self.temperature),
            "stream": stream,
        }

        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        if max_tokens:
            payload["max_tokens"] = max_tokens

        # Add tools if present (critical for function calling)
        if "tools" in kwargs and kwargs["tools"]:
            payload["tools"] = kwargs["tools"]
        
        # Add tool_choice if present (convert "required" to "auto" for GitHub Copilot)
        if "tool_choice" in kwargs and kwargs["tool_choice"]:
            tool_choice = kwargs["tool_choice"]
            # GitHub Copilot API may not support "required", use "auto" instead
            if tool_choice == "required":
                tool_choice = "auto"
            payload["tool_choice"] = tool_choice

        # Parameters that should NOT be sent to GitHub Copilot API
        excluded_params = {
            "tools", "tool_choice",  # Already handled above
            "allow_parallel_tool_calls",  # LlamaIndex internal parameter
            "tool_required",  # LlamaIndex internal parameter
            "strict",  # Not supported by GitHub Copilot
            "parallel_tool_calls"  # May not be supported
        }

        # Add additional kwargs (excluding handled and unsupported parameters)
        for key, value in self.additional_kwargs.items():
            if key not in payload and key not in excluded_params:
                payload[key] = value
        
        return payload

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with the LLM."""
        return self._chat(messages, **kwargs)

    @llm_chat_callback()
    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        """Stream chat with the LLM."""
        return self._stream_chat(messages, **kwargs)

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Complete with the LLM."""
        complete_fn = chat_to_completion_decorator(self._chat)
        return complete_fn(prompt, **kwargs)

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        """Stream complete with the LLM."""
        stream_complete_fn = stream_chat_to_completion_decorator(self._stream_chat)
        return stream_complete_fn(prompt, **kwargs)

    def _chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Internal chat implementation."""
        formatted_messages = to_copilot_message_dicts(messages)
        payload = self._build_payload(formatted_messages, stream=False, **kwargs)

        # Retry on expired token (401)
        response: httpx.Response | None = None
        for attempt in range(self.max_retries + 1):
            token = self._auth.get_token(force_refresh=(attempt > 0))

            try:
                response = httpx.post(
                    f"{self._auth.api_endpoint}/chat/completions",
                    headers=self._get_headers(token),
                    json=payload,
                    timeout=self.timeout,
                )

                # If 401, try refreshing the token
                if response.status_code == 401 and attempt < self.max_retries:
                    continue

                if response.status_code != 200:
                    raise AuthenticationError(
                        f"API Error ({response.status_code}): {response.text}"
                    )

                break

            except httpx.TimeoutException:
                raise TimeoutError(f"Timeout after {self.timeout} seconds")

        if response is None:
            raise AuthenticationError("Could not get API response")

        data = response.json()

        if "choices" not in data:
            raise ValueError(f"Unexpected API response: {data}")

        choice = data["choices"][0]
        message_data = choice.get("message", {})
        content = message_data.get("content", "")

        # Extract additional kwargs (reasoning tokens, etc.)
        additional_kwargs = get_additional_kwargs(message_data)

        # Parse tool calls from response and add to message blocks
        blocks = []
        if content:
            from llama_index.core.base.llms.types import TextBlock
            blocks.append(TextBlock(text=content))
        
        # Handle tool calls
        if "tool_calls" in message_data:
            tool_calls = message_data["tool_calls"]
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    function_data = tool_call.get("function", {})
                    blocks.append(
                        ToolCallBlock(
                            tool_call_id=tool_call.get("id", ""),
                            tool_name=function_data.get("name", ""),
                            tool_kwargs=function_data.get("arguments", "{}"),
                        )
                    )

        # Build response
        llama_message = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            additional_kwargs=additional_kwargs,
        )
        
        # Set blocks if we have any
        if blocks:
            llama_message.blocks = blocks

        return ChatResponse(
            message=llama_message,
            raw=data,
            additional_kwargs={
                "usage": data.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
            },
        )

    def _stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        """Internal stream chat implementation."""
        formatted_messages = to_copilot_message_dicts(messages)
        payload = self._build_payload(formatted_messages, stream=True, **kwargs)

        def gen() -> Generator[ChatResponse, None, None]:
            # Retry on expired token
            for attempt in range(self.max_retries + 1):
                token = self._auth.get_token(force_refresh=(attempt > 0))

                with httpx.Client(timeout=self.timeout) as client:
                    with client.stream(
                        "POST",
                        f"{self._auth.api_endpoint}/chat/completions",
                        headers=self._get_headers(token),
                        json=payload,
                    ) as response:
                        if response.status_code == 401 and attempt < self.max_retries:
                            continue

                        if response.status_code != 200:
                            content = response.read()
                            raise AuthenticationError(
                                f"API Error ({response.status_code}): {content.decode()}"
                            )

                        text = ""
                        tool_calls_accumulator = {}  # Track tool calls by index
                        
                        for line in response.iter_lines():
                            if line.startswith("data: "):
                                data_str = line[6:]
                                if data_str == "[DONE]":
                                    return

                                data = json.loads(data_str)

                                if "choices" in data and len(data["choices"]) > 0:
                                    delta = data["choices"][0].get("delta", {})
                                    content = delta.get("content") or ""
                                    reasoning = delta.get("reasoning") or delta.get(
                                        "thought", ""
                                    )
                                    
                                    # Handle tool calls in delta
                                    delta_tool_calls = delta.get("tool_calls", [])

                                    if content or reasoning or delta_tool_calls:
                                        text += content
                                        additional_kwargs = {}
                                        if reasoning:
                                            additional_kwargs["reasoning"] = reasoning
                                        
                                        # Accumulate tool calls
                                        for tool_call_delta in delta_tool_calls:
                                            idx = tool_call_delta.get("index", 0)
                                            if idx not in tool_calls_accumulator:
                                                tool_calls_accumulator[idx] = {
                                                    "id": "",
                                                    "type": "function",
                                                    "function": {"name": "", "arguments": ""}
                                                }
                                            
                                            # Update tool call data
                                            if "id" in tool_call_delta:
                                                tool_calls_accumulator[idx]["id"] = tool_call_delta["id"]
                                            if "type" in tool_call_delta:
                                                tool_calls_accumulator[idx]["type"] = tool_call_delta["type"]
                                            if "function" in tool_call_delta:
                                                func_delta = tool_call_delta["function"]
                                                if "name" in func_delta:
                                                    tool_calls_accumulator[idx]["function"]["name"] += func_delta["name"]
                                                if "arguments" in func_delta:
                                                    tool_calls_accumulator[idx]["function"]["arguments"] += func_delta["arguments"]
                                        
                                        # Build blocks for current state
                                        blocks = []
                                        if text:
                                            from llama_index.core.base.llms.types import TextBlock
                                            blocks.append(TextBlock(text=text))
                                        
                                        # Add accumulated tool calls to blocks
                                        for tool_call in tool_calls_accumulator.values():
                                            if tool_call["function"]["name"]:  # Only add if we have a name
                                                blocks.append(
                                                    ToolCallBlock(
                                                        tool_call_id=tool_call["id"],
                                                        tool_name=tool_call["function"]["name"],
                                                        tool_kwargs=tool_call["function"]["arguments"],
                                                    )
                                                )
                                        
                                        # Store tool calls in additional_kwargs for backward compatibility
                                        if tool_calls_accumulator:
                                            additional_kwargs["tool_calls"] = list(tool_calls_accumulator.values())
                                        
                                        message = ChatMessage(
                                            role=MessageRole.ASSISTANT,
                                            content=text,
                                            additional_kwargs=additional_kwargs,
                                        )
                                        
                                        if blocks:
                                            message.blocks = blocks

                                        yield ChatResponse(
                                            message=message,
                                            delta=content,
                                            raw=data,
                                        )

                        # Successfully streamed, exit retry loop
                        return

            raise AuthenticationError("Could not stream chat response")

        return gen()

    # ==================== ASYNC METHODS ====================

    @llm_chat_callback()
    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        """Async chat with the LLM."""
        return await self._achat(messages, **kwargs)

    @llm_chat_callback()
    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        """Async stream chat with the LLM."""
        return await self._astream_chat(messages, **kwargs)

    @llm_completion_callback()
    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Async complete with the LLM."""
        acomplete_fn = achat_to_completion_decorator(self._achat)
        return await acomplete_fn(prompt, **kwargs)

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        """Async stream complete with the LLM."""
        astream_complete_fn = astream_chat_to_completion_decorator(self._astream_chat)
        return await astream_complete_fn(prompt, **kwargs)

    async def _achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        """Internal async chat implementation."""
        formatted_messages = to_copilot_message_dicts(messages)
        payload = self._build_payload(formatted_messages, stream=False, **kwargs)

        response: httpx.Response | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            # Retry on expired token
            for attempt in range(self.max_retries + 1):
                token = self._auth.get_token(force_refresh=(attempt > 0))

                response = await client.post(
                    f"{self._auth.api_endpoint}/chat/completions",
                    headers=self._get_headers(token),
                    json=payload,
                )

                if response.status_code == 401 and attempt < self.max_retries:
                    continue

                if response.status_code != 200:
                    raise AuthenticationError(
                        f"API Error ({response.status_code}): {response.text}"
                    )

                break

        if response is None:
            raise AuthenticationError("Could not get API response")

        data = response.json()

        if "choices" not in data:
            raise ValueError(f"Unexpected API response: {data}")

        choice = data["choices"][0]
        message_data = choice.get("message", {})
        content = message_data.get("content", "")

        # Extract additional kwargs
        additional_kwargs = get_additional_kwargs(message_data)

        # Parse tool calls from response and add to message blocks
        blocks = []
        if content:
            from llama_index.core.base.llms.types import TextBlock
            blocks.append(TextBlock(text=content))
        
        # Handle tool calls
        if "tool_calls" in message_data:
            tool_calls = message_data["tool_calls"]
            for tool_call in tool_calls:
                if isinstance(tool_call, dict):
                    function_data = tool_call.get("function", {})
                    blocks.append(
                        ToolCallBlock(
                            tool_call_id=tool_call.get("id", ""),
                            tool_name=function_data.get("name", ""),
                            tool_kwargs=function_data.get("arguments", "{}"),
                        )
                    )

        llama_message = ChatMessage(
            role=MessageRole.ASSISTANT,
            content=content,
            additional_kwargs=additional_kwargs,
        )
        
        # Set blocks if we have any
        if blocks:
            llama_message.blocks = blocks

        return ChatResponse(
            message=llama_message,
            raw=data,
            additional_kwargs={
                "usage": data.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
            },
        )

    async def _astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        """Internal async stream chat implementation."""
        formatted_messages = to_copilot_message_dicts(messages)
        payload = self._build_payload(formatted_messages, stream=True, **kwargs)

        async def gen() -> AsyncGenerator[ChatResponse, None]:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                for attempt in range(self.max_retries + 1):
                    token = self._auth.get_token(force_refresh=(attempt > 0))

                    async with client.stream(
                        "POST",
                        f"{self._auth.api_endpoint}/chat/completions",
                        headers=self._get_headers(token),
                        json=payload,
                    ) as response:
                        if response.status_code == 401 and attempt < self.max_retries:
                            continue

                        if response.status_code != 200:
                            content = await response.aread()
                            error_body = content.decode()
                            raise AuthenticationError(
                                f"API Error ({response.status_code}): {error_body}"
                            )

                        text = ""
                        tool_calls_accumulator = {}  # Track tool calls by index
                        done = False
                        
                        async for line in response.aiter_lines():
                            if done:
                                continue
                                
                            if line.startswith("data: "):
                                data_str = line[6:]
                                if data_str == "[DONE]":
                                    done = True
                                    continue

                                data = json.loads(data_str)

                                if "choices" in data and len(data["choices"]) > 0:
                                    delta = data["choices"][0].get("delta", {})
                                    content = delta.get("content") or ""
                                    reasoning = delta.get("reasoning") or delta.get(
                                        "thought", ""
                                    )
                                    
                                    # Handle tool calls in delta
                                    delta_tool_calls = delta.get("tool_calls", [])

                                    if content or reasoning or delta_tool_calls:
                                        text += content
                                        additional_kwargs = {}
                                        if reasoning:
                                            additional_kwargs["reasoning"] = reasoning
                                        
                                        # Accumulate tool calls
                                        for tool_call_delta in delta_tool_calls:
                                            idx = tool_call_delta.get("index", 0)
                                            if idx not in tool_calls_accumulator:
                                                tool_calls_accumulator[idx] = {
                                                    "id": "",
                                                    "type": "function",
                                                    "function": {"name": "", "arguments": ""}
                                                }
                                            
                                            # Update tool call data
                                            if "id" in tool_call_delta:
                                                tool_calls_accumulator[idx]["id"] = tool_call_delta["id"]
                                            if "type" in tool_call_delta:
                                                tool_calls_accumulator[idx]["type"] = tool_call_delta["type"]
                                            if "function" in tool_call_delta:
                                                func_delta = tool_call_delta["function"]
                                                if "name" in func_delta:
                                                    tool_calls_accumulator[idx]["function"]["name"] += func_delta["name"]
                                                if "arguments" in func_delta:
                                                    tool_calls_accumulator[idx]["function"]["arguments"] += func_delta["arguments"]
                                        
                                        # Build blocks for current state
                                        blocks = []
                                        if text:
                                            from llama_index.core.base.llms.types import TextBlock
                                            blocks.append(TextBlock(text=text))
                                        
                                        # Add accumulated tool calls to blocks
                                        for tool_call in tool_calls_accumulator.values():
                                            if tool_call["function"]["name"]:  # Only add if we have a name
                                                blocks.append(
                                                    ToolCallBlock(
                                                        tool_call_id=tool_call["id"],
                                                        tool_name=tool_call["function"]["name"],
                                                        tool_kwargs=tool_call["function"]["arguments"],
                                                    )
                                                )
                                        
                                        # Store tool calls in additional_kwargs for backward compatibility
                                        if tool_calls_accumulator:
                                            additional_kwargs["tool_calls"] = list(tool_calls_accumulator.values())
                                        
                                        message = ChatMessage(
                                            role=MessageRole.ASSISTANT,
                                            content=text,
                                            additional_kwargs=additional_kwargs,
                                        )
                                        
                                        if blocks:
                                            message.blocks = blocks

                                        yield ChatResponse(
                                            message=message,
                                            delta=content,
                                            raw=data,
                                        )

                        return

        return gen()

    def _prepare_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[ChatMessage | str] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        tool_choice: Optional[str | dict] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Prepare chat with tools for function calling.

        Args:
            tools: Sequence of tools to use
            user_msg: Optional user message
            chat_history: Optional chat history
            verbose: Verbose logging
            allow_parallel_tool_calls: Allow parallel tool calls
            tool_required: Require tool usage
            tool_choice: Specific tool choice

        Returns:
            Dictionary with messages and tool configuration
        """
        # Convert tools to standard function calling format
        # Note: to_openai_tool() is a LlamaIndex framework method that returns
        # the standard chat completions API format (used by OpenAI, GitHub Copilot, etc.)
        tool_specs = [tool.metadata.to_openai_tool() for tool in tools]
        
        # Normalize tool schemas for GitHub Copilot API
        for tool_spec in tool_specs:
            if "function" in tool_spec and "parameters" in tool_spec["function"]:
                params = tool_spec["function"]["parameters"]
                # Ensure required field exists (even if empty)
                if "required" not in params:
                    params["required"] = []
                # Ensure additionalProperties is set to false for strict schema validation
                if "additionalProperties" not in params:
                    params["additionalProperties"] = False

        if isinstance(user_msg, str):
            user_msg = ChatMessage(role=MessageRole.USER, content=user_msg)

        messages = chat_history or []
        if user_msg:
            messages.append(user_msg)

        # Prepare tool choice
        if tool_choice:
            resolved_tool_choice = tool_choice
        elif tool_required and tool_specs:
            resolved_tool_choice = "required"
        else:
            resolved_tool_choice = "auto" if tool_specs else None

        return {
            "messages": messages,
            "tools": tool_specs or None,
            "tool_choice": resolved_tool_choice,
            **kwargs,
        }

    def _validate_chat_with_tools_response(
        self,
        response: ChatResponse,
        tools: Sequence["BaseTool"],
        allow_parallel_tool_calls: bool = False,
        **kwargs: Any,
    ) -> ChatResponse:
        """
        Validate the response from chat_with_tools.
        
        Args:
            response: ChatResponse to validate
            tools: Sequence of available tools
            allow_parallel_tool_calls: Whether to allow multiple tool calls
            
        Returns:
            Validated ChatResponse
        """
        if not allow_parallel_tool_calls:
            force_single_tool_call(response)
        return response

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> List[ToolSelection]:
        """
        Extract tool calls from a chat response.
        
        Args:
            response: ChatResponse containing potential tool calls
            error_on_no_tool_call: Whether to raise error if no tool calls found
            
        Returns:
            List of ToolSelection objects
            
        Raises:
            ValueError: If no tool calls found and error_on_no_tool_call is True
        """
        # First check for tool calls in message blocks (modern format)
        tool_call_blocks = [
            block
            for block in response.message.blocks
            if isinstance(block, ToolCallBlock)
        ]
        
        if tool_call_blocks:
            if len(tool_call_blocks) < 1:
                if error_on_no_tool_call:
                    raise ValueError(
                        f"Expected at least one tool call, but got {len(tool_call_blocks)} tool calls."
                    )
                else:
                    return []

            tool_selections = []
            for tool_call in tool_call_blocks:
                # Handle both complete and partial JSONs
                try:
                    if isinstance(tool_call.tool_kwargs, str):
                        argument_dict = parse_partial_json(tool_call.tool_kwargs)
                    else:
                        argument_dict = tool_call.tool_kwargs
                except (ValueError, TypeError, JSONDecodeError):
                    argument_dict = {}

                tool_selections.append(
                    ToolSelection(
                        tool_id=tool_call.tool_call_id or "",
                        tool_name=tool_call.tool_name,
                        tool_kwargs=argument_dict,
                    )
                )
            
            return tool_selections
        
        # Fallback to additional_kwargs for backward compatibility
        tool_calls = response.message.additional_kwargs.get("tool_calls", [])

        if len(tool_calls) < 1:
            if error_on_no_tool_call:
                raise ValueError(
                    f"Expected at least one tool call, but got {len(tool_calls)} tool calls."
                )
            else:
                return []

        tool_selections = []
        for tool_call in tool_calls:
            # Handle dict format (chat completions API style)
            if isinstance(tool_call, dict):
                tool_type = tool_call.get("type", "function")
                if tool_type != "function":
                    raise ValueError(f"Invalid tool type: {tool_type}. Only 'function' is supported.")
                
                function_data = tool_call.get("function", {})
                tool_id = tool_call.get("id", "")
                tool_name = function_data.get("name", "")
                arguments = function_data.get("arguments", "{}")
                
                # Parse arguments
                try:
                    if isinstance(arguments, str):
                        argument_dict = parse_partial_json(arguments)
                    else:
                        argument_dict = arguments
                except (ValueError, TypeError, JSONDecodeError):
                    argument_dict = {}
                
                tool_selections.append(
                    ToolSelection(
                        tool_id=tool_id,
                        tool_name=tool_name,
                        tool_kwargs=argument_dict,
                    )
                )
            # Handle object format (if the API returns structured objects)
            elif hasattr(tool_call, "type"):
                if tool_call.type != "function":
                    raise ValueError(f"Invalid tool type: {tool_call.type}. Only 'function' is supported.")
                
                # Parse arguments
                try:
                    argument_dict = parse_partial_json(tool_call.function.arguments)
                except (ValueError, TypeError, JSONDecodeError):
                    argument_dict = {}

                tool_selections.append(
                    ToolSelection(
                        tool_id=tool_call.id,
                        tool_name=tool_call.function.name,
                        tool_kwargs=argument_dict,
                    )
                )

        return tool_selections
