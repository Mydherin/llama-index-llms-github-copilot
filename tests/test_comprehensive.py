#!/usr/bin/env python
"""
Comprehensive test suite for llama-index-llms-github-copilot.
Tests all major functionality: sync, async, streaming, chat, completion.
"""

import asyncio
import pytest
from llama_index.llms.github_copilot import GithubCopilot
from llama_index.core.llms import ChatMessage, MessageRole


def test_sync_complete():
    """Test synchronous completion."""
    print("=== Test: Sync Complete ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    response = llm.complete("Say 'Hello from sync!'")
    assert len(response.text) > 0
    print(f"✓ Response: {response.text[:50]}...")
    print()


def test_sync_chat():
    """Test synchronous chat."""
    print("=== Test: Sync Chat ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    messages = [
        ChatMessage(role=MessageRole.USER, content="Say 'Hello from chat!'")
    ]
    response = llm.chat(messages)
    assert len(response.message.content) > 0
    print(f"✓ Response: {response.message.content[:50]}...")
    print()


def test_sync_stream_complete():
    """Test synchronous streaming completion."""
    print("=== Test: Sync Stream Complete ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    chunks = []
    deltas = []
    accumulated_text = ""
    
    for chunk in llm.stream_complete("Count from 1 to 3"):
        chunks.append(chunk)
        deltas.append(chunk.delta)
        accumulated_text += chunk.delta
        assert chunk.text == accumulated_text, "Chunk text should be accumulated content"
    
    full_text = "".join(deltas)
    assert len(full_text) > 0, "Stream should produce content"
    assert len(chunks) > 1, f"Stream should produce multiple chunks, got {len(chunks)}"
    assert all(isinstance(chunk.delta, str) for chunk in chunks), "All deltas should be strings"
    
    non_empty_deltas = [d for d in deltas if d]
    assert len(non_empty_deltas) > 1, f"Should have multiple non-empty deltas, got {len(non_empty_deltas)}"
    
    print(f"✓ Streamed {len(chunks)} chunks ({len(non_empty_deltas)} non-empty)")
    print(f"✓ Response: {full_text[:50]}...")
    print(f"  First 3 deltas: {deltas[:3]}")
    print()


def test_sync_stream_chat():
    """Test synchronous streaming chat."""
    print("=== Test: Sync Stream Chat ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    messages = [
        ChatMessage(role=MessageRole.USER, content="Say 'Stream test!'")
    ]
    chunks = []
    deltas = []
    accumulated_text = ""
    
    for chunk in llm.stream_chat(messages):
        chunks.append(chunk)
        deltas.append(chunk.delta)
        accumulated_text += chunk.delta
        assert chunk.message.content == accumulated_text, "Message content should be accumulated"
        assert chunk.message.role == MessageRole.ASSISTANT, "Role should be assistant"
    
    full_text = "".join(deltas)
    assert len(full_text) > 0, "Stream should produce content"
    assert len(chunks) > 1, f"Stream should produce multiple chunks, got {len(chunks)}"
    
    non_empty_deltas = [d for d in deltas if d]
    assert len(non_empty_deltas) > 1, f"Should have multiple non-empty deltas, got {len(non_empty_deltas)}"
    
    print(f"✓ Streamed {len(chunks)} chunks ({len(non_empty_deltas)} non-empty)")
    print(f"✓ Response: {full_text[:50]}...")
    print(f"  First 3 deltas: {deltas[:3]}")
    print()


@pytest.mark.asyncio
async def test_async_complete():
    """Test asynchronous completion."""
    print("=== Test: Async Complete ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    response = await llm.acomplete("Say 'Hello from async!'")
    assert len(response.text) > 0
    print(f"✓ Response: {response.text[:50]}...")
    print()


@pytest.mark.asyncio
async def test_async_chat():
    """Test asynchronous chat."""
    print("=== Test: Async Chat ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    messages = [
        ChatMessage(role=MessageRole.USER, content="Say 'Hello from async chat!'")
    ]
    response = await llm.achat(messages)
    assert len(response.message.content) > 0
    print(f"✓ Response: {response.message.content[:50]}...")
    print()


@pytest.mark.asyncio
async def test_async_stream_complete():
    """Test asynchronous streaming completion."""
    print("=== Test: Async Stream Complete ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    chunks = []
    deltas = []
    accumulated_text = ""
    
    stream = await llm.astream_complete("Count from 1 to 3")
    try:
        async for chunk in stream:
            chunks.append(chunk)
            deltas.append(chunk.delta)
            accumulated_text += chunk.delta
            assert chunk.text == accumulated_text, "Chunk text should be accumulated content"
    finally:
        if hasattr(stream, 'aclose'):
            await stream.aclose()
    
    full_text = "".join(deltas)
    assert len(full_text) > 0, "Stream should produce content"
    assert len(chunks) > 1, f"Stream should produce multiple chunks, got {len(chunks)}"
    assert all(isinstance(chunk.delta, str) for chunk in chunks), "All deltas should be strings"
    
    non_empty_deltas = [d for d in deltas if d]
    assert len(non_empty_deltas) > 1, f"Should have multiple non-empty deltas, got {len(non_empty_deltas)}"
    
    print(f"✓ Streamed {len(chunks)} chunks ({len(non_empty_deltas)} non-empty)")
    print(f"✓ Response: {full_text[:50]}...")
    print(f"  First 3 deltas: {deltas[:3]}")
    print()


@pytest.mark.asyncio
async def test_async_stream_chat():
    """Test asynchronous streaming chat."""
    print("=== Test: Async Stream Chat ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    messages = [
        ChatMessage(role=MessageRole.USER, content="Say 'Async stream test!'")
    ]
    chunks = []
    deltas = []
    accumulated_text = ""
    
    stream = await llm.astream_chat(messages)
    try:
        async for chunk in stream:
            chunks.append(chunk)
            deltas.append(chunk.delta)
            accumulated_text += chunk.delta
            assert chunk.message.content == accumulated_text, "Message content should be accumulated"
            assert chunk.message.role == MessageRole.ASSISTANT, "Role should be assistant"
    finally:
        if hasattr(stream, 'aclose'):
            await stream.aclose()
    
    full_text = "".join(deltas)
    assert len(full_text) > 0, "Stream should produce content"
    assert len(chunks) > 1, f"Stream should produce multiple chunks, got {len(chunks)}"
    
    non_empty_deltas = [d for d in deltas if d]
    assert len(non_empty_deltas) > 1, f"Should have multiple non-empty deltas, got {len(non_empty_deltas)}"
    
    print(f"✓ Streamed {len(chunks)} chunks ({len(non_empty_deltas)} non-empty)")
    print(f"✓ Response: {full_text[:50]}...")
    print(f"  First 3 deltas: {deltas[:3]}")
    print()


@pytest.mark.asyncio
async def test_parallel_requests():
    """Test parallel async requests."""
    print("=== Test: Parallel Requests ===")
    llm = GithubCopilot(model="gpt-4", temperature=0.1)
    
    questions = [
        "Say 'One'",
        "Say 'Two'",
        "Say 'Three'",
    ]
    
    responses = await asyncio.gather(*[
        llm.acomplete(q) for q in questions
    ])
    
    assert len(responses) == 3
    for i, response in enumerate(responses, 1):
        assert len(response.text) > 0
        print(f"✓ Response {i}: {response.text[:50]}...")
    print()


def test_metadata():
    """Test model metadata."""
    print("=== Test: Metadata ===")
    llm = GithubCopilot(model="gpt-4")
    
    metadata = llm.metadata
    print(f"✓ Model name: {metadata.model_name}")
    print(f"✓ Context window: {metadata.context_window}")
    print(f"✓ Is chat model: {metadata.is_chat_model}")
    print(f"✓ Supports function calling: {metadata.is_function_calling_model}")
    
    assert metadata.model_name == "gpt-4"
    assert metadata.context_window == 8192
    assert metadata.is_chat_model is True
    print()


async def run_async_tests():
    """Run all async tests."""
    await test_async_complete()
    await test_async_chat()
    await test_async_stream_complete()
    await test_async_stream_chat()
    await test_parallel_requests()


def main():
    """Run all tests."""
    print("=" * 60)
    print("🧪 Comprehensive Test Suite - llama-index-llms-github-copilot")
    print("=" * 60)
    print()
    
    try:
        # Sync tests
        test_metadata()
        test_sync_complete()
        test_sync_chat()
        test_sync_stream_complete()
        test_sync_stream_chat()
        
        # Async tests
        asyncio.run(run_async_tests())
        
        print("=" * 60)
        print("✅ All tests PASSED!")
        print("=" * 60)
        
    except Exception as e:
        print()
        print("=" * 60)
        print(f"❌ Test FAILED: {e}")
        print("=" * 60)
        raise


if __name__ == "__main__":
    main()
