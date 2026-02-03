"""
Async usage example for llama-index-llms-github-copilot.
"""

import asyncio

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.github_copilot import GithubCopilot


async def async_completion():
    """Async completion example."""
    print("=== Async Completion ===\n")

    llm = GithubCopilot(model="gpt-4")
    response = await llm.acomplete("What is LlamaIndex?")
    print(f"Response: {response.text}\n")


async def async_chat():
    """Async chat example."""
    print("=== Async Chat ===\n")

    llm = GithubCopilot(model="gpt-4")

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a concise assistant."),
        ChatMessage(role=MessageRole.USER, content="Explain async programming in one sentence."),
    ]

    response = await llm.achat(messages)
    print(f"Response: {response.message.content}\n")


async def async_streaming():
    """Async streaming example."""
    print("=== Async Streaming ===\n")

    llm = GithubCopilot()

    print("Response: ", end="", flush=True)
    stream = await llm.astream_complete("List 3 benefits of async programming")

    async for chunk in stream:
        print(chunk.delta, end="", flush=True)
    print("\n")


async def parallel_requests():
    """Parallel async requests example."""
    print("=== Parallel Requests ===\n")

    llm = GithubCopilot(model="gpt-4")

    questions = [
        "What is Python?",
        "What is JavaScript?",
        "What is Rust?",
    ]

    # Run all requests in parallel
    tasks = [llm.acomplete(q) for q in questions]
    responses = await asyncio.gather(*tasks)

    for question, response in zip(questions, responses):
        print(f"Q: {question}")
        print(f"A: {response.text}\n")


async def main():
    """Run all async examples."""
    print("🚀 LlamaIndex GitHub Copilot - Async Examples\n")
    print("=" * 50 + "\n")

    try:
        await async_completion()
        await async_chat()
        await async_streaming()
        await parallel_requests()

        print("✅ All async examples completed!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you've run 'python -m llama_index.llms.github_copilot setup' first.")


if __name__ == "__main__":
    asyncio.run(main())
