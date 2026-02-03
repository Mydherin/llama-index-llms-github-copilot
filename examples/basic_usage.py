"""
Basic usage example for llama-index-llms-github-copilot.
"""

from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.llms.github_copilot import GithubCopilot


def basic_completion():
    """Simple completion example."""
    print("=== Basic Completion ===\n")

    llm = GithubCopilot(model="gpt-4")
    response = llm.complete("Explain Python in one sentence")
    print(f"Response: {response.text}\n")


def chat_example():
    """Chat with system and user messages."""
    print("=== Chat Example ===\n")

    llm = GithubCopilot(model="gpt-4", temperature=0.5)

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        ChatMessage(role=MessageRole.USER, content="What are the 3 most used Python data types?"),
    ]

    response = llm.chat(messages)
    print(f"Response: {response.message.content}\n")


def streaming_example():
    """Streaming completion example."""
    print("=== Streaming Example ===\n")

    llm = GithubCopilot()

    print("Response: ", end="", flush=True)
    for chunk in llm.stream_complete("Count from 1 to 5"):
        print(chunk.delta, end="", flush=True)
    print("\n")


def custom_parameters():
    """Example with custom parameters."""
    print("=== Custom Parameters ===\n")

    llm = GithubCopilot(
        model="gpt-3.5-turbo",
        temperature=0.9,
        max_tokens=500,
    )

    response = llm.complete("Write a creative haiku about programming")
    print(f"Response: {response.text}\n")


def main():
    """Run all examples."""
    print("🚀 LlamaIndex GitHub Copilot Examples\n")
    print("=" * 50 + "\n")

    try:
        basic_completion()
        chat_example()
        streaming_example()
        custom_parameters()

        print("✅ All examples completed!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure you've run 'python -m llama_index.llms.github_copilot setup' first.")


if __name__ == "__main__":
    main()
