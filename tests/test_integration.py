"""
Simple test script to verify the GitHub Copilot LlamaIndex integration.
"""

from llama_index.llms.github_copilot import GithubCopilot


def test_installation():
    """Test that the package is installed correctly."""
    print("✓ Package imported successfully!")
    print(f"  GithubCopilot class: {GithubCopilot}")
    print(f"  Class name: {GithubCopilot.class_name()}")


def test_initialization():
    """Test LLM initialization."""
    try:
        llm = GithubCopilot(model="gpt-4")
        print("\n✓ LLM initialized successfully!")
        print(f"  Model: {llm.model}")
        print(f"  Temperature: {llm.temperature}")
        print(f"  Base URL: {llm.base_url}")
        return llm
    except Exception as e:
        print(f"\n✗ Initialization failed: {e}")
        return None


def test_metadata(llm):
    """Test LLM metadata."""
    if llm is None:
        return

    metadata = llm.metadata
    print("\n✓ Metadata:")
    print(f"  Model name: {metadata.model_name}")
    print(f"  Context window: {metadata.context_window}")
    print(f"  Is chat model: {metadata.is_chat_model}")
    print(f"  Supports function calling: {metadata.is_function_calling_model}")


def test_simple_completion(llm):
    """Test a simple completion."""
    if llm is None:
        return

    try:
        print("\n✓ Testing completion...")
        response = llm.complete("Say 'Hello from LlamaIndex!'")
        print(f"  Response: {response.text}")
    except Exception as e:
        print(f"\n✗ Completion failed: {e}")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing llama-index-llms-github-copilot")
    print("=" * 60)

    test_installation()
    llm = test_initialization()
    test_metadata(llm)
    test_simple_completion(llm)

    print("\n" + "=" * 60)
    print("✅ All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
