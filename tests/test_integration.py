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
    llm = GithubCopilot(model="gpt-4")
    print("\n✓ LLM initialized successfully!")
    print(f"  Model: {llm.model}")
    print(f"  Temperature: {llm.temperature}")
    print(f"  Base URL: {llm.base_url}")
    assert llm.model == "gpt-4"
    assert llm.base_url is not None
    return llm


def test_metadata(llm):
    """Test LLM metadata."""
    metadata = llm.metadata
    print("\n✓ Metadata:")
    print(f"  Model name: {metadata.model_name}")
    print(f"  Context window: {metadata.context_window}")
    print(f"  Is chat model: {metadata.is_chat_model}")
    print(f"  Supports function calling: {metadata.is_function_calling_model}")
    
    assert metadata.model_name == "gpt-4"
    assert metadata.context_window == 8192
    assert metadata.is_chat_model is True
    assert metadata.is_function_calling_model is True


def test_simple_completion(llm):
    """Test a simple completion."""
    print("\n✓ Testing completion...")
    response = llm.complete("Say 'Hello from LlamaIndex!'")
    print(f"  Response: {response.text}")
    assert len(response.text) > 0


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
