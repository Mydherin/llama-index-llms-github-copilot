"""
Example of using GitHub Copilot LLM in a RAG (Retrieval Augmented Generation) pipeline.
"""

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.github_copilot import GithubCopilot


def rag_example():
    """
    Example of using GitHub Copilot in a RAG pipeline.
    
    Note: This example requires documents in a 'data' directory.
    Create some sample text files in the 'data' folder to try this.
    """
    print("=== RAG with GitHub Copilot ===\n")

    # Initialize GitHub Copilot LLM
    llm = GithubCopilot(model="gpt-4", temperature=0.1)

    # Set as default LLM for LlamaIndex
    Settings.llm = llm

    print("Loading documents...")
    try:
        # Load documents from data directory
        documents = SimpleDirectoryReader("data").load_data()
        print(f"Loaded {len(documents)} documents\n")

        # Create index
        print("Creating index...")
        index = VectorStoreIndex.from_documents(documents)

        # Create query engine
        query_engine = index.as_query_engine()

        # Query the index
        print("Querying the index...\n")
        response = query_engine.query("What are the main topics in these documents?")

        print(f"Response: {response}\n")

    except FileNotFoundError:
        print("Error: 'data' directory not found.")
        print("\nTo run this example:")
        print("1. Create a 'data' directory")
        print("2. Add some text files to it")
        print("3. Run this script again")


def main():
    """Run RAG example."""
    print("🚀 LlamaIndex GitHub Copilot - RAG Example\n")
    print("=" * 50 + "\n")

    try:
        rag_example()
        print("✅ Example completed!")

    except Exception as e:
        print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    main()
