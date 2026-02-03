from typing import List, Dict, Any, Optional
import httpx
from llama_index.llms.github_copilot.auth import CopilotAuth, AuthenticationError


def list_models(
    base_url: str = "https://caixabank.ghe.com",
    token_cache_file: str = ".copilot_token_cache.json",
) -> List[Dict[str, Any]]:
    auth = CopilotAuth(base_url=base_url, token_cache_file=token_cache_file)
    token = auth.get_token()
    api_endpoint = auth.api_endpoint

    models_url = f"{api_endpoint}/models"

    response = httpx.get(
        models_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "GithubCopilot/1.250.0",
            "Editor-Version": "vscode/1.102.0",
            "Editor-Plugin-Version": "copilot/1.250.0",
        },
        timeout=30.0,
    )

    if response.status_code != 200:
        raise AuthenticationError(
            f"Error fetching models: {response.status_code} - {response.text}"
        )

    data = response.json()
    return data.get("data", [])


def get_model_details(
    model_id: str,
    base_url: str = "https://caixabank.ghe.com",
    token_cache_file: str = ".copilot_token_cache.json",
) -> Optional[Dict[str, Any]]:
    models = list_models(base_url, token_cache_file)
    for model in models:
        if model.get("id") == model_id:
            return model
    return None


def main():
    try:
        models = list_models()

        print("Available GitHub Copilot Models:")
        print("=" * 60)

        for model in models:
            model_id = model.get("id", "Unknown")
            model_name = model.get("name", model_id)
            capabilities = model.get("capabilities", {})
            version = model.get("version", "N/A")

            print(f"\nModel ID: {model_id}")
            print(f"  Name: {model_name}")
            print(f"  Version: {version}")

            if capabilities:
                print(f"  Capabilities:")
                for cap, enabled in capabilities.items():
                    print(f"    - {cap}: {enabled}")

        print(f"\n{'=' * 60}")
        print(f"Total models: {len(models)}")

    except AuthenticationError as e:
        print(f"Authentication error: {e}")
        print("\nRun 'python setup_copilot_auth.py setup' first.")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
