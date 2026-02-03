"""
CLI for GitHub Copilot authentication setup and management.
"""

import argparse
import os
import sys
import time

from llama_index.llms.github_copilot.auth import CopilotAuth


def setup_auth() -> None:
    """Interactive authentication setup using OAuth Device Flow."""
    print("=== GitHub Copilot (GHE) - Authentication Setup ===")

    # Check for custom GHE URL
    base_url = os.environ.get("GITHUB_ENTERPRISE_URL", "https://caixabank.ghe.com")
    print(f"GitHub Enterprise URL: {base_url}\n")

    auth = CopilotAuth(base_url=base_url)

    if auth.is_authenticated:
        print("✓ Already authenticated!")
        print(f"  Tokens saved in: {auth.token_cache_file}\n")
        print("Run 'python -m llama_index.llms.github_copilot logout' to clear tokens.")
        return

    # Start device flow
    print("Step 1: Getting device code...")
    try:
        device_info = auth.start_device_flow()
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

    print(f"\n🔑 User code: {device_info['user_code']}")
    print(f"🌐 Open this URL: {device_info['verification_uri']}")
    print("\nEnter the code on the page and authorize the application.")
    print(
        f"\nWaiting for authorization (timeout: {device_info['expires_in']} seconds)...\n"
    )

    # Wait for authorization
    try:
        auth.wait_for_authorization(
            device_info["device_code"],
            interval=device_info["interval"],
        )
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

    print("✓ OAuth token obtained!")

    # Get Copilot API token
    print("\nStep 2: Getting Copilot API token...")
    try:
        token = auth.get_token()
        print("✓ Copilot token obtained!")
        print(f"  API Endpoint: {auth.api_endpoint}")
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

    print(f"\n✅ Authentication completed!")
    print(f"   Tokens saved in: {auth.token_cache_file}")


def status() -> None:
    """Check authentication status."""
    print("=== GitHub Copilot - Authentication Status ===\n")

    base_url = os.environ.get("GITHUB_ENTERPRISE_URL", "https://caixabank.ghe.com")
    auth = CopilotAuth(base_url=base_url)

    if not auth.is_authenticated:
        print("✗ Not authenticated")
        print("\nRun 'python -m llama_index.llms.github_copilot setup' to authenticate.")
        return

    print("✓ Authenticated")
    print(f"  GitHub Enterprise URL: {base_url}")
    print(f"  Token cache: {auth.token_cache_file}")

    # Try to get a fresh token to verify it works
    try:
        token = auth.get_token()
        print(f"  API Endpoint: {auth.api_endpoint}")
        print(f"  Token expires at: {time.ctime(auth._copilot_expires_at)}")
        print("\n✅ Authentication is valid and working!")
    except Exception as e:
        print(f"\n✗ Error verifying token: {e}")
        print("Run 'python -m llama_index.llms.github_copilot setup' to re-authenticate.")


def logout() -> None:
    """Clear saved authentication tokens."""
    print("=== GitHub Copilot - Logout ===\n")

    base_url = os.environ.get("GITHUB_ENTERPRISE_URL", "https://caixabank.ghe.com")
    auth = CopilotAuth(base_url=base_url)

    if not auth.is_authenticated:
        print("ℹ  No tokens found to clear.")
        return

    auth.clear_cache()
    print("✓ Tokens cleared successfully!")
    print(f"  Removed: {auth.token_cache_file}")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GitHub Copilot authentication CLI for LlamaIndex",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Setup command
    subparsers.add_parser(
        "setup",
        help="Interactive authentication setup using OAuth Device Flow",
    )

    # Status command
    subparsers.add_parser(
        "status",
        help="Check authentication status",
    )

    # Logout command
    subparsers.add_parser(
        "logout",
        help="Clear saved authentication tokens",
    )

    args = parser.parse_args()

    if args.command == "setup":
        setup_auth()
    elif args.command == "status":
        status()
    elif args.command == "logout":
        logout()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
