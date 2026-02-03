#!/usr/bin/env python
"""
GitHub Copilot OAuth2 Authentication Setup Script

This script handles the OAuth2 device flow authentication for GitHub Copilot
and generates the .copilot_token_cache.json file that will be used by the
llama-index-llms-github-copilot library.

Usage:
    python setup_copilot_auth.py          # Run authentication setup (default)
    python setup_copilot_auth.py setup    # Run authentication setup
    python setup_copilot_auth.py status   # Check authentication status
    python setup_copilot_auth.py clear    # Clear saved tokens

Environment Variables:
    GITHUB_ENTERPRISE_URL: Your GitHub Enterprise URL (default: https://caixabank.ghe.com)
    GITHUB_COPILOT_TOKEN: OAuth token (if you already have one)
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

import httpx


# Constants
_CONTENT_TYPE_JSON = "application/json"
_DEFAULT_GHE_URL = "https://caixabank.ghe.com"
_CLIENT_ID = "Iv1.b507a08c87ecfe98"
_TOKEN_CACHE_FILE = ".copilot_token_cache.json"


class CopilotAuthSetup:
    """Handle GitHub Copilot OAuth2 authentication setup."""

    def __init__(self, base_url: Optional[str] = None):
        """
        Initialize the authentication setup.

        Args:
            base_url: GitHub Enterprise base URL (overrides environment variable)
        """
        self.base_url = (
            base_url
            or os.environ.get("GITHUB_ENTERPRISE_URL", _DEFAULT_GHE_URL)
        ).rstrip("/")
        self.client_id = _CLIENT_ID
        self.token_cache_file = _TOKEN_CACHE_FILE

    @property
    def device_code_url(self) -> str:
        """Device code URL for OAuth Device Flow."""
        return f"{self.base_url}/login/device/code"

    @property
    def access_token_url(self) -> str:
        """Access token URL for OAuth Device Flow."""
        return f"{self.base_url}/login/oauth/access_token"

    @property
    def copilot_token_url(self) -> str:
        """Copilot internal token URL."""
        return f"{self.base_url}/api/v3/copilot_internal/v2/token"

    def _get_headers(self) -> dict:
        """Common headers for GitHub requests."""
        return {
            "Accept": _CONTENT_TYPE_JSON,
            "Content-Type": _CONTENT_TYPE_JSON,
            "User-Agent": "GithubCopilot/1.250.0",
        }

    def start_device_flow(self) -> dict:
        """
        Start the device authorization flow.

        Returns:
            dict with device_code, user_code, verification_uri, interval, expires_in

        Raises:
            Exception: If device code request fails
        """
        response = httpx.post(
            self.device_code_url,
            headers=self._get_headers(),
            json={
                "client_id": self.client_id,
                "scope": "read:user",
            },
        )

        if response.status_code != 200:
            raise Exception(f"Error getting device code: {response.text}")

        data = response.json()
        return {
            "device_code": data["device_code"],
            "user_code": data["user_code"],
            "verification_uri": data["verification_uri"],
            "interval": data.get("interval", 5),
            "expires_in": data["expires_in"],
        }

    def wait_for_authorization(
        self, device_code: str, interval: int = 5, max_attempts: int = 36
    ) -> str:
        """
        Poll until the user authorizes the application.

        Args:
            device_code: Device code obtained from start_device_flow()
            interval: Seconds between polling attempts
            max_attempts: Maximum number of attempts

        Returns:
            OAuth access token

        Raises:
            Exception: If authorization fails or times out
        """
        for _ in range(max_attempts):
            response = httpx.post(
                self.access_token_url,
                headers=self._get_headers(),
                json={
                    "client_id": self.client_id,
                    "device_code": device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
            )

            if response.status_code != 200:
                raise Exception(f"Polling error: {response.text}")

            data = response.json()

            if "access_token" in data:
                return data["access_token"]

            if data.get("error") == "authorization_pending":
                time.sleep(interval)
                continue

            if "error" in data:
                raise Exception(f"OAuth error: {data['error']}")

        raise Exception("Timeout waiting for user authorization")

    def get_copilot_token(self, oauth_token: str) -> dict:
        """
        Get Copilot API token using OAuth token.

        Args:
            oauth_token: GitHub OAuth token

        Returns:
            dict with token, expires_at, and api_endpoint

        Raises:
            Exception: If token request fails
        """
        response = httpx.get(
            self.copilot_token_url,
            headers={
                "Accept": _CONTENT_TYPE_JSON,
                "Authorization": f"Bearer {oauth_token}",
                "User-Agent": "GithubCopilot/1.250.0",
                "Editor-Version": "vscode/1.102.0",
                "Editor-Plugin-Version": "copilot/1.250.0",
            },
        )

        if response.status_code != 200:
            raise Exception(f"Error getting Copilot API token: {response.text}")

        data = response.json()
        return {
            "token": data["token"],
            "expires_at": data["expires_at"],
            "api_endpoint": data["endpoints"]["api"],
        }

    def save_token_cache(
        self, oauth_token: str, copilot_token: str, expires_at: int, api_endpoint: str
    ) -> None:
        """
        Save tokens to cache file.

        Args:
            oauth_token: GitHub OAuth token
            copilot_token: Copilot API token
            expires_at: Token expiration timestamp
            api_endpoint: Copilot API endpoint
        """
        cache_data = {
            "github_oauth_token": oauth_token,
            "copilot_token": copilot_token,
            "copilot_expires_at": expires_at,
            "api_endpoint": api_endpoint,
        }

        with open(self.token_cache_file, "w") as f:
            json.dump(cache_data, f, indent=2)

    def load_token_cache(self) -> Optional[dict]:
        """
        Load tokens from cache file.

        Returns:
            dict with cached token data or None if not exists
        """
        if not os.path.exists(self.token_cache_file):
            return None

        try:
            with open(self.token_cache_file, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def clear_token_cache(self) -> bool:
        """
        Clear the token cache file.

        Returns:
            True if file was deleted, False if it didn't exist
        """
        if os.path.exists(self.token_cache_file):
            os.remove(self.token_cache_file)
            return True
        return False


def setup_auth() -> None:
    """Interactive authentication setup using OAuth Device Flow."""
    print("=== GitHub Copilot OAuth2 Authentication Setup ===\n")

    auth_setup = CopilotAuthSetup()
    print(f"GitHub Enterprise URL: {auth_setup.base_url}\n")

    # Check if already authenticated
    cached_data = auth_setup.load_token_cache()
    if cached_data and cached_data.get("github_oauth_token"):
        print("✓ Already authenticated!")
        print(f"  Tokens saved in: {auth_setup.token_cache_file}")
        print(f"  Token expires at: {time.ctime(cached_data.get('copilot_expires_at', 0))}\n")
        print(f"Run 'python {sys.argv[0]} clear' to clear tokens.\n")
        return

    # Start device flow
    print("Step 1: Getting device code...")
    try:
        device_info = auth_setup.start_device_flow()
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
    print("Step 2: Waiting for user authorization...")
    try:
        oauth_token = auth_setup.wait_for_authorization(
            device_info["device_code"],
            interval=device_info["interval"],
        )
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

    print("✓ OAuth token obtained!")

    # Get Copilot API token
    print("\nStep 3: Getting Copilot API token...")
    try:
        copilot_data = auth_setup.get_copilot_token(oauth_token)
    except Exception as e:
        print(f"✗ Error: {e}")
        sys.exit(1)

    print("✓ Copilot token obtained!")

    # Save tokens
    print("\nStep 4: Saving tokens...")
    try:
        auth_setup.save_token_cache(
            oauth_token=oauth_token,
            copilot_token=copilot_data["token"],
            expires_at=copilot_data["expires_at"],
            api_endpoint=copilot_data["api_endpoint"],
        )
    except Exception as e:
        print(f"✗ Error saving tokens: {e}")
        sys.exit(1)

    print(f"✓ Tokens saved to: {auth_setup.token_cache_file}")
    print(f"  API Endpoint: {copilot_data['api_endpoint']}")
    print(f"  Token expires at: {time.ctime(copilot_data['expires_at'])}")
    print("\n✅ Authentication completed successfully!")
    print("\nYou can now use llama-index-llms-github-copilot in your applications.\n")


def check_status() -> None:
    """Check authentication status."""
    print("=== GitHub Copilot - Authentication Status ===\n")

    auth_setup = CopilotAuthSetup()
    cached_data = auth_setup.load_token_cache()

    if not cached_data or not cached_data.get("github_oauth_token"):
        print("✗ Not authenticated")
        print(f"\nRun 'python {sys.argv[0]}' to authenticate.\n")
        return

    print("✓ Authenticated")
    print(f"  GitHub Enterprise URL: {auth_setup.base_url}")
    print(f"  Token cache: {auth_setup.token_cache_file}")
    print(f"  API Endpoint: {cached_data.get('api_endpoint', 'N/A')}")

    expires_at = cached_data.get("copilot_expires_at", 0)
    if expires_at > 0:
        if time.time() < expires_at:
            print(f"  Token expires at: {time.ctime(expires_at)}")
            print("\n✅ Authentication is valid!")
        else:
            print(f"  Token expired at: {time.ctime(expires_at)}")
            print("\n⚠  Token expired. Run setup again to re-authenticate.")
    else:
        print("  Token expiration: Unknown")

    print()


def clear_tokens() -> None:
    """Clear saved authentication tokens."""
    print("=== GitHub Copilot - Clear Tokens ===\n")

    auth_setup = CopilotAuthSetup()

    if auth_setup.clear_token_cache():
        print("✓ Tokens cleared successfully!")
        print(f"  Removed: {auth_setup.token_cache_file}\n")
    else:
        print("ℹ  No tokens found to clear.\n")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GitHub Copilot OAuth2 Authentication Setup",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_copilot_auth.py           # Run authentication setup (default)
  python setup_copilot_auth.py setup     # Run authentication setup
  python setup_copilot_auth.py status    # Check authentication status
  python setup_copilot_auth.py clear     # Clear saved tokens

Environment Variables:
  GITHUB_ENTERPRISE_URL    Your GitHub Enterprise URL
                           (default: https://caixabank.ghe.com)
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Setup command
    subparsers.add_parser(
        "setup",
        help="Run OAuth2 device flow authentication and save tokens",
    )

    # Status command
    subparsers.add_parser(
        "status",
        help="Check authentication status and token validity",
    )

    # Clear command
    subparsers.add_parser(
        "clear",
        help="Clear saved authentication tokens",
    )

    args = parser.parse_args()

    if args.command == "setup" or args.command is None:
        setup_auth()
    elif args.command == "status":
        check_status()
    elif args.command == "clear":
        clear_tokens()
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
