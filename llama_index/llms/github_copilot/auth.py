"""
Authentication module for GitHub Copilot OAuth Device Flow.
Supports GitHub Enterprise (GHE) environments.

This module is adapted from langchain-github-copilot for use with LlamaIndex.
"""

import json
import os
import time
from typing import Optional

import httpx
from dotenv import load_dotenv
from llama_index.core.bridge.pydantic import BaseModel, PrivateAttr

# Load .env file if present
load_dotenv()

# Constants
_CONTENT_TYPE_JSON = "application/json"
_ENV_VAR_OAUTH_TOKEN = "GITHUB_COPILOT_TOKEN"
_ENV_VAR_GHE_URL = "GITHUB_ENTERPRISE_URL"

# Default GHE URL (CaixaBank)
_DEFAULT_GHE_URL = "https://caixabank.ghe.com"


class CopilotAuth(BaseModel):
    """
    GitHub Copilot authentication using OAuth Device Flow for GitHub Enterprise.

    Supports hybrid token storage:
    - OAuth token (long-lived): Read from GITHUB_COPILOT_TOKEN env var or .env file
    - Copilot API token (short-lived): Cached in file, auto-refreshed

    Example:
        # Option 1: Set env vars (recommended for production)
        # export GITHUB_ENTERPRISE_URL=https://caixabank.ghe.com
        # export GITHUB_COPILOT_TOKEN=gho_xxxxxxxxxxxx
        auth = CopilotAuth()
        token = auth.get_token()

        # Option 2: Interactive setup (first time)
        auth = CopilotAuth()
        if not auth.is_authenticated:
            device_info = auth.start_device_flow()
            print(f"Open {device_info['verification_uri']} and enter: {device_info['user_code']}")
            auth.wait_for_authorization(device_info['device_code'])
        token = auth.get_token()

        # Option 3: Custom GHE URL
        auth = CopilotAuth(base_url="https://your-company.ghe.com")
    """

    # Configurable base URL for GHE
    base_url: str = _DEFAULT_GHE_URL
    client_id: str = "Iv1.b507a08c87ecfe98"
    token_cache_file: str = ".copilot_token_cache.json"

    # Internal state (private)
    _github_oauth_token: Optional[str] = PrivateAttr(default=None)
    _copilot_token: Optional[str] = PrivateAttr(default=None)
    _copilot_expires_at: int = PrivateAttr(default=0)
    _api_endpoint: str = PrivateAttr(default="")

    def model_post_init(self, __context) -> None:
        """Load tokens from environment and cache after initialization."""
        # Check for GHE URL in environment
        env_ghe_url = os.environ.get(_ENV_VAR_GHE_URL)
        if env_ghe_url:
            self.base_url = env_ghe_url.rstrip("/")
        else:
            self.base_url = self.base_url.rstrip("/")

        # Set default API endpoint based on GHE URL
        self._api_endpoint = f"{self.base_url}/api/v3"

        self._load_tokens()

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

    @property
    def is_authenticated(self) -> bool:
        """Check if there's a saved OAuth token."""
        return self._github_oauth_token is not None

    @property
    def api_endpoint(self) -> str:
        """Return the Copilot API endpoint."""
        return self._api_endpoint

    def _load_tokens(self) -> None:
        """Load OAuth token from env var, and Copilot token from cache."""
        # Priority 1: Environment variable (recommended)
        env_token = os.environ.get(_ENV_VAR_OAUTH_TOKEN)
        if env_token:
            self._github_oauth_token = env_token

        # Priority 2: Cache file (for backward compatibility and Copilot token)
        if os.path.exists(self.token_cache_file):
            try:
                with open(self.token_cache_file, "r") as f:
                    data = json.load(f)
                    # Only load OAuth from cache if not in env
                    if not self._github_oauth_token:
                        self._github_oauth_token = data.get("github_oauth_token")
                    # Always load Copilot token cache
                    self._copilot_token = data.get("copilot_token")
                    self._copilot_expires_at = data.get("copilot_expires_at", 0)
                    # Load API endpoint from cache if available
                    cached_endpoint = data.get("api_endpoint")
                    if cached_endpoint:
                        self._api_endpoint = cached_endpoint
            except (json.JSONDecodeError, OSError):
                pass

    def _save_cache(self) -> None:
        """Save Copilot token to cache file (not OAuth token if from env)."""
        data = {
            "copilot_token": self._copilot_token,
            "copilot_expires_at": self._copilot_expires_at,
            "api_endpoint": self._api_endpoint,
        }
        # Only save OAuth token if not from environment
        if not os.environ.get(_ENV_VAR_OAUTH_TOKEN):
            data["github_oauth_token"] = self._github_oauth_token

        with open(self.token_cache_file, "w") as f:
            json.dump(data, f)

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
            raise AuthenticationError(f"Error getting device code: {response.text}")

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
                raise AuthenticationError(f"Polling error: {response.text}")

            data = response.json()

            if "access_token" in data:
                self._github_oauth_token = data["access_token"]
                self._save_cache()
                return data["access_token"]

            if data.get("error") == "authorization_pending":
                time.sleep(interval)
                continue

            if "error" in data:
                raise AuthenticationError(f"OAuth error: {data['error']}")

        raise AuthenticationError("Timeout waiting for user authorization")

    def get_token(self, force_refresh: bool = False) -> str:
        """
        Get a valid Copilot API token.

        Args:
            force_refresh: If True, force token refresh even if not expired

        Returns:
            Copilot API token ready to use

        Raises:
            AuthenticationError: If no OAuth token exists or retrieval fails
        """
        if not self._github_oauth_token:
            raise AuthenticationError(
                "No OAuth token found. Run start_device_flow() and wait_for_authorization() first."
            )

        # If the Copilot token is still valid (with 5 min buffer), reuse it
        # Unless refresh is forced
        if (
            not force_refresh
            and self._copilot_token
            and time.time() < self._copilot_expires_at - 300
        ):
            return self._copilot_token

        response = httpx.get(
            self.copilot_token_url,
            headers={
                "Accept": _CONTENT_TYPE_JSON,
                "Authorization": f"Bearer {self._github_oauth_token}",
                "User-Agent": "GithubCopilot/1.250.0",
                "Editor-Version": "vscode/1.102.0",
                "Editor-Plugin-Version": "copilot/1.250.0",
            },
        )

        if response.status_code != 200:
            raise AuthenticationError(f"Error getting Copilot API token: {response.text}")

        data = response.json()
        self._copilot_token = data["token"]
        self._copilot_expires_at = data["expires_at"]
        self._api_endpoint = data["endpoints"]["api"]
        self._save_cache()

        # Token cannot be None here
        assert self._copilot_token is not None
        return self._copilot_token

    def clear_cache(self) -> None:
        """Delete saved tokens."""
        if os.path.exists(self.token_cache_file):
            os.remove(self.token_cache_file)
        self._github_oauth_token = None
        self._copilot_token = None
        self._copilot_expires_at = 0


class AuthenticationError(Exception):
    """GitHub Copilot authentication error."""

    pass
