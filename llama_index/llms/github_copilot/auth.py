"""
Authentication module for GitHub Copilot.
Supports GitHub Enterprise (GHE) environments.

This module handles runtime token management and caching.
For initial setup, use setup_copilot_auth.py script.
"""

import json
import os
import time
from typing import Optional

import httpx
from dotenv import load_dotenv
from llama_index.core.bridge.pydantic import BaseModel, PrivateAttr

load_dotenv()

_CONTENT_TYPE_JSON = "application/json"
_ENV_VAR_OAUTH_TOKEN = "GITHUB_COPILOT_TOKEN"
_ENV_VAR_GHE_URL = "GITHUB_ENTERPRISE_URL"
_DEFAULT_GHE_URL = "https://caixabank.ghe.com"


class CopilotAuth(BaseModel):
    """
    GitHub Copilot authentication handler for runtime token management.

    Supports hybrid token storage:
    - OAuth token (long-lived): Read from GITHUB_COPILOT_TOKEN env var
    - Copilot API token (short-lived): Cached in file, auto-refreshed

    For initial authentication setup, use setup_copilot_auth.py script.

    Example:
        # Assuming you've already run: python setup_copilot_auth.py setup
        auth = CopilotAuth()
        token = auth.get_token()  # Returns valid Copilot API token
    """

    base_url: str = _DEFAULT_GHE_URL
    token_cache_file: str = ".copilot_token_cache.json"

    _github_oauth_token: Optional[str] = PrivateAttr(default=None)
    _copilot_token: Optional[str] = PrivateAttr(default=None)
    _copilot_expires_at: int = PrivateAttr(default=0)
    _api_endpoint: str = PrivateAttr(default="")

    def model_post_init(self, __context) -> None:
        """Load tokens from environment and cache after initialization."""
        env_ghe_url = os.environ.get(_ENV_VAR_GHE_URL)
        if env_ghe_url:
            self.base_url = env_ghe_url.rstrip("/")
        else:
            self.base_url = self.base_url.rstrip("/")

        self._api_endpoint = f"{self.base_url}/api/v3"
        self._load_tokens()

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
        env_token = os.environ.get(_ENV_VAR_OAUTH_TOKEN)
        if env_token:
            self._github_oauth_token = env_token

        if os.path.exists(self.token_cache_file):
            try:
                with open(self.token_cache_file, "r") as f:
                    data = json.load(f)
                    if not self._github_oauth_token:
                        self._github_oauth_token = data.get("github_oauth_token")
                    self._copilot_token = data.get("copilot_token")
                    self._copilot_expires_at = data.get("copilot_expires_at", 0)
                    cached_endpoint = data.get("api_endpoint")
                    if cached_endpoint:
                        self._api_endpoint = cached_endpoint
            except (json.JSONDecodeError, OSError):
                pass

    def _save_cache(self) -> None:
        """Save Copilot API token to cache file."""
        data = {
            "copilot_token": self._copilot_token,
            "copilot_expires_at": self._copilot_expires_at,
            "api_endpoint": self._api_endpoint,
        }
        with open(self.token_cache_file, "w") as f:
            json.dump(data, f)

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
                "No OAuth token found. Run 'python setup_copilot_auth.py setup' first."
            )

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

        assert self._copilot_token is not None
        return self._copilot_token


class AuthenticationError(Exception):
    """GitHub Copilot authentication error."""

    pass
