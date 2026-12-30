"""In-memory runtime settings overrides (never exposes raw API keys)."""

import ipaddress
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from app.core.config import ProviderName, Settings

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_BLOCKED_METADATA_HOSTS: frozenset[str] = frozenset(
    {"metadata.google.internal", "metadata"}
)


class InvalidBaseUrlError(Exception):
    """Raised when a configured LLM base URL violates SSRF / scheme safety rules."""


def _extract_host_port(url: str | None) -> tuple[str, int | None] | None:
    if not url or not url.strip():
        return None
    parsed = urlparse(url.strip())
    if not parsed.hostname:
        return None
    return (parsed.hostname.lower(), parsed.port)


def validate_llm_base_url(url: str, *, allow_private: bool = False) -> str:
    """Validate an outbound LLM base URL against SSRF and unsafe schemes."""
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    if parsed.scheme not in {"http", "https"}:
        raise InvalidBaseUrlError(
            f"Unsupported URL scheme '{parsed.scheme or 'none'}'. Only https:// or loopback http:// is allowed."
        )
    if parsed.username or parsed.password:
        raise InvalidBaseUrlError("Credentials embedded in llm_base_url are not allowed.")
    if not parsed.hostname:
        raise InvalidBaseUrlError("llm_base_url must include a valid host.")

    host = parsed.hostname.lower()
    if host in _BLOCKED_METADATA_HOSTS:
        raise InvalidBaseUrlError(f"Blocked metadata host in llm_base_url: {host}")

    is_loopback = host in _LOOPBACK_HOSTS
    if parsed.scheme == "http" and not is_loopback:
        raise InvalidBaseUrlError(
            "Plain http:// is only allowed for loopback hosts (localhost / 127.0.0.1)."
        )

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None

    if ip is not None and not ip.is_loopback:
        if not allow_private and (
            ip.is_private
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise InvalidBaseUrlError(
                f"Private, link-local, or reserved IP address is not allowed in llm_base_url: {host}"
            )

    return cleaned


def mask_api_key(api_key: str | None) -> str | None:
    """Return a safe masked hint for an API key, never the raw secret."""
    if not api_key or not api_key.strip():
        return None
    cleaned = api_key.strip()
    if len(cleaned) <= 8:
        return "****"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


class RuntimeSettingsStore:
    """Process-scoped in-memory overrides applied on top of base .env Settings."""

    def __init__(self) -> None:
        self._overrides: dict[str, Any] = {}

    def apply_to(self, base: "Settings") -> "Settings":
        """Return Settings with any active runtime overrides applied."""
        if not self._overrides:
            return base
        return base.model_copy(update=self._overrides)

    def update(
        self,
        *,
        llm_provider: "ProviderName | None" = None,
        llm_model: str | None = None,
        llm_base_url: str | None = None,
        llm_base_url_provided: bool = False,
        llm_api_key: str | None = None,
        clear_api_key: bool = False,
        agent_max_steps: int | None = None,
        current_base_url: str | None = None,
        allow_private_urls: bool = False,
    ) -> None:
        """Apply partial runtime updates without losing untouched fields."""
        new_key_supplied = bool(llm_api_key is not None and llm_api_key.strip())
        base_url_host_changed = False

        if llm_base_url_provided:
            cleaned_url = llm_base_url.strip() if isinstance(llm_base_url, str) else ""
            if cleaned_url:
                validated_url = validate_llm_base_url(
                    cleaned_url,
                    allow_private=allow_private_urls,
                )
                old_host = _extract_host_port(current_base_url)
                new_host = _extract_host_port(validated_url)
                base_url_host_changed = old_host != new_host
                self._overrides["llm_base_url"] = validated_url
            else:
                self._overrides["llm_base_url"] = None

        if llm_provider is not None:
            self._overrides["llm_provider"] = llm_provider
        if llm_model is not None and llm_model.strip():
            self._overrides["llm_model"] = llm_model.strip()

        if clear_api_key or (base_url_host_changed and not new_key_supplied):
            self._overrides["llm_api_key"] = None
        elif new_key_supplied and llm_api_key is not None:
            self._overrides["llm_api_key"] = llm_api_key.strip()

        if agent_max_steps is not None:
            self._overrides["agent_max_steps"] = agent_max_steps

    def reset(self) -> None:
        """Clear all in-memory runtime overrides."""
        self._overrides.clear()


_runtime_settings_store = RuntimeSettingsStore()


def get_runtime_settings_store() -> RuntimeSettingsStore:
    """Return the process-scoped RuntimeSettingsStore."""
    return _runtime_settings_store


def persist_settings_to_env(settings: "Settings", env_path: Path | None = None) -> None:
    """Upsert active provider/model/key settings into the gitignored local .env file."""
    target = env_path or (Path(__file__).resolve().parents[2] / ".env")
    updates: dict[str, str | None] = {
        "LLM_PROVIDER": settings.llm_provider,
        "LLM_MODEL": settings.llm_model,
        "LLM_BASE_URL": settings.llm_base_url,
        "LLM_API_KEY": settings.llm_api_key,
        "AGENT_MAX_STEPS": str(settings.agent_max_steps),
    }

    existing_lines = (
        target.read_text(encoding="utf-8").splitlines() if target.is_file() else []
    )
    remaining = dict(updates)
    new_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in remaining:
            val = remaining.pop(key)
            if val is not None and str(val).strip():
                safe_val = str(val).replace("\r", "").replace("\n", "")
                new_lines.append(f"{key}={safe_val}")
            # If None/blank, omit the key so cleared keys don't linger in .env
        else:
            new_lines.append(line)

    for key, val in remaining.items():
        if val is not None and str(val).strip():
            safe_val = str(val).replace("\r", "").replace("\n", "")
            new_lines.append(f"{key}={safe_val}")

    target.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
