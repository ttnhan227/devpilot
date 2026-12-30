"""In-memory runtime settings overrides (never exposes raw API keys)."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.core.config import ProviderName, Settings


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
    ) -> None:
        """Apply partial runtime updates without losing untouched fields."""
        if llm_provider is not None:
            self._overrides["llm_provider"] = llm_provider
        if llm_model is not None and llm_model.strip():
            self._overrides["llm_model"] = llm_model.strip()
        if llm_base_url_provided:
            cleaned_url = llm_base_url.strip() if isinstance(llm_base_url, str) else ""
            self._overrides["llm_base_url"] = cleaned_url or None
        if clear_api_key:
            self._overrides["llm_api_key"] = None
        elif llm_api_key is not None and llm_api_key.strip():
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
