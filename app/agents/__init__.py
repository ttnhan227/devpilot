"""Day 4–5 agent package: ToolRegistry, permissions, memory, InvestigationAgent, and DI helpers."""

from functools import lru_cache
from pathlib import Path

from fastapi import Depends

from app.agents.investigator import AGENT_SYSTEM_PROMPT, HARD_MAX_STEPS, InvestigationAgent
from app.agents.memory import ConversationSession, ConversationStore, ConversationTurn
from app.agents.permissions import ToolPermissionError, ToolPermissionPolicy
from app.agents.tool_registry import ToolExecutionOutcome, ToolRegistry
from app.core.config import Settings, get_settings
from app.core.workspaces import WorkspaceManager, get_workspace_manager
from app.mcp.tools import WorkspaceToolbox
from app.retrieval import RAGService, get_rag_service
from app.services import LLMClient, get_llm_client


_DEFAULT_CONVERSATIONS_PATH = Path.home() / ".devpilot" / "conversations.json"


@lru_cache
def _cached_conversation_store(max_messages: int) -> ConversationStore:
    """Keep ConversationStore alive across requests and persist recent sessions locally."""
    return ConversationStore(
        max_messages=max_messages,
        persist_path=_DEFAULT_CONVERSATIONS_PATH,
    )


def get_conversation_store(
    settings: Settings = Depends(get_settings),
) -> ConversationStore:
    """FastAPI dependency returning the process-scoped ConversationStore."""
    return _cached_conversation_store(settings.agent_max_history_messages)


def get_tool_registry(
    settings: Settings = Depends(get_settings),
    workspace_manager: WorkspaceManager = Depends(get_workspace_manager),
    rag_service: RAGService = Depends(get_rag_service),
) -> ToolRegistry:
    """FastAPI dependency wiring WorkspaceToolbox, RAGService, permissions, and timeout."""
    toolbox = WorkspaceToolbox(
        workspace_manager.active_workspace,
        max_file_bytes=settings.mcp_max_file_bytes,
        max_search_results=settings.mcp_max_search_results,
    )
    policy = ToolPermissionPolicy(
        allowed_tools=settings.parsed_agent_allowed_tools,
        max_tool_calls_per_run=settings.agent_max_tool_calls_per_run,
    )
    return ToolRegistry(
        toolbox=toolbox,
        rag_service=rag_service,
        permission_policy=policy,
        tool_timeout_seconds=settings.agent_tool_timeout_seconds,
    )


def get_investigation_agent(
    llm_client: LLMClient = Depends(get_llm_client),
    tool_registry: ToolRegistry = Depends(get_tool_registry),
    conversation_store: ConversationStore = Depends(get_conversation_store),
    settings: Settings = Depends(get_settings),
) -> InvestigationAgent:
    """FastAPI dependency constructing an InvestigationAgent."""
    return InvestigationAgent(
        llm_client=llm_client,
        tool_registry=tool_registry,
        conversation_store=conversation_store,
        settings=settings,
    )


__all__ = [
    "AGENT_SYSTEM_PROMPT",
    "ConversationSession",
    "ConversationStore",
    "ConversationTurn",
    "HARD_MAX_STEPS",
    "InvestigationAgent",
    "ToolExecutionOutcome",
    "ToolPermissionError",
    "ToolPermissionPolicy",
    "ToolRegistry",
    "get_conversation_store",
    "get_investigation_agent",
    "get_tool_registry",
]
