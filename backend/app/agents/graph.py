"""LangGraph StateGraph assembly for the multi-step Research Agent."""

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.nodes import (
    citation_validation_node,
    evidence_evaluation_node,
    query_understanding_node,
    report_generation_node,
    research_planning_node,
    research_refinement_node,
    research_retrieval_node,
    should_continue_research,
    should_skip_retrieval,
)
from app.agents.state import ResearchAgentState
from app.agents.tools import AgentToolContext

_SHARED_CHECKPOINTER = MemorySaver()


def get_shared_checkpointer() -> MemorySaver:
    """Return the process-wide LangGraph MemorySaver checkpointer."""
    return _SHARED_CHECKPOINTER


def build_research_graph(
    tool_ctx: AgentToolContext,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """Compile the stateful multi-step LangGraph Research Agent workflow."""
    graph = StateGraph(ResearchAgentState)

    graph.add_node("query_understanding", lambda state: query_understanding_node(state, tool_ctx))
    graph.add_node("research_planning", lambda state: research_planning_node(state, tool_ctx))
    graph.add_node("research_retrieval", lambda state: research_retrieval_node(state, tool_ctx))
    graph.add_node("evidence_evaluation", lambda state: evidence_evaluation_node(state, tool_ctx))
    graph.add_node("research_refinement", lambda state: research_refinement_node(state, tool_ctx))
    graph.add_node("report_generation", lambda state: report_generation_node(state, tool_ctx))
    graph.add_node("citation_validation", lambda state: citation_validation_node(state, tool_ctx))

    graph.add_edge(START, "query_understanding")
    graph.add_edge("query_understanding", "research_planning")
    graph.add_conditional_edges(
        "research_planning",
        should_skip_retrieval,
        {
            "research_retrieval": "research_retrieval",
            "report_generation": "report_generation",
        },
    )
    graph.add_edge("research_retrieval", "evidence_evaluation")
    graph.add_conditional_edges(
        "evidence_evaluation",
        should_continue_research,
        {
            "research_refinement": "research_refinement",
            "report_generation": "report_generation",
        },
    )
    graph.add_edge("research_refinement", "research_retrieval")
    graph.add_edge("report_generation", "citation_validation")
    graph.add_edge("citation_validation", END)

    return graph.compile(checkpointer=checkpointer or _SHARED_CHECKPOINTER)
