"""
LangGraph wiring — Supervisor + 4 nodes + reflect + persist.
Linear DAG with robust error propagation.
"""
from __future__ import annotations

import logging
from typing import Any

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    AgentState,
    analyst_node,
    collector_node,
    forecaster_node,
    persist_node,
    reflect_node,
    supervisor_node,
    visualizer_alert_node,
)

logger = logging.getLogger(__name__)


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("collector", collector_node)
    g.add_node("analyst", analyst_node)
    g.add_node("forecaster", forecaster_node)
    g.add_node("visualizer", visualizer_alert_node)
    g.add_node("reflect", reflect_node)
    g.add_node("persist", persist_node)

    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "collector")
    g.add_edge("collector", "analyst")
    g.add_edge("analyst", "forecaster")
    g.add_edge("forecaster", "visualizer")
    g.add_edge("visualizer", "reflect")
    g.add_edge("reflect", "persist")
    g.add_edge("persist", END)
    return g


_compiled = None


def get_compiled():
    global _compiled
    if _compiled is None:
        _compiled = build_graph().compile()
    return _compiled


def run_pipeline(initial: AgentState | None = None) -> AgentState:
    """Run full geopolitical prediction pipeline."""
    init: AgentState = dict(initial or {})
    init.setdefault("errors", [])
    init.setdefault("pipeline_mode", "manual")
    init.setdefault("user_query", "")
    try:
        out = get_compiled().invoke(init)
        return out  # type: ignore[return-value]
    except Exception as e:
        logger.exception("pipeline failed: %s", e)
        base = dict(init)
        base["errors"] = list(base.get("errors") or []) + [str(e)]
        base["reflection"] = f"Pipeline exception: {e}"
        return base  # type: ignore[return-value]


def run_chat_turn(user_text: str) -> AgentState:
    """Chat-oriented run — user query drives focus."""
    return run_pipeline(
        {
            "user_query": user_text,
            "pipeline_mode": "chat",
            "errors": [],
        }
    )


def as_dict(state: AgentState) -> dict[str, Any]:
    return dict(state)
