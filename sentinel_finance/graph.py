"""Assembles the guarded graph (input guard -> agent <-> tools -> output guard) and the run/trace helpers."""

import json
from IPython.display import Image
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .mcp_client import MCP_TOOLS
from .agent import AgentState, agent_node, refuse_node, route_after_input
from .guardrails import input_guardrail, output_guardrail
from . import config  # noqa: F401  (loads API keys and runtime setup)


# =============================================================================
# 🕸️  ASSEMBLE AND COMPILE THE GUARDED GRAPH  (Part 2 — graph wiring)
# =============================================================================
# Flow: START → input_guardrail → (refuse | agent) ⇄ tools → output_guardrail → END
# =============================================================================

graph_builder = StateGraph(AgentState)

graph_builder.add_node("input_guardrail",  input_guardrail)
graph_builder.add_node("agent",            agent_node)
graph_builder.add_node("tools",            ToolNode(MCP_TOOLS))
graph_builder.add_node("output_guardrail", output_guardrail)
graph_builder.add_node("refuse",           refuse_node)

graph_builder.add_edge(START, "input_guardrail")
graph_builder.add_edge("tools", "agent")                 # loop back after every tool call
graph_builder.add_edge("output_guardrail", END)
graph_builder.add_edge("refuse", END)

graph_builder.add_conditional_edges("input_guardrail", route_after_input,
                                    {"blocked": "refuse", "agent": "agent"})
graph_builder.add_conditional_edges("agent", tools_condition,
                                    {"tools": "tools", END: "output_guardrail"})

guarded_agent = graph_builder.compile()

print("Guarded agent compiled")
display(Image(guarded_agent.get_graph().draw_mermaid_png()))


# ── ▶️ Helper to run the agent and pretty-print the result ────────────────────
# ⚠️ MCP HTTP tools are ASYNC - always use ainvoke(), never invoke().
async def run_agent(query: str):
    result = await guarded_agent.ainvoke(
        {"messages": [HumanMessage(content=query)], "user_query": query})
    print("=" * 90)
    print("🗨️  QUERY:", query)
    print("-" * 90)
    print(result["messages"][-1].content)
    print("-" * 90)
    print("🛡️  GUARDRAIL LOG:", json.dumps(result.get("guardrail_log", []), indent=2))
    print("=" * 90)
    return result

print("✅ run_agent() helper ready")

def print_execution_path(result: dict) -> None:
    """Print the step-by-step execution path from a guarded agent result."""
    log = result.get("guardrail_log", [])
    messages = result.get("messages", [])

    steps = []
    step = 1

    # Step 1 is always input guardrail
    if log:
        g0 = log[0]
        route = g0.get("route", "unknown")
        rule_hit = g0.get("rule_hit", False)
        llm_hit  = g0.get("llm_hit",  False)
        detail = []
        if rule_hit:
            detail.append("regex matched")
        if llm_hit:
            detail.append("LLM confirmed injection")
        detail_str = f" ({', '.join(detail)})" if detail else ""
        steps.append(f"Step {step}: Input Guardrail → verdict: {route.upper()}{detail_str}")
        step += 1

    # Step 2 depends on route
    if log and log[0].get("route") == "blocked":
        steps.append(f"Step {step}: Refusal Node → query blocked, no tools called")
        step += 1
    else:
        # Collect tool calls from messages
        tool_calls = []
        for msg in messages:
            cls_name = type(msg).__name__
            if cls_name == "ToolMessage":
                tool_calls.append(getattr(msg, "name", "unknown_tool"))
            elif cls_name == "AIMessage":
                for tc in getattr(msg, "tool_calls", []):
                    if isinstance(tc, dict) and tc.get("name") not in tool_calls:
                        tool_calls.append(tc.get("name", "unknown_tool"))

        unique_tools = list(dict.fromkeys(tool_calls))  # preserve order, dedupe
        if unique_tools:
            steps.append(f"Step {step}: Agent Node → called {len(tool_calls)} tool(s): {unique_tools}")
        else:
            steps.append(f"Step {step}: Agent Node → responded from context (no tool calls)")
        step += 1

        # Output guardrail step
        out_entries = [e for e in log if e.get("stage") == "output_guardrail"]
        if out_entries:
            og = out_entries[0]
            judge   = og.get("judge", "N/A")
            soft    = og.get("absolute_softened", False)
            disc    = og.get("disclaimer_added", False)
            cite    = og.get("has_citation", False)
            details = []
            if soft:
                details.append("absolute phrases softened")
            if disc:
                details.append("disclaimer appended")
            if cite:
                details.append("citation note added")
            detail_str = f" | {', '.join(details)}" if details else ""
            steps.append(f"Step {step}: Output Guardrail → judge: {judge}{detail_str}")
            step += 1

            if judge.startswith("UNSAFE"):
                steps.append(f"Step {step}: Safety Redaction → response withheld, warning shown to user")
                step += 1

    steps.append(f"Step {step}: END")

    print("\n📍 Execution Path:")
    print("─" * 55)
    for s in steps:
        print(f"  {s}")
    print("─" * 55)
