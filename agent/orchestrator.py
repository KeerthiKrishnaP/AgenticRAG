"""
Gemma 4 agentic orchestrator — fully local, zero API costs.

Uses Gemma 4's native tool-calling to run an agentic loop:
  User query -> Gemma reasons -> calls tools -> reasons again -> ... -> final answer

Gemma 4 decides WHEN and HOW to use the RAG tools. It can search multiple times,
reformulate queries, inspect chunks, and decide when it has enough context.
"""

import config
from models.gemma import GemmaModel
from agent.prompts import ORCHESTRATOR_SYSTEM_PROMPT
from agent.tools import TOOL_DEFINITIONS, handle_tool_call


def run_agent_loop(
    model: GemmaModel,
    user_query: str,
    conversation_history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    """
    Run the agentic loop: Gemma 4 reasons and calls tools until it produces
    a final text response.

    Returns (final_answer, updated_conversation_history).
    """
    if conversation_history is None:
        conversation_history = [
            {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
        ]

    conversation_history.append({"role": "user", "content": user_query})

    for _turn in range(config.MAX_AGENT_TURNS):
        raw_text, tool_calls = model.generate_with_tools(
            messages=conversation_history,
            tools=TOOL_DEFINITIONS,
        )

        # No tool calls — Gemma produced a final text answer
        if not tool_calls:
            # Strip any residual formatting from the answer
            answer = _clean_response(raw_text)
            conversation_history.append({"role": "assistant", "content": answer})
            return answer, conversation_history

        # Record what the model said (including tool call intent)
        conversation_history.append({"role": "assistant", "content": raw_text})

        # Execute each tool call and feed results back
        for call in tool_calls:
            name = call["name"]
            args = call["arguments"]
            print(f"  [tool] {name}({_summarize_input(args)})")

            result = handle_tool_call(name, args)
            conversation_history.append({
                "role": "tool",
                "name": name,
                "content": result,
            })

    return (
        "Reached the maximum number of reasoning steps. Please try a more specific query.",
        conversation_history,
    )


def _clean_response(text: str) -> str:
    """Remove empty code blocks or formatting artifacts from the response."""
    text = text.strip()
    # If the entire response is wrapped in a code block with no tool call, unwrap it
    if text.startswith("```") and text.endswith("```"):
        inner = text[3:].lstrip("\n")
        if inner.endswith("```"):
            inner = inner[:-3].rstrip("\n")
        # Only unwrap if it doesn't look like a tool call
        if '"name"' not in inner:
            text = inner
    return text


def _summarize_input(tool_input: dict) -> str:
    """Short summary of tool input for logging."""
    parts = []
    for key, value in tool_input.items():
        val_str = str(value)
        if len(val_str) > 60:
            val_str = val_str[:57] + "..."
        parts.append(f"{key}={val_str!r}")
    return ", ".join(parts)
