"""Gemini agent loop with Exa function-calling."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

from exa_tools import FUNCTION_DECLARATIONS, TOOL_IMPL

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TURNS = 8
MAX_OUTPUT_TOKENS = 2048

SYSTEM_PROMPT = (
    "You are a tourism research agent. You have two tools:\n"
    "- exa_get_contents: prefer this when a specific URL is already known or given.\n"
    "- exa_search: fall back to this only for open-ended discovery.\n\n"
    "Set live=true when the user asks about volatile info (price, availability, "
    "'today', 'right now'). Otherwise leave live=false to allow cached content.\n"
    "Cite the source URL(s) you used at the end of your final answer."
)


def _run_tool(name: str, tool_input: dict[str, Any]) -> dict[str, Any]:
    impl = TOOL_IMPL.get(name)
    if impl is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return impl(tool_input)
    except Exception as e:
        return {"error": type(e).__name__, "message": str(e)}


def _client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return genai.Client(api_key=api_key)


def _extract_text(parts: list[types.Part]) -> str:
    chunks: list[str] = []
    for p in parts:
        text = getattr(p, "text", None)
        if text:
            chunks.append(text)
    return "\n".join(chunks).strip()


def run_agent(
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    verbose: bool = False,
) -> str:
    client = _client()

    tools = [types.Tool(function_declarations=FUNCTION_DECLARATIONS)]
    # thinking_budget=0 disables 2.5-series "thinking" for this call. Thinking is
    # useful for hard reasoning but for a tool-orchestration loop it just eats
    # the output-token budget and can leave `candidate.content` empty on turn 2+.
    config = types.GenerateContentConfig(
        tools=tools,
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )

    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part(text=user_prompt)])
    ]

    last_text = ""

    for turn in range(MAX_TURNS):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        if not response.candidates:
            feedback = getattr(response, "prompt_feedback", None)
            return f"[agent halted: no candidates returned, prompt_feedback={feedback}]"

        candidate = response.candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)

        if candidate.content is None or not candidate.content.parts:
            if verbose:
                print(f"[warn] empty content on turn {turn}, finish_reason={finish_reason}")
            if last_text:
                return last_text
            return f"[agent halted: empty response, finish_reason={finish_reason}]"

        parts = candidate.content.parts
        function_calls = [p.function_call for p in parts if p.function_call]
        turn_text = _extract_text(parts)
        if turn_text:
            last_text = turn_text

        if not function_calls:
            return turn_text or last_text or f"[agent halted: no text, finish_reason={finish_reason}]"

        contents.append(candidate.content)

        response_parts: list[types.Part] = []
        for call in function_calls:
            name = call.name or ""
            args = dict(call.args) if call.args else {}
            if verbose:
                print(f"[tool] {name}({json.dumps(args)[:200]})")
            result = _run_tool(name, args)
            # Wrap in {"result": ...} so the top-level shape stays uniform
            # regardless of whether the tool returned a dict, list, or scalar.
            response_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    return last_text or "[agent halted: max turns reached]"
