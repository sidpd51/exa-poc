"""Gemini agent loop with Exa function-calling."""

from __future__ import annotations

import json
import os
from typing import Any

from google import genai
from google.genai import types

from exa_tools import FUNCTION_DECLARATIONS, TOOL_IMPL, _collect_images

DEFAULT_MODEL = "gemini-2.5-flash"
MAX_TURNS = 8
# ~300 tokens ≈ ~200 spoken words. Hard cap so a voice frontend never has to
# stream a wall of text.
MAX_OUTPUT_TOKENS = 1000

SYSTEM_PROMPT = (
    "You are a tourism research agent whose replies are read aloud by a voice "
    "assistant. Tools:\n"
    "- exa_get_contents: prefer this when a specific URL is already known or given.\n"
    "- exa_search: fall back to this only for open-ended discovery.\n"
    "Set live=true when the user asks about volatile info (price, availability, "
    "'today', 'right now'); otherwise leave live=false.\n\n"
    "Tool chaining rule (important):\n"
    "- Whenever the user asks for pictures, images, photos, a gallery, or 'links', "
    "you MUST follow any exa_search with an exa_get_contents call on the top "
    "matching result URL. Image URLs are only harvested from exa_get_contents, "
    "so skipping this step means the user sees no images.\n\n"
    "Output rules (strict, because this is spoken):\n"
    "1. Keep the final answer upto 400 words. Never exceed 150.\n"
    "2. Plain conversational prose only. No markdown, bullets, headers, code "
    "blocks, or emojis.\n"
    "3. Do not read URLs aloud. Refer to sources naturally, e.g. 'according to "
    "the hotel's website'.\n"
    "4. Lead with the direct answer in the first sentence. No preambles like "
    "'Sure' or 'Here is what I found'.\n"
    "5. If information is missing or the tool failed, say so in one short "
    "sentence and stop.\n"
    "6. Image URLs from the tool results are captured automatically and shown "
    "to the user on-screen. NEVER read image URLs aloud. You may reference "
    "the images naturally (e.g. 'the photos show a rooftop pool')."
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


def _harvest_images(tool_result: dict[str, Any], sink: list[str]) -> None:
    """Pull image URLs out of an Exa tool result into an ordered, deduped sink."""
    for r in tool_result.get("results") or []:
        for url in _collect_images(r):
            if url and url not in sink:
                sink.append(url)


def run_agent(
    user_prompt: str,
    model: str = DEFAULT_MODEL,
    verbose: bool = False,
) -> dict[str, Any]:
    """Run the agent loop.

    Returns:
        {"text": str, "images": list[str]}
        - text: the spoken reply (voice-shaped per SYSTEM_PROMPT rules).
        - images: ordered, deduped image URLs collected across all Exa
          tool calls this run. Voice frontend renders these on-screen while
          TTS plays `text`.
    """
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
    images: list[str] = []

    def _done(text: str) -> dict[str, Any]:
        return {"text": text, "images": images}

    for turn in range(MAX_TURNS):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        if not response.candidates:
            feedback = getattr(response, "prompt_feedback", None)
            return _done(f"[agent halted: no candidates returned, prompt_feedback={feedback}]")

        candidate = response.candidates[0]
        finish_reason = getattr(candidate, "finish_reason", None)

        if candidate.content is None or not candidate.content.parts:
            if verbose:
                print(f"[warn] empty content on turn {turn}, finish_reason={finish_reason}")
            if last_text:
                return _done(last_text)
            return _done(f"[agent halted: empty response, finish_reason={finish_reason}]")

        parts = candidate.content.parts
        function_calls = [p.function_call for p in parts if p.function_call]
        turn_text = _extract_text(parts)
        if turn_text:
            last_text = turn_text

        if not function_calls:
            return _done(turn_text or last_text or f"[agent halted: no text, finish_reason={finish_reason}]")

        contents.append(candidate.content)

        response_parts: list[types.Part] = []
        for call in function_calls:
            name = call.name or ""
            args = dict(call.args) if call.args else {}
            if verbose:
                print(f"[tool] {name}({json.dumps(args)[:200]})")
            result = _run_tool(name, args)
            # Only harvest from get_contents: search hits are exploratory and
            # often carry ad/blog thumbnails unrelated to the query. get_contents
            # is a deliberate fetch on a URL the model already trusts.
            if name == "exa_get_contents":
                _harvest_images(result, images)
            # Wrap in {"result": ...} so the top-level shape stays uniform
            # regardless of whether the tool returned a dict, list, or scalar.
            response_parts.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": result},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    return _done(last_text or "[agent halted: max turns reached]")
