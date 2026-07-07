"""Exa research tools (exa-py SDK) + Gemini function-declaration schemas."""

from __future__ import annotations

import os
from typing import Any

from exa_py import Exa


class ExaError(RuntimeError):
    pass


def _client() -> Exa:
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise ExaError("EXA_API_KEY is not set")
    return Exa(api_key=key)


def _result_to_dict(r: Any) -> dict[str, Any]:
    """Trim an Exa Result to the fields useful for downstream LLM reasoning.

    The SDK's Result dataclass has ~15 fields; sending the whole thing to
    Gemini as JSON is wasteful and noisy for a voice-mode reply.
    """
    text = getattr(r, "text", None) or ""
    return {
        "url": getattr(r, "url", None),
        "title": getattr(r, "title", None),
        "text": text[:4000],
        "highlights": getattr(r, "highlights", None),
        "author": getattr(r, "author", None),
        "published_date": getattr(r, "published_date", None),
    }


def exa_search(
    query: str,
    num_results: int = 5,
    category: str | None = None,
) -> dict[str, Any]:
    exa = _client()
    kwargs: dict[str, Any] = {
        "num_results": num_results,
        "contents": {"text": True, "highlights": True},
    }
    if category:
        kwargs["category"] = category

    response = exa.search(query, **kwargs)
    return {"results": [_result_to_dict(r) for r in response.results]}


def exa_get_contents(
    url: str,
    live: bool = False,
    subpages: int = 0,
    subpage_target: list[str] | None = None,
) -> dict[str, Any]:
    exa = _client()
    kwargs: dict[str, Any] = {
        "text": {"max_characters": 4000},
        "livecrawl": "always" if live else "preferred",
        "livecrawl_timeout": 12000,
        "max_age_hours": 0 if live else 24,
    }
    if subpages:
        kwargs["subpages"] = subpages
    if subpage_target:
        kwargs["subpage_target"] = subpage_target

    response = exa.get_contents([url], **kwargs)
    return {"results": [_result_to_dict(r) for r in response.results]}


FUNCTION_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "exa_search",
        "description": (
            "Semantic web search. Use to discover hotel/tour operator pages, reviews, "
            "or topic content when you don't already have a URL."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Natural language search query",
                },
                "num_results": {
                    "type": "INTEGER",
                    "description": "Number of results to return (default 5)",
                },
                "category": {
                    "type": "STRING",
                    "enum": ["company", "news", "personal site", "research paper"],
                    "description": "Optional vertical filter",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "exa_get_contents",
        "description": (
            "Fetch structured content from a known URL. Use for a specific hotel/tour "
            "operator page you already know the address of. Set live=true for "
            "price/availability questions, live=false for stable info like amenities "
            "or descriptions."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "url": {"type": "STRING"},
                "live": {
                    "type": "BOOLEAN",
                    "description": (
                        "true = force fresh crawl, false = allow cached content up to 24h old"
                    ),
                },
                "subpages": {
                    "type": "INTEGER",
                    "description": "number of child pages to crawl for deeper extraction",
                },
                "subpage_target": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                    "description": "e.g. ['rooms', 'pricing', 'packages']",
                },
            },
            "required": ["url"],
        },
    },
]


TOOL_IMPL: dict[str, Any] = {
    "exa_search": lambda i: exa_search(
        i["query"],
        i.get("num_results", 5),
        i.get("category"),
    ),
    "exa_get_contents": lambda i: exa_get_contents(
        i["url"],
        i.get("live", False),
        i.get("subpages", 0),
        i.get("subpage_target"),
    ),
}
