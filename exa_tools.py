"""Exa HTTP tools + Gemini function-declaration schemas."""

from __future__ import annotations

import os
from typing import Any

import requests

EXA_BASE = "https://api.exa.ai"


class ExaError(RuntimeError):
    pass


def _api_key() -> str:
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise ExaError("EXA_API_KEY is not set")
    return key


def exa_search(
    query: str,
    num_results: int = 5,
    category: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "query": query,
        "numResults": num_results,
        "contents": {"text": True, "highlights": True},
    }
    if category:
        payload["category"] = category

    resp = requests.post(
        f"{EXA_BASE}/search",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
        json=payload,
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def exa_get_contents(
    url: str,
    live: bool = False,
    subpages: int = 0,
    subpage_target: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "urls": [url],
        "text": {"maxCharacters": 4000},
        "maxAgeHours": 0 if live else 24,
        "livecrawl": "always" if live else "preferred",
        "livecrawlTimeout": 12000,
    }
    if subpages:
        payload["subpages"] = subpages
    if subpage_target:
        payload["subpageTarget"] = subpage_target

    resp = requests.post(
        f"{EXA_BASE}/contents",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
        json=payload,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


# Gemini function declarations. Note:
#   - Field name is "parameters" (not "input_schema" like Anthropic).
#   - Types are uppercase per Gemini's Schema enum.
#   - "default" is intentionally omitted; the Python impl supplies defaults.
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
