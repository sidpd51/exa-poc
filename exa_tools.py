"""Exa research tools (exa-py SDK) + Gemini function-declaration schemas.

`exa.search()` is the "combined" call — one HTTP round-trip returns both the
search results AND the page contents (text, highlights, images). The old
`search_and_contents` was renamed to plain `search` in the newer SDK.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

from exa_py import Exa

IMAGE_LINKS_PER_RESULT = 5

# Path fragments that indicate site chrome (WP template/plugin assets).
_CHROME_PATH_TOKENS = ("/themes/", "/plugins/", "/wp-includes/")
# Filename tokens that indicate branding/UI, not content.
_CHROME_FILENAME_TOKENS = ("logo", "favicon", "sprite", "avatar")
# Extensions we accept as actual images. Exa's image_links occasionally leaks
# page URLs (e.g. links wrapping <img> tags), so we gate on file extension.
_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif", ".svg")


def _is_chrome_url(url: str) -> bool:
    if not url:
        return True
    lower = url.lower()
    if any(tok in lower for tok in _CHROME_PATH_TOKENS):
        return True
    filename = urlparse(lower).path.rsplit("/", 1)[-1]
    return any(tok in filename for tok in _CHROME_FILENAME_TOKENS)


def _looks_like_image(url: str) -> bool:
    if not url:
        return False
    path = urlparse(url.lower()).path
    return path.endswith(_IMAGE_EXTENSIONS)


def _same_site(host_a: str, host_b: str) -> bool:
    """Loose registered-domain match: same host, or one is a subdomain of the other.
    Not eTLD-aware (treats co.uk naively), which is fine for POC hotel domains.
    """
    a = host_a.lower().removeprefix("www.")
    b = host_b.lower().removeprefix("www.")
    if not a or not b:
        return False
    return a == b or a.endswith("." + b) or b.endswith("." + a)


class ExaError(RuntimeError):
    pass


def _client() -> Exa:
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise ExaError("EXA_API_KEY is not set")
    return Exa(api_key=key)


def _result_to_dict(r: Any) -> dict[str, Any]:
    """Trim an Exa Result to the fields useful for downstream LLM reasoning.

    Includes the hero image plus up to N secondary images from extras. The
    voice-frontend caller uses these to render a hotel gallery alongside the
    spoken answer.
    """
    text = getattr(r, "text", None) or ""
    extras = getattr(r, "extras", None) or {}
    return {
        "url": getattr(r, "url", None),
        "title": getattr(r, "title", None),
        "text": text[:4000],
        "highlights": getattr(r, "highlights", None),
        "author": getattr(r, "author", None),
        "published_date": getattr(r, "published_date", None),
        "image": getattr(r, "image", None),
        "image_links": extras.get("image_links", []),
    }


def _collect_images(result_dict: dict[str, Any]) -> list[str]:
    """Flatten hero + gallery image URLs, deduped and filtered.

    Drops (a) site chrome (logos, template assets) and (b) images whose host
    doesn't share a registered domain with the result URL — Exa sometimes
    surfaces images from other pages sharing the crawl, e.g. blog thumbnails
    that have nothing to do with the queried hotel.
    """
    result_host = urlparse(result_dict.get("url") or "").hostname or ""

    candidates: list[str] = []
    hero = result_dict.get("image")
    if hero:
        candidates.append(hero)
    candidates.extend(result_dict.get("image_links") or [])

    urls: list[str] = []
    for u in candidates:
        if not u or u in urls:
            continue
        if not _looks_like_image(u):
            continue
        if _is_chrome_url(u):
            continue
        img_host = urlparse(u).hostname or ""
        if result_host and img_host and not _same_site(img_host, result_host):
            continue
        urls.append(u)
    return urls


def exa_search(
    query: str,
    num_results: int = 5,
    category: str | None = None,
) -> dict[str, Any]:
    exa = _client()
    kwargs: dict[str, Any] = {
        "num_results": num_results,
        "contents": {
            "text": True,
            "highlights": True,
            "extras": {"image_links": IMAGE_LINKS_PER_RESULT},
        },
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
        # Exa deprecated `livecrawl`; `max_age_hours` is the sole cache knob now.
        # 0 = force fresh crawl, 24 = accept up to 24h-old cache.
        "max_age_hours": 0 if live else 24,
        "extras": {"image_links": IMAGE_LINKS_PER_RESULT},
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
            "Semantic web search that also returns page text, highlights, and "
            "image URLs for each hit in one call. Use to discover hotel/tour "
            "operator pages when you don't already have a URL."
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
            "Fetch structured content (text, highlights, images) from a known "
            "URL. Use for a specific hotel/tour operator page you already know "
            "the address of. Set live=true for price/availability questions, "
            "live=false for stable info like amenities or descriptions."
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
