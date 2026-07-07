# Exa as an HTTP Tool for Your Agent

Two tools, matching the pattern Exa's own docs use: `exa_search` (discover) and `exa_get_contents` (fetch/livecrawl a known URL). For your tourism use case, `exa_get_contents` is the one you'll lean on most, since you usually already know the operator's URL.

## 1. Tool definitions (Claude Messages API `tools` format)

```json
[
  {
    "name": "exa_search",
    "description": "Semantic web search. Use to discover hotel/tour operator pages, reviews, or topic content when you don't already have a URL.",
    "input_schema": {
      "type": "object",
      "properties": {
        "query": { "type": "string", "description": "Natural language search query" },
        "num_results": { "type": "integer", "default": 5 },
        "category": {
          "type": "string",
          "enum": ["company", "news", "personal site", "research paper"],
          "description": "Optional vertical filter"
        }
      },
      "required": ["query"]
    }
  },
  {
    "name": "exa_get_contents",
    "description": "Fetch structured content from a known URL. Use for a specific hotel/tour operator page you already know the address of. Set live=true for price/availability questions, live=false for stable info like amenities or descriptions.",
    "input_schema": {
      "type": "object",
      "properties": {
        "url": { "type": "string" },
        "live": { "type": "boolean", "default": false, "description": "true = force fresh crawl, false = allow cached content up to 24h old" },
        "subpages": { "type": "integer", "default": 0, "description": "number of child pages to crawl for deeper extraction" },
        "subpage_target": {
          "type": "array",
          "items": { "type": "string" },
          "description": "e.g. ['rooms', 'pricing', 'packages']"
        }
      },
      "required": ["url"]
    }
  }
]
```

## 2. Executing the HTTP call (Python)

```python
import os
import requests

EXA_API_KEY = os.environ["EXA_API_KEY"]
EXA_BASE = "https://api.exa.ai"

def exa_search(query: str, num_results: int = 5, category: str | None = None) -> dict:
    payload = {
        "query": query,
        "numResults": num_results,
        "contents": {"text": True, "highlights": True},
    }
    if category:
        payload["category"] = category

    resp = requests.post(
        f"{EXA_BASE}/search",
        headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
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
) -> dict:
    payload = {
        "urls": [url],
        "text": {"maxCharacters": 4000},
        "maxAgeHours": 0 if live else 24,   # 0 = always livecrawl, 24 = allow same-day cache
        "livecrawl": "always" if live else "preferred",
        "livecrawlTimeout": 12000,           # ms — falls back to cache instead of hanging
    }
    if subpages:
        payload["subpages"] = subpages
    if subpage_target:
        payload["subpageTarget"] = subpage_target

    resp = requests.post(
        f"{EXA_BASE}/contents",
        headers={"x-api-key": EXA_API_KEY, "Content-Type": "application/json"},
        json=payload,
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


# Dispatch table used inside your agent loop
TOOL_IMPL = {
    "exa_search": lambda i: exa_search(i["query"], i.get("num_results", 5), i.get("category")),
    "exa_get_contents": lambda i: exa_get_contents(
        i["url"], i.get("live", False), i.get("subpages", 0), i.get("subpage_target")
    ),
}
```

## 3. Wiring it into the Claude agent loop

```python
import anthropic

client = anthropic.Anthropic()

tools = [...]  # the two tool defs from section 1

messages = [{"role": "user", "content": "What's the room price at Hotel Druk in Thimphu right now?"}]

while True:
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )
    messages.append({"role": "assistant", "content": response.content})

    if response.stop_reason != "tool_use":
        break  # final answer produced

    tool_results = []
    for block in response.content:
        if block.type == "tool_use":
            result = TOOL_IMPL[block.name](block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": str(result),
            })
    messages.append({"role": "user", "content": tool_results})
```

## Practical notes for your use case

- **Give the agent both tools, but bias the system prompt toward `exa_get_contents` when a URL is already known** (from your own KB of registered operators). Only fall to `exa_search` for open-ended discovery — this avoids the "small/niche site not indexed" gap from before.
- **Cache Exa's response in your own store keyed by URL + content hash** before returning to the user, so the next identical question doesn't cost another Exa call.
- **Set `live=true` only when the query implies volatility** (price, availability, "today," "right now") — a cheap keyword/intent check before the tool call saves cost and latency on the majority of static questions.
