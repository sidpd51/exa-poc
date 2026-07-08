# Exa Agent POC

A tiny AI agent that answers questions about hotels and tour operators by
searching the web with **Exa** and reasoning with **Google Gemini**. Replies
are shaped for a **voice frontend** — short, spoken-style, 30–150 words, no
markdown or URLs read aloud.

If you're new to AI agents, read the **What is this?** section first — it
explains every moving piece before we touch code.

---

## What is this?

An **agent** is an LLM in a loop. You give it a question, it thinks, and if it
needs live information from the outside world it calls a **tool** — a plain
HTTP function you wrote — gets the result back, and keeps going until it can
answer the user. That's it. No magic.

This POC has:

- **1 LLM** — Google Gemini (`gemini-2.5-flash`), the "brain."
- **2 tools** — thin wrappers around the Exa Python SDK. Each call combines
  search / fetch **and** page contents (text, highlights, images) in one
  round-trip:
  - `exa_search` — semantic web search when we *don't* know the URL.
  - `exa_get_contents` — fetch a specific URL when we *do* know it.
- **1 loop** — a Python `for` loop that keeps calling Gemini until it stops
  asking for more tool calls.
- **Return shape** — `run_agent()` returns `{"text": str, "images": list[str]}`.
  The text is the spoken reply; the images are collected across every Exa
  call and shown on-screen by the voice frontend.

### What is Exa?

Exa is a search engine designed for AI agents. Instead of returning ten blue
links, it returns clean, structured page content that an LLM can read directly.
Docs: <https://docs.exa.ai>.

### Why do we need tools at all?

The LLM's training data is frozen at some past date. It doesn't know today's
hotel prices. Tools let the model reach out to the live web at runtime and
pull that information in. Think of tools like the API endpoints of a backend
service — the LLM is the client calling them.

---

## What the agent does, end-to-end

You ask: *"What's the room price at hoteldruk.com right now?"*

```
┌────────┐  1. question    ┌────────┐  2. "call exa_get_contents(url, live=true)"
│  You   │ ──────────────▶ │ Gemini │ ───────────────────────────┐
└────────┘                 └────────┘                            │
                                ▲                                ▼
                                │ 4. tool result             ┌───────┐
                                │ (page text)                │  Exa  │
                                └────────────────────────────│  API  │
                                                             └───────┘
                                                              3. HTTP
┌────────┐  6. final answer  ┌────────┐  5. "here's the price + citation"
│  You   │ ◀──────────────── │ Gemini │
└────────┘                   └────────┘
```

Steps 2–5 can repeat. Gemini might make several tool calls before it has
enough info to answer.

---

## Project layout

```
exa-poc/
├── exa_tools.py       # Two Exa SDK wrappers + Gemini schemas
├── agent.py           # The Gemini-in-a-loop that drives tool calls
├── main.py            # CLI: one-shot query OR interactive REPL
├── requirements.txt   # Python dependencies
├── .env.example       # Template — copy to .env and fill in your keys
└── README.md          # This file
```

**Read the files in this order** the first time:

1. `exa_tools.py` — see what a "tool" actually is (a Python function + a JSON schema).
2. `agent.py` — see the loop that calls Gemini and dispatches tool calls.
3. `main.py` — see how a user query enters the system.

---

## Prerequisites

- **Python 3.10 or newer** (`python3 --version` to check).
- Two API keys:
  - **Exa** — sign up at <https://exa.ai> and grab a key.
  - **Gemini** — get one free at <https://aistudio.google.com/apikey>.

Both signups take under a minute.

---

## Setup (first time)

```bash
# 1. clone / cd into the folder
cd exa-poc

# 2. create an isolated Python environment so this project doesn't pollute your global installs
python3 -m venv .venv
source .venv/bin/activate      # on Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. create your local .env file and paste in your keys
cp .env.example .env
# then open .env in an editor and fill in EXA_API_KEY and GEMINI_API_KEY
```

That's it. You're ready to run.

---

## Running the agent

**One-shot** — ask a single question and get an answer:

```bash
python main.py "What amenities does hoteldruk.com list?"
```

**Verbose** — see every tool call the agent makes (useful for learning):

```bash
python main.py -v "Room price at hoteldruk.com right now?"
```

Sample verbose output (voice-shaped, ~40 words + image list):

```
[tool] exa_get_contents({"url": "https://www.hoteldruk.com", "live": true})
Standard rooms at Hotel Druk in Thimphu are listing around forty-five hundred
ngultrum per night today, according to the hotel's own booking page.

[6 image(s) available for the voice frontend to render]
  - https://drukhotels.com/thimphu/wp-content/.../hero.jpg
  - https://drukhotels.com/thimphu/wp-content/.../lobby.jpg
  ...
```

**Interactive REPL** — chat continuously:

```bash
python main.py
```

Type `exit` or press Ctrl-D to quit.

**Different model** — swap Gemini variants:

```bash
python main.py --model gemini-2.5-pro "your question"
```

---

## How the loop works (annotated walkthrough)

The whole agent lives in `agent.py`. Here's the shape, in pseudocode:

```
contents = [user's question]

for turn in range(MAX_TURNS):
    response = gemini.generate_content(contents, tools=[exa_search, exa_get_contents])

    if response has no function_calls:
        return response.text        # ← final answer, we're done

    for each function_call in response:
        result = run_the_python_function(function_call.name, function_call.args)
        append result to contents

    # loop continues; Gemini sees the tool result on the next turn
```

Key ideas:

- **Search + contents are one call.** `exa.search(query, contents={...})` is
  Exa's combined endpoint — it does the semantic search AND returns page
  text, highlights, and image URLs in a single HTTP round-trip. The older
  `search_and_contents` name is deprecated; `search` is the new one.
- **Images ride along with text.** Every Exa call passes
  `extras={"image_links": 5}`. The result carries a hero `image` plus up to
  five gallery URLs, which `agent.py` harvests into the response's
  `images` list. The LLM sees them in the tool result but is told never to
  read URLs aloud — the voice frontend renders them.
- **We never write "if user says price, call exa_get_contents."** Gemini
  decides that from the tool descriptions we wrote in `exa_tools.py`. The
  descriptions are the instructions.
- **`MAX_TURNS = 8`** is a safety cap so a buggy model can't spin forever.
- **`thinking_budget=0`** disables Gemini 2.5's "thinking" tokens for this
  flow. Thinking is great for hard reasoning but wastes the token budget on a
  simple tool-orchestration loop.

---

## Tuning knobs

Everything you'd tweak is at the top of `agent.py`:

| Constant | Default | Meaning |
|---|---|---|
| `DEFAULT_MODEL` | `gemini-2.5-flash` | Fast + cheap. Use `gemini-2.5-pro` for harder reasoning. |
| `MAX_TURNS` | `8` | Max tool-call rounds before the agent gives up. |
| `MAX_OUTPUT_TOKENS` | `300` | Hard cap ≈ 200 spoken words. Raise if you drop the voice constraint. |
| `SYSTEM_PROMPT` | (see file) | Voice-optimized: no markdown, no URL read-aloud, 30–150 word replies, direct answer first. |

Exa-side knobs live in `exa_tools.py`:

- `text.max_characters` — how much page text Exa returns (bigger = more context, more cost).
- `max_age_hours` — cache tolerance. `0` forces a fresh crawl; `24` allows a day-old cached copy.

---

## Troubleshooting

**`EXA_API_KEY is not set` or `GEMINI_API_KEY is not set`**
→ You skipped step 4 of setup, or your `.env` file isn't in the same
directory as `main.py`. Check both.

**`[agent halted: empty response, finish_reason=MAX_TOKENS]`**
→ Gemini ran out of output budget. Raise `MAX_OUTPUT_TOKENS` in `agent.py`.

**`[agent halted: empty response, finish_reason=SAFETY]`**
→ Gemini blocked the response as unsafe. Rephrase the question.

**`requests.exceptions.HTTPError: 401` from Exa**
→ Bad or missing Exa key. Regenerate at <https://dashboard.exa.ai>.

**`[agent halted: max turns reached]`**
→ The model kept calling tools without settling on an answer. Usually means
the tool descriptions weren't clear enough, or the tool kept returning junk.
Run with `-v` to inspect the loop.

---

## Where to go next

Ideas to extend this POC once you're comfortable:

- **Add a caching layer** — hash the (`url`, args) tuple and skip re-calling
  Exa if you've seen it in the last N minutes. Redis is a natural fit.
- **Persist conversations** — right now every run starts fresh. Store
  `contents` in Postgres keyed by session id for multi-turn chats.
- **Add more tools** — a currency converter, a distance calculator, a
  booking API. Each is just another entry in `FUNCTION_DECLARATIONS` +
  `TOOL_IMPL` in `exa_tools.py`.
- **Wrap it in FastAPI** — turn `run_agent()` into an HTTP endpoint and
  you've got a chat backend.
