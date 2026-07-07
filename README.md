# Exa Agent POC

A minimal proof-of-concept: a Gemini agent that can call two Exa HTTP tools
(`exa_search`, `exa_get_contents`) to answer tourism-oriented questions about
hotels / tour operators.

## Layout

```
exa-poc/
├── exa_tools.py    # Exa HTTP wrappers + Gemini function declarations
├── agent.py        # Gemini function-calling loop (google-genai SDK)
├── main.py         # CLI entry point (one-shot + REPL)
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# fill in EXA_API_KEY and GEMINI_API_KEY
```

## Run

One-shot:

```bash
python main.py "What amenities does https://www.hoteldruk.com offer?"
```

Interactive REPL:

```bash
python main.py
```

Show tool calls as they happen:

```bash
python main.py -v "Room price at Hotel Druk in Thimphu right now?"
```

## Notes

- Model defaults to `gemini-2.5-flash`; override with `--model` (e.g. `gemini-2.5-pro`).
- `live=true` is set by the model when the question implies volatility
  (price, availability, "right now"). Static queries use the 24h cache.
- Tool errors are surfaced back to the model as JSON so it can adapt
  instead of crashing the loop.
- `MAX_TURNS = 8` in `agent.py` bounds the tool-use loop.
