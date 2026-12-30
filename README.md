# Research Agent (LangChain)

A research assistant agent built with [LangChain](https://www.langchain.com/)
(`langchain-core`). The model decides which tools to call, the tools run,
their results go back to the model, and the loop repeats until the model
answers or a step limit is hit. It runs with **no API key at all** using a
built-in mock model, and with a real model through free-tier provider keys.

Built as part of a 30-day portfolio challenge, Nov–Dec 2026.

## Tools the agent can call

| Tool | What it does |
| --- | --- |
| `web_search` | Keyless web search (DuckDuckGo HTML endpoint), returns titles, URLs and snippets |
| `fetch_url` | Fetches one http/https page and returns readable text (timeout + size cap) |
| `calculator` | Safe arithmetic via the `ast` module — no `eval`, code is rejected |
| `text_statistics` | Word/sentence/character counts and reading time |
| `summarise_text` | Extractive summary down to a few key sentences |
| `current_datetime` | Current date/time, optional IANA timezone |
| `save_note` | Saves a note to a local notes file |
| `read_notes` | Reads back recent notes |
| `search_notes` | Searches saved notes by keyword |

Answers list the tools used, and when search or fetch results contain URLs
they are listed again as numbered sources under the answer.

## Quick start (mock model, no key)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m research_agent --mock --demo
python -m research_agent --mock "Calculate 18% of 2450 and save a note about the result"
python -m research_agent --mock --interactive
python -m research_agent --list-tools
```

The mock model routes questions to tools with simple heuristics (maths to
the calculator, research questions to web search, "save a note: ..." to the
notes file, and so on) and writes its final answer from the tool result.
Conversation memory works across turns in a session, and `--session
session.json` keeps it between runs:

```bash
python -m research_agent --mock --session session.json --interactive
```

## Using a real model with a free API key

Copy `.env.example` to `.env` and fill in **one** free key, or export the
variable in your shell. Keys are read from the environment only and are
never committed.

| Provider | Variable | Free key signup | Install |
| --- | --- | --- | --- |
| Google Gemini | `GOOGLE_API_KEY` | https://aistudio.google.com/apikey | `pip install langchain-google-genai` |
| Groq | `GROQ_API_KEY` | https://console.groq.com/keys | `pip install langchain-groq` |
| OpenRouter | `OPENROUTER_API_KEY` | https://openrouter.ai/keys | `pip install langchain-openai` |

```bash
pip install langchain-google-genai
export GOOGLE_API_KEY="your-free-key"
python -m research_agent "Research the history of the printing press and cite sources"
python -m research_agent --provider groq --interactive
```

If several keys are set, the first in the order Google, Groq, OpenRouter
wins unless `--provider` is given. Model names can be overridden with
`GOOGLE_MODEL`, `GROQ_MODEL` or `OPENROUTER_MODEL` (free model catalogues
change, so check your provider if a default stops working).

## How it works

```
question ──► ResearchAgent.ask()
               │  messages: system + history + question
               ▼
             chat model (mock, Gemini, Groq or OpenRouter)
               │  tool calls?
               ├── yes ──► run tools ──► ToolMessage results ──► back to model
               └── no ───► final answer (+ tools used, + sources)
```

- `research_agent/agent.py` — the loop, max-steps guard, source extraction
- `research_agent/mock_model.py` — scripted model for tests, heuristic model for the CLI
- `research_agent/tools_registry.py` — builds the tool list (`@tool` + `StructuredTool`)
- `research_agent/web_tools.py` — keyless search and capped page fetching
- `research_agent/calculator.py` — AST-based safe calculator
- `research_agent/notes.py`, `text_tools.py` — notes file, text stats, summarising, date
- `research_agent/memory.py` — in-session history plus optional JSON session file
- `research_agent/providers.py` — free-provider selection from environment keys
- `research_agent/cli.py` — one-shot, interactive, demo and mock modes

## Tests

```bash
pip install pytest
python -m pytest -q
```

The suite runs fully offline: web tools are tested with mocked HTTP, the
agent loop with scripted and heuristic mock models, and provider selection
with plain dictionaries. No API key is needed.

## Honest limits

- The mock model proves tool calls, state handling and flow. It does **not**
  prove real model answer quality — live testing needs a free API key.
- Web search depends on DuckDuckGo's HTML endpoint staying reachable and
  keeping its current markup; failures are reported plainly, not hidden.
- The summariser is extractive (sentence scoring), not a language model.
- Session memory stores plain human/assistant turns only, not tool calls.
- Notes are a single local text file; there is no database or user accounts.
