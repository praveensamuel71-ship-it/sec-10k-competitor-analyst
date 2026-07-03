# 📊 SEC 10-K Competitor Analyst

An AI agent for the intersection of **AI × Finance**: type in a company, and the
agent finds its **5 nearest competitors**, pulls each company's latest **10-K
filing from SEC EDGAR**, and writes a comparative analysis of their **risk
factors (Item 1A)** and **financial statements**.

## How it works

```
 You type a company
        │
        ▼
 ┌─────────────────────────────────────────────┐
 │  Agent (agent.py) — Gemini / Claude /       │
 │  Groq / Ollama  (you pick the backend)      │
 │  loops: think → call tool → read → repeat   │
 └─────────────────────────────────────────────┘
        │ tool calls
        ▼
 ┌─────────────────────────────────────────────┐
 │  SEC EDGAR layer (edgar.py) — free APIs     │
 │  • resolve_company    ticker/name → CIK     │
 │  • get_company_profile  industry, 10-K? ✓   │
 │  • get_risk_factors   Item 1A from 10-K     │
 │  • get_financials     XBRL financial data   │
 └─────────────────────────────────────────────┘
        │
        ▼
 Markdown report: peer group, financial ratio table,
 risk factor comparison, bottom line
```

The competitor selection is done by the model (it knows who competes with
whom), but **every candidate is validated against SEC EDGAR** — it must
actually file a 10-K (foreign companies file 20-F and get substituted).
All risk factors and figures in the report come from the fetched filings,
not from the model's memory.

## Pick your model (4 options)

The SEC data layer is the same for all four — you only choose which AI writes
the analysis. Pick one:

| Provider | Cost | Get a key at | Env var |
|---|---|---|---|
| **Gemini** (default) | Free tier | aistudio.google.com | `GEMINI_API_KEY` |
| **Claude** | Paid | console.anthropic.com | `ANTHROPIC_API_KEY` |
| **Groq** | Free tier | console.groq.com | `GROQ_API_KEY` |
| **Ollama** | Free, local | install from ollama.com | *(none)* |

**Ollama** runs a model on your own computer — no key, no cost, works offline.
After installing it, pull a tool-capable model once: `ollama pull llama3.1`.

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...   # or ANTHROPIC_API_KEY / GROQ_API_KEY, per the table
```

You only need to install the SDK for the provider(s) you use, but installing
all of them (as `requirements.txt` does) is simplest.

No SEC API key is needed — EDGAR is free. The SEC requires requests to
identify themselves; edit `SEC_USER_AGENT` in `edgar.py` (or set the
`SEC_USER_AGENT` env var) to your own name/email if you share this.

## Run it

**Web app (shareable):**

```bash
streamlit run app.py
```

Pick the provider from the **dropdown in the sidebar**, paste a key (or select
Ollama for no key), and analyze. Share it with classmates via
[Streamlit Community Cloud](https://streamlit.io/cloud) — let each user pick
their own provider and paste their own key in the sidebar.

**Command line:** `python cli.py "<company>" [provider] [model]`

```bash
python cli.py "Nvidia"              # gemini (default)
python cli.py DAL groq              # use Groq
python cli.py Starbucks ollama      # use local Ollama
python cli.py NVDA claude           # use Claude
```

**Test the SEC data layer alone (no API key needed):**

```bash
python edgar.py AAPL
```

## Files

| File | What it does |
|---|---|
| `edgar.py` | SEC EDGAR access: company resolution, 10-K download, Item 1A extraction, XBRL financials |
| `agent.py` | The agent: tool definitions, analyst prompt, and 4 pluggable backends (Gemini / Claude / Groq / Ollama) |
| `app.py` | Streamlit web UI with live streaming output |
| `cli.py` | Terminal version |

## Ideas to extend (good for a portfolio)

- Add 10-Q (quarterly) data for more recent numbers
- Compare risk factor **changes year-over-year** (new risks = early warning signal)
- Add a valuation angle: pull market caps and compute P/E, EV/Revenue
- Cache EDGAR responses locally so repeat runs are instant
- Score risk-factor similarity between companies with embeddings

*Educational tool — not investment advice.*
