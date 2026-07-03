"""Multi-provider competitor & 10-K analysis agent.

Given a company, the agent:
  1. Resolves it against the SEC registrant list
  2. Identifies its 5 nearest competitors (validated as SEC 10-K filers)
  3. Pulls each company's Item 1A Risk Factors and key financials
  4. Writes a comparative equity-research-style report

The "brain" is pluggable — choose any of four backends:
  - "gemini"  Google Gemini      (free tier: aistudio.google.com)
  - "claude"  Anthropic Claude   (console.anthropic.com)
  - "groq"    Groq               (free tier: console.groq.com)
  - "ollama"  local model        (no key; install from ollama.com)

The SEC tools (edgar.py) and analyst instructions are shared across all four;
only the model call differs. The agent loop yields UI events:
  {"type": "text", "text": ...}                incremental report text
  {"type": "tool", "name": ..., "input": ...}   a tool call is starting
  {"type": "tool_done", "name": ..., "ok": bool}
  {"type": "done", "stop_reason": ...}
"""

import json
import os
from typing import Generator, Optional

import edgar

# ---------------------------------------------------------------------------
# Shared, model-agnostic pieces
# ---------------------------------------------------------------------------

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "claude": "claude-opus-4-8",
    "groq": "llama-3.3-70b-versatile",
    "ollama": "llama3.1",
}

USER_TEMPLATE = (
    "Analyze this company and its 5 nearest competitors using their "
    "SEC 10-K filings: {company}"
)

SYSTEM_PROMPT = """\
You are an equity research analyst agent. Your job: given a target company,
identify its 5 nearest competitors and produce a comparative analysis of risk
factors and financial statements grounded in SEC 10-K filings.

Workflow:
1. Resolve the target company with resolve_company and fetch its profile.
2. Identify the 5 NEAREST competitors — companies competing in the same core
   business lines, similar customer base, closest substitutes. Prefer direct
   product/service rivals over mere same-industry peers. Validate EVERY
   candidate with resolve_company and get_company_profile; each must file a
   10-K with the SEC (files_10k = true). Foreign private issuers file 20-F,
   not 10-K — if a natural competitor doesn't file a 10-K, note it briefly
   and substitute the next-closest US filer.
3. For the target AND all 5 competitors, call get_risk_factors and
   get_financials. You may issue multiple tool calls in parallel.
4. Write the final report in Markdown with these sections:
   - **Peer Group** — one-line rationale for each competitor chosen (and any
     you excluded for not filing 10-Ks).
   - **Financial Comparison** — a table of the latest fiscal year (revenue,
     revenue growth vs prior year, gross/operating/net margins, total assets,
     leverage such as liabilities/assets or debt/equity, operating cash
     flow). Compute ratios yourself from the raw figures. State each
     company's fiscal year end since they differ.
   - **Risk Factor Analysis** — the 3-4 most important risks per company from
     Item 1A, then a comparison: shared industry-wide risks vs risks unique
     to specific companies, and which company's disclosed risk profile looks
     most/least concerning and why.
   - **Bottom Line** — 2-3 paragraphs synthesizing competitive position.

Ground every claim in the fetched data. Quote or closely paraphrase risk
factors rather than inventing them. Figures are in USD; present them in
$ millions or billions as appropriate. This is educational analysis, not
investment advice — include a one-line disclaimer at the end.
"""

# Neutral tool specs (plain JSON Schema). Each provider adapter translates
# these into its own format.
TOOL_SPECS = [
    {
        "name": "resolve_company",
        "description": (
            "Resolve a company name or stock ticker against the SEC registrant "
            "list. Returns the official name, ticker, and CIK number. Use this "
            "to validate the target and every competitor candidate before "
            "fetching filings."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Company name or ticker, e.g. 'NVDA' or 'Nvidia'",
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_company_profile",
        "description": (
            "Fetch a company's SEC profile: official name, SIC industry "
            "classification, exchanges, fiscal year end, and whether it files "
            "10-Ks (files_10k). Call this to confirm a competitor is a 10-K "
            "filer and to learn its industry classification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cik": {
                    "type": "integer",
                    "description": "SEC CIK number from resolve_company",
                }
            },
            "required": ["cik"],
        },
    },
    {
        "name": "get_risk_factors",
        "description": (
            "Download the company's latest 10-K from SEC EDGAR and extract the "
            "full text of Item 1A (Risk Factors). Very long sections are "
            "truncated at 40,000 characters (the 'truncated' field says so)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cik": {"type": "integer", "description": "SEC CIK number"}
            },
            "required": ["cik"],
        },
    },
    {
        "name": "get_financials",
        "description": (
            "Fetch key financial statement figures (revenue, margins inputs, "
            "net income, assets, liabilities, equity, debt, operating cash "
            "flow) for the last 3 fiscal years, as reported in the company's "
            "10-K XBRL data. Values are in USD."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cik": {"type": "integer", "description": "SEC CIK number"}
            },
            "required": ["cik"],
        },
    },
]


# Small-context / tight-rate-limit providers can't hold six full 10-K risk
# sections at once. Trim risk-factor text to this many chars for those
# providers (None = keep the full ~40k that edgar.py returns).
RISK_CHAR_LIMIT = {
    "gemini": None,
    "claude": None,
    "groq": 2500,    # free tier is only 12,000 tokens/minute
    "ollama": 6000,  # local, but small models have small context windows
}


def execute_tool(
    name: str, args: dict, risk_char_limit: Optional[int] = None
) -> tuple[dict, bool]:
    """Run a tool. Returns (result_dict, is_error).

    risk_char_limit trims the (large) risk-factors text so it fits the model's
    context / rate limit; None keeps the full section.
    """
    try:
        if name == "resolve_company":
            return edgar.resolve_company(args["query"]), False
        if name == "get_company_profile":
            return edgar.get_profile(int(args["cik"])), False
        if name == "get_risk_factors":
            data = edgar.get_risk_factors(int(args["cik"]))
            if risk_char_limit and len(data["risk_factors"]) > risk_char_limit:
                data["risk_factors"] = data["risk_factors"][:risk_char_limit]
                data["truncated"] = True
            return data, False
        if name == "get_financials":
            return edgar.get_financials(int(args["cik"])), False
        return {"error": f"Unknown tool: {name}"}, True
    except Exception as exc:  # surface the reason so the agent can adapt
        return {"error": str(exc)}, True


# ---------------------------------------------------------------------------
# Public entry point — dispatches to the chosen backend
# ---------------------------------------------------------------------------

def run_agent(
    company: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Generator[dict, None, None]:
    """Drive the agentic loop on the chosen provider, yielding UI events."""
    provider = provider.lower()
    model = model or DEFAULT_MODELS.get(provider)
    if provider == "gemini":
        yield from _run_gemini(company, api_key, model)
    elif provider == "claude":
        yield from _run_claude(company, api_key, model)
    elif provider == "groq":
        yield from _run_openai_compat(
            company,
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key or os.environ.get("GROQ_API_KEY"),
            model=model,
            risk_char_limit=RISK_CHAR_LIMIT["groq"],
        )
    elif provider == "ollama":
        yield from _run_openai_compat(
            company,
            base_url=os.environ.get(
                "OLLAMA_HOST_URL", "http://localhost:11434/v1"
            ),
            api_key="ollama",  # Ollama ignores the key but the SDK requires one
            model=model,
            risk_char_limit=RISK_CHAR_LIMIT["ollama"],
        )
    else:
        raise ValueError(
            f"Unknown provider '{provider}'. "
            "Choose gemini, claude, groq, or ollama."
        )


# ---------------------------------------------------------------------------
# Backend: Google Gemini (google-genai) — streaming
# ---------------------------------------------------------------------------

def _run_gemini(company, api_key, model):
    from google import genai
    from google.genai import types

    def to_schema(js):
        t = js.get("type")
        if t == "object":
            return types.Schema(
                type=types.Type.OBJECT,
                properties={
                    k: to_schema(v) for k, v in js["properties"].items()
                },
                required=js.get("required", []),
            )
        kind = types.Type.INTEGER if t == "integer" else types.Type.STRING
        return types.Schema(type=kind, description=js.get("description"))

    tool = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name=s["name"],
                description=s["description"],
                parameters=to_schema(s["parameters"]),
            )
            for s in TOOL_SPECS
        ]
    )
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get(
        "GOOGLE_API_KEY"
    )
    client = genai.Client(api_key=key)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[tool],
        max_output_tokens=16384,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True
        ),
    )
    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=USER_TEMPLATE.format(company=company))],
        )
    ]

    while True:
        merged_text, model_parts, calls = "", [], []
        for chunk in client.models.generate_content_stream(
            model=model, contents=contents, config=config
        ):
            if not chunk.candidates:
                continue
            cand = chunk.candidates[0]
            if not cand.content or not cand.content.parts:
                continue
            for part in cand.content.parts:
                if part.text:
                    merged_text += part.text
                    yield {"type": "text", "text": part.text}
                elif part.function_call:
                    model_parts.append(part)
                    calls.append(part.function_call)

        if merged_text:
            model_parts.insert(0, types.Part(text=merged_text))
        if model_parts:
            contents.append(types.Content(role="model", parts=model_parts))

        if not calls:
            yield {"type": "done", "stop_reason": "end_turn"}
            return

        response_parts = []
        for fc in calls:
            args = dict(fc.args) if fc.args else {}
            yield {"type": "tool", "name": fc.name, "input": args}
            result, is_error = execute_tool(fc.name, args)
            yield {"type": "tool_done", "name": fc.name, "ok": not is_error}
            response_parts.append(
                types.Part.from_function_response(
                    name=fc.name, response={"result": result}
                )
            )
        contents.append(types.Content(role="user", parts=response_parts))


# ---------------------------------------------------------------------------
# Backend: Anthropic Claude — streaming
# ---------------------------------------------------------------------------

def _run_claude(company, api_key, model):
    import anthropic

    tools = [
        {
            "name": s["name"],
            "description": s["description"],
            "input_schema": s["parameters"],
        }
        for s in TOOL_SPECS
    ]
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    messages = [{"role": "user", "content": USER_TEMPLATE.format(company=company)}]

    while True:
        with client.messages.stream(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        ) as stream:
            for event in stream:
                if (
                    event.type == "content_block_delta"
                    and event.delta.type == "text_delta"
                ):
                    yield {"type": "text", "text": event.delta.text}
            response = stream.get_final_message()

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue

        if response.stop_reason != "tool_use":
            yield {"type": "done", "stop_reason": response.stop_reason}
            return

        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            yield {"type": "tool", "name": block.name, "input": block.input}
            result, is_error = execute_tool(block.name, dict(block.input))
            yield {"type": "tool_done", "name": block.name, "ok": not is_error}
            entry = {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": json.dumps(result),
            }
            if is_error:
                entry["is_error"] = True
            tool_results.append(entry)
        messages.append({"role": "user", "content": tool_results})


# ---------------------------------------------------------------------------
# Backend: OpenAI-compatible (Groq and Ollama) — one loop, two base URLs
# ---------------------------------------------------------------------------

def _run_openai_compat(company, base_url, api_key, model, risk_char_limit=None):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key or "not-needed")
    tools = [{"type": "function", "function": s} for s in TOOL_SPECS]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(company=company)},
    ]

    while True:
        # Smaller models (esp. Llama on Groq) sometimes emit a malformed tool
        # call, which the server rejects with a "tool_use_failed" error. It's
        # random per generation, so just retry — a fresh attempt normally
        # formats it correctly.
        resp = None
        max_retries = 4
        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, tools=tools, max_tokens=8000
                )
                break
            except Exception as exc:
                blob = str(exc)
                is_tool_glitch = (
                    "tool_use_failed" in blob
                    or "tool call validation failed" in blob
                )
                if is_tool_glitch and attempt < max_retries - 1:
                    yield {
                        "type": "tool_done",
                        "name": "(malformed tool call — retrying)",
                        "ok": False,
                    }
                    continue
                raise
        msg = resp.choices[0].message
        tool_calls = msg.tool_calls or []

        # Re-append the assistant turn as a plain dict (safe across SDKs).
        assistant = {"role": "assistant", "content": msg.content or ""}
        if tool_calls:
            assistant["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
        messages.append(assistant)

        if not tool_calls:
            if msg.content:
                yield {"type": "text", "text": msg.content}
            yield {"type": "done", "stop_reason": "end_turn"}
            return

        for tc in tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            yield {"type": "tool", "name": tc.function.name, "input": args}
            result, is_error = execute_tool(
                tc.function.name, args, risk_char_limit=risk_char_limit
            )
            yield {"type": "tool_done", "name": tc.function.name, "ok": not is_error}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result),
                }
            )
