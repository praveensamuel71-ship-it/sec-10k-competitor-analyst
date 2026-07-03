"""Streamlit UI for the SEC 10-K Competitor Analysis Agent.

Run with:  streamlit run app.py
"""

import os

import streamlit as st

from agent import DEFAULT_MODELS, run_agent

st.set_page_config(
    page_title="10-K Competitor Analyst",
    page_icon="📊",
    layout="wide",
)

# label shown in the dropdown -> internal provider id
PROVIDERS = {
    "Google Gemini (free tier)": "gemini",
    "Claude (Anthropic)": "claude",
    "Groq (free tier)": "groq",
    "Ollama (local, no key)": "ollama",
}

# provider id -> (key label, env var, where to get a key)
KEY_INFO = {
    "gemini": ("Google Gemini API key", "GEMINI_API_KEY", "aistudio.google.com"),
    "claude": ("Anthropic API key", "ANTHROPIC_API_KEY", "console.anthropic.com"),
    "groq": ("Groq API key", "GROQ_API_KEY", "console.groq.com"),
    "ollama": (None, None, None),  # local, no key
}


def _env_key(provider: str) -> str | None:
    if provider == "gemini":
        return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    _, env, _ = KEY_INFO[provider]
    return os.environ.get(env) if env else None


st.title("📊 SEC 10-K Competitor Analyst")
st.caption(
    "Type a company. The agent finds its 5 nearest competitors, pulls their "
    "latest 10-K filings from SEC EDGAR, and compares risk factors and "
    "financial statements. Educational use only — not investment advice."
)

with st.sidebar:
    st.header("Settings")
    provider_label = st.selectbox("Model provider", list(PROVIDERS.keys()))
    provider = PROVIDERS[provider_label]
    key_label, _, key_source = KEY_INFO[provider]

    api_key = ""
    if provider == "ollama":
        st.info(
            "Ollama runs the model **on your computer** — no key or cost. "
            "Make sure Ollama is running and you've pulled a tool-capable "
            "model:\n\n`ollama pull llama3.1`"
        )
    else:
        api_key = st.text_input(
            key_label,
            type="password",
            help=f"Get a key at {key_source}. Leave blank if the env var is set.",
        )

    model = st.text_input(
        "Model (optional)",
        placeholder=DEFAULT_MODELS[provider],
        help="Leave blank to use the recommended default shown above.",
    )
    st.markdown(
        "Data source: [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar) "
        "(free, no key needed)."
    )

company = st.text_input(
    "Company name or ticker", placeholder="e.g. NVDA, Starbucks, Delta Air Lines"
)
go = st.button("Analyze", type="primary", disabled=not company)

if go:
    if provider != "ollama" and not api_key and not _env_key(provider):
        st.error(
            f"No {key_label} found. Paste one in the sidebar or set the "
            f"environment variable."
        )
        st.stop()

    status = st.status("Agent is working…", expanded=True)
    report_area = st.empty()
    report_text = ""

    try:
        for event in run_agent(
            company,
            provider=provider,
            api_key=api_key or None,
            model=model or None,
        ):
            if event["type"] == "tool":
                arg = next(iter(event["input"].values()), "")
                status.write(f"🔧 `{event['name']}` → **{arg}**")
            elif event["type"] == "tool_done" and not event["ok"]:
                status.write(f"⚠️ `{event['name']}` hit a snag — agent adapting")
            elif event["type"] == "text":
                report_text += event["text"]
                report_area.markdown(report_text)
            elif event["type"] == "done":
                status.update(
                    label="Analysis complete ✅", state="complete", expanded=False
                )
    except Exception as exc:
        status.update(label="Something went wrong", state="error")
        st.error(f"{type(exc).__name__}: {exc}")
