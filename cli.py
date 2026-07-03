"""Command-line interface for the SEC 10-K Competitor Analysis Agent.

Usage:  python cli.py "<company>" [provider] [model]

  provider: gemini (default) | claude | groq | ollama

Examples:
  python cli.py "Nvidia"
  python cli.py DAL groq
  python cli.py Starbucks ollama llama3.1
"""

import sys

from agent import DEFAULT_MODELS, run_agent


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print('Usage: python cli.py "<company>" [provider] [model]')
        print(f"  provider: {' | '.join(DEFAULT_MODELS)}  (default: gemini)")
        sys.exit(1)

    company = args[0]
    provider = args[1].lower() if len(args) > 1 else "gemini"
    model = args[2] if len(args) > 2 else None

    if provider not in DEFAULT_MODELS:
        print(f"Unknown provider '{provider}'. Choose: {', '.join(DEFAULT_MODELS)}")
        sys.exit(1)

    print(
        f"Analyzing {company} and its 5 nearest competitors "
        f"via {provider} ({model or DEFAULT_MODELS[provider]})…\n"
    )

    for event in run_agent(company, provider=provider, model=model):
        if event["type"] == "tool":
            arg = next(iter(event["input"].values()), "")
            print(f"\n  [tool] {event['name']}({arg})", flush=True)
        elif event["type"] == "tool_done" and not event["ok"]:
            print("  [tool] ...errored, agent will adapt", flush=True)
        elif event["type"] == "text":
            print(event["text"], end="", flush=True)
        elif event["type"] == "done":
            print(f"\n\n[done: {event['stop_reason']}]")


if __name__ == "__main__":
    main()
