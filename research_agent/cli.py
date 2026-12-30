"""Command line interface: one-shot, interactive, demo and mock modes."""

from __future__ import annotations

import argparse
import sys

from research_agent.agent import ResearchAgent, format_result
from research_agent.memory import ConversationMemory
from research_agent.mock_model import HeuristicMockChatModel
from research_agent.providers import (
    ProviderError,
    build_chat_model,
    load_env_file,
    no_key_message,
    select_provider,
)
from research_agent.tools_registry import make_tools, tool_names

DEMO_QUESTION = "Calculate 18% of 2450 and save a note about the result"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="A LangChain research agent with web search, calculator, notes and memory.",
    )
    parser.add_argument("question", nargs="*", help="Question to ask (one-shot mode)")
    parser.add_argument("--mock", action="store_true", help="Use the mock model, no API key needed")
    parser.add_argument(
        "--provider",
        choices=["google", "groq", "openrouter"],
        help="Force one free provider instead of auto-detecting from the environment",
    )
    parser.add_argument("-i", "--interactive", action="store_true", help="Chat in a loop")
    parser.add_argument("--demo", action="store_true", help="Run the seeded demo question")
    parser.add_argument("--notes", default="notes.txt", help="Notes file path (default notes.txt)")
    parser.add_argument("--session", help="JSON session file to keep conversation memory")
    parser.add_argument("--max-steps", type=int, default=6, help="Maximum model/tool rounds")
    parser.add_argument("--env-file", default=".env", help="Env file to read keys from")
    parser.add_argument("--list-tools", action="store_true", help="Print the tool list and exit")
    return parser


def make_agent(args, environ=None) -> ResearchAgent:
    env = load_env_file(args.env_file, environ=environ)
    if args.mock:
        model = HeuristicMockChatModel()
    else:
        provider = select_provider(env, preferred=args.provider)
        if provider is None:
            raise ProviderError(no_key_message())
        model = build_chat_model(provider, environ=env)
    tools = make_tools(notes_path=args.notes)
    memory = ConversationMemory(args.session)
    return ResearchAgent(model, tools, max_steps=args.max_steps, memory=memory)


def main(argv=None, input_fn=input, output_fn=print, environ=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_tools:
        for name in tool_names(make_tools(notes_path=args.notes)):
            output_fn(name)
        return 0
    try:
        agent = make_agent(args, environ=environ)
    except ProviderError as exc:
        output_fn(str(exc))
        return 2

    if args.demo:
        output_fn(f"Demo question: {DEMO_QUESTION}")
        output_fn(format_result(agent.ask(DEMO_QUESTION)))
        return 0

    question = " ".join(args.question).strip()
    if question and not args.interactive:
        output_fn(format_result(agent.ask(question)))
        return 0

    output_fn("Research agent ready. Type a question, or 'quit' to stop.")
    if question:
        output_fn(format_result(agent.ask(question)))
    while True:
        try:
            line = input_fn("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("")
            return 0
        if line.lower() in ("quit", "exit", "q"):
            return 0
        if not line:
            continue
        output_fn(format_result(agent.ask(line)))


if __name__ == "__main__":
    sys.exit(main())
