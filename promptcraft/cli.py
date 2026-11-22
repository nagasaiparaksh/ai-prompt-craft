"""Command line interface.

    python -m promptcraft.cli optimize "Summarise support tickets for executives"
    python -m promptcraft.cli generate "Write SQL from plain English" --format "SQL only"
    python -m promptcraft.cli evaluate --file my_prompt.txt
    python -m promptcraft.cli serve --port 8000
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import get_settings
from .engine import generate_prompt, optimize
from .evaluator import evaluate
from .llm import LLMError, build_llm
from .schemas import Evaluation, PromptSpec


def _print_eval(ev: Evaluation) -> None:
    print(f"  overall {ev.overall}/10  " + "  ".join(f"{k}={v:g}" for k, v in ev.criteria.items()))
    for s in ev.suggestions:
        print(f"   - [{s.criterion}] {s.advice}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="promptcraft")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "optimize"):
        p = sub.add_parser(name)
        p.add_argument("task")
        p.add_argument("--audience"); p.add_argument("--tone"); p.add_argument("--format", dest="output_format")
        p.add_argument("--constraint", action="append", default=[])
        if name == "optimize":
            p.add_argument("--target", type=float); p.add_argument("--rounds", type=int)
    p = sub.add_parser("evaluate"); p.add_argument("--file", required=True)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("promptcraft.api:app_factory", factory=True, host=args.host, port=args.port)
        return 0

    settings = get_settings()
    llm = build_llm(settings)
    try:
        if args.cmd == "evaluate":
            _print_eval(evaluate(Path(args.file).read_text(encoding="utf-8"), llm))
            return 0
        spec = PromptSpec(task=args.task, audience=args.audience, tone=args.tone,
                          output_format=args.output_format, constraints=args.constraint)
        if args.cmd == "generate":
            prompt = generate_prompt(spec, llm)
            print(prompt + "\n"); _print_eval(evaluate(prompt, llm))
        else:
            history = optimize(spec, llm, args.target or settings.target_score, args.rounds or settings.max_rounds)
            for i, (_, ev) in enumerate(history, 1):
                print(f"Round {i}:"); _print_eval(ev)
            print("\n=== BEST PROMPT ===\n" + history[-1][0])
    except LLMError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
