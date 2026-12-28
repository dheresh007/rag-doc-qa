"""Command-line interface.

    python -m rag_doc_qa demo
    python -m rag_doc_qa index data/sample_docs --save-index index.json
    python -m rag_doc_qa ask "How many remote days do we get?" --index index.json
    python -m rag_doc_qa ask "How many remote days do we get?" --docs data/sample_docs
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .rag import RagPipeline
from .store import VectorStore

DEMO_QUESTIONS = [
    "How many days per week can employees work remotely?",
    "What is the deadline for submitting expense reports?",
    "How does API rate limiting work for the reporting service?",
    "What is the capital of France?",
]


def _default_docs() -> str:
    # data/sample_docs relative to the repo root, wherever the CLI runs from.
    return str(Path(__file__).resolve().parents[2] / "data" / "sample_docs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-doc-qa", description=__doc__)
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="index the sample docs and ask sample questions")
    demo.add_argument("--docs", default=_default_docs())

    index = sub.add_parser("index", help="index documents and optionally save the index")
    index.add_argument("docs", help="file or directory of .txt/.md documents")
    index.add_argument("--save-index", help="write the index to this JSON file")

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    source = ask.add_mutually_exclusive_group()
    source.add_argument("--docs", help="index this file/directory first")
    source.add_argument("--index", help="load a saved index JSON")
    ask.add_argument("--top-k", type=int, default=4)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    pipeline = RagPipeline()
    try:
        if args.command == "demo":
            result = pipeline.index(args.docs)
            print(
                f"Indexed {result.documents} documents into {result.chunks} chunks "
                f"(embedder: {result.embedder_name}).\n"
            )
            for question in DEMO_QUESTIONS:
                print(f"Q: {question}")
                print(pipeline.ask(question).format())
                print()
        elif args.command == "index":
            result = pipeline.index(args.docs)
            note = " (fell back to offline embedder)" if result.fell_back else ""
            print(
                f"Indexed {result.documents} documents into {result.chunks} chunks "
                f"(embedder: {result.embedder_name}){note}."
            )
            if args.save_index:
                pipeline.store.save(args.save_index)
                print(f"Saved index to {args.save_index}.")
        elif args.command == "ask":
            if args.index:
                pipeline.store = VectorStore.load(args.index)
            else:
                pipeline.index(args.docs or _default_docs())
            print(pipeline.ask(args.question, top_k=args.top_k).format())
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
