from __future__ import annotations

import argparse
import sys

from rag_app.pipeline import RAGApp


def _print_answer(app: RAGApp, question: str, top_k: int | None) -> bool:
    try:
        answer = app.ask(question, top_k)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return False
    print(answer.text)
    if answer.citations:
        print("\nSources:")
        for c in answer.citations:
            print(f"  [{c.number}] {c.source} ({c.location}) score={c.score:.3f}")
    print(f"\n({answer.latency_ms:.0f} ms, mode={app.mode})")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag", description="Ask questions about PDF/HTML files.")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Index PDF/HTML files or http(s) URLs")
    ingest.add_argument("items", nargs="+", help="File paths or URLs")

    ask = sub.add_parser("ask", help="Ask a question (interactive if no question is given)")
    ask.add_argument("question", nargs="?")
    ask.add_argument("-k", "--top-k", type=int, default=None)

    sub.add_parser("list", help="List indexed documents")
    remove = sub.add_parser("remove", help="Remove an indexed document by id")
    remove.add_argument("doc_id")
    sub.add_parser("clear", help="Remove all indexed documents")

    args = parser.parse_args(argv)
    app = RAGApp.from_settings()

    if args.command == "ingest":
        status = 0
        for item in args.items:
            try:
                is_url = item.startswith(("http://", "https://"))
                result = app.ingest_url(item) if is_url else app.ingest_file(item)
            except Exception as exc:  # report and continue with remaining items
                print(f"error: {item}: {exc}", file=sys.stderr)
                status = 1
                continue
            state = "already indexed" if result.skipped else f"{result.chunks} chunks"
            print(f"{result.doc_id}  {result.source}  ({state})")
        return status
    if args.command == "ask":
        if args.question:
            return 0 if _print_answer(app, args.question, args.top_k) else 1
        print(f"Mode: {app.mode}. Type a question, or 'exit' to quit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if question.lower() in {"exit", "quit"}:
                return 0
            if question:
                _print_answer(app, question, args.top_k)
    if args.command == "list":
        docs = app.documents()
        if not docs:
            print("No documents indexed.")
        for doc_id, info in docs.items():
            print(f"{doc_id}  {info['source']}  ({info['chunks']} chunks)")
        return 0
    if args.command == "remove":
        if app.remove(args.doc_id):
            print(f"Removed {args.doc_id}")
            return 0
        print(f"No document with id {args.doc_id}", file=sys.stderr)
        return 1
    if args.command == "clear":
        app.clear()
        print("Index cleared.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
