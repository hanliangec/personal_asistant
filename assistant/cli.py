"""Command line interface: assistant ingest | search | chat | web | eval."""

import argparse
import subprocess
import sys
from pathlib import Path

from . import config, db, evaluate, llm
from .chat import Reply, cited
from .ingest import ingest, summarize
from .search import label, search


def cmd_ingest(conn, args):
    def progress(number, total, path, note):
        print(f"[{number}/{total}] {path.name}" + (f"  ({note})" if note else ""), flush=True)

    try:
        report = ingest(
            conn, args.path, prune=args.prune, progress=progress, read_images=args.images
        )
    except KeyboardInterrupt:
        print("\nStopped. Finished files are saved; run the same command to continue.")
        return
    print("\n".join(summarize(report)))


def cmd_search(conn, args):
    results = search(conn, args.question)
    if not results:
        print("Nothing found.")
    for number, result in enumerate(results, start=1):
        print(f"\n[{number}] {label(result)}\n    {' '.join(result['text'].split())[:300]}")


def cmd_chat(conn, args):
    if not db.count_documents(conn):
        print("No documents yet. Run: assistant ingest <folder>")
        return
    print("Ask a question. /new starts over, /quit exits.")
    conversation_id = None
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question == "/quit":
            return
        if question == "/new":
            conversation_id = None
            print("New conversation.")
            continue
        if not question:
            continue
        try:
            reply = Reply(conn, conversation_id, question)
            answer = ""
            print("\nAssistant: ", end="", flush=True)
            for part in reply:
                answer += part
                print(part, end="", flush=True)
        except KeyboardInterrupt:
            print("\n(stopped, not saved)")
            continue
        print()
        conversation_id = reply.conversation_id
        for number, source in cited(answer, reply.sources):
            print(f"  [{number}] {label(source)}")


def cmd_eval(conn, args):
    evaluate.run(conn, evaluate.load(args.file), answers=args.answers)


def cmd_web(conn, args):
    app = Path(__file__).with_name("app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app)]
    # Streamlit listens on the whole network by default; keep documents private.
    command += ["--server.address=localhost", "--browser.gatherUsageStats=false"]
    command += ["--server.showEmailPrompt=false"]
    try:
        sys.exit(subprocess.call(command))
    except KeyboardInterrupt:
        pass


def build_parser():
    parser = argparse.ArgumentParser(prog="assistant", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("ingest", help="import a file or folder")
    p.add_argument("path")
    p.add_argument("--images", action="store_true", help="also read images in folders and emails")
    p.add_argument("--prune", action="store_true", help="forget files deleted from the folder")
    p.set_defaults(run=cmd_ingest)

    p = commands.add_parser("search", help="show matching passages without the chat model")
    p.add_argument("question")
    p.set_defaults(run=cmd_search)

    p = commands.add_parser("chat", help="chat in the terminal")
    p.set_defaults(run=cmd_chat)

    p = commands.add_parser("web", help="chat in the browser")
    p.set_defaults(run=cmd_web)

    p = commands.add_parser("eval", help="measure search quality on your own questions")
    p.add_argument("file", nargs="?", default=config.EVAL_PATH)
    p.add_argument("--answers", action="store_true", help="also print the chat model's answers")
    p.set_defaults(run=cmd_eval)
    return parser


def main():
    # Windows consoles may not be UTF-8; never crash on an unusual character.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    conn = db.connect()
    try:
        args.run(conn, args)
    except llm.ERRORS as error:
        sys.exit(f"Ollama error: {error}")
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"Error: {error}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
