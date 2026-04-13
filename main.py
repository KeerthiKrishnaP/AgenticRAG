#!/usr/bin/env python3
"""Interactive query loop — the main entry point for AgenticRAG."""

from models.embeddings import EmbeddingModel
from models.gemma import GemmaModel
from vectorstore.store import VectorStore
from agent.tools import ctx
from agent.orchestrator import run_agent_loop


def main():
    print("=" * 60)
    print("  AgenticRAG — fully local, powered by Gemma 4")
    print("=" * 60)

    print("\nLoading embedding model...")
    embedder = EmbeddingModel()

    print("Loading Gemma 4 (orchestrator + generation)...")
    gemma = GemmaModel()

    print("Initializing vector store...")
    store = VectorStore(embedder=embedder)

    # Wire up the shared context for agent tools
    ctx.store = store
    ctx.gemma = gemma
    ctx.embedder = embedder

    stats = store.get_stats()
    print(f"\nReady. {stats['total_chunks']} chunks from {len(stats['sources'])} sources.")
    print("Type 'quit' to exit, 'ingest <path>' to add documents.\n")

    conversation_history = None

    while True:
        try:
            user_input = input("Query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Bye.")
            break

        # Handle inline ingestion command
        if user_input.lower().startswith("ingest "):
            path = user_input[7:].strip()
            _handle_ingest(path, store)
            continue

        # Reset conversation on /new
        if user_input.lower() == "/new":
            conversation_history = None
            print("Conversation reset.\n")
            continue

        answer, conversation_history = run_agent_loop(
            gemma, user_input, conversation_history
        )
        print(f"\n{answer}\n")


def _handle_ingest(path: str, store: VectorStore):
    from pathlib import Path
    from ingestion.pipeline import ingest_file, ingest_directory

    p = Path(path)
    if p.is_file():
        count = ingest_file(str(p), store)
        print(f"Ingested {count} chunks from {p}\n")
    elif p.is_dir():
        results = ingest_directory(str(p), store)
        total = sum(results.values())
        print(f"Ingested {total} chunks from {len(results)} files\n")
    else:
        print(f"Not found: {path}\n")


if __name__ == "__main__":
    main()
