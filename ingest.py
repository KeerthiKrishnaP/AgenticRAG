#!/usr/bin/env python3
"""CLI for ingesting documents into the vector store."""

import sys
from pathlib import Path

from models.embeddings import EmbeddingModel
from vectorstore.store import VectorStore
from ingestion.pipeline import ingest_file, ingest_directory


def main():
    if len(sys.argv) < 2:
        print("Usage: python ingest.py <file_or_directory> [...]")
        sys.exit(1)

    print("Loading embedding model...")
    embedder = EmbeddingModel()
    store = VectorStore(embedder=embedder)
    print("Ready.\n")

    for target in sys.argv[1:]:
        path = Path(target)
        if path.is_file():
            count = ingest_file(str(path), store)
            print(f"  {path}: {count} chunks ingested")
        elif path.is_dir():
            results = ingest_directory(str(path), store)
            for file_path, count in results.items():
                print(f"  {file_path}: {count} chunks ingested")
            print(f"  Total: {sum(results.values())} chunks from {len(results)} files")
        else:
            print(f"  {target}: not found, skipping")

    print("\nDone.")


if __name__ == "__main__":
    main()
