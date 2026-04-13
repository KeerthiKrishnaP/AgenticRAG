from pathlib import Path

from ingestion.loader import load_file, SUPPORTED_EXTENSIONS
from ingestion.chunker import chunk_text
from vectorstore.store import VectorStore


def ingest_file(file_path: str, store: VectorStore) -> int:
    sections = load_file(file_path)
    all_chunks = []
    for text, metadata in sections:
        chunks = chunk_text(text, metadata)
        all_chunks.extend(chunks)
    return store.add_chunks(all_chunks)


def ingest_directory(dir_path: str, store: VectorStore) -> dict[str, int]:
    results = {}
    path = Path(dir_path)

    for file_path in sorted(path.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            count = ingest_file(str(file_path), store)
            results[str(file_path)] = count

    return results
