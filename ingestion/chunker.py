from transformers import AutoTokenizer

import config
from vectorstore.schemas import Chunk

_tokenizer = None


def _get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(config.GEMMA_MODEL_ID)
    return _tokenizer


def chunk_text(
    text: str,
    metadata: dict,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    strategy: str = "recursive",
) -> list[Chunk]:
    if strategy == "fixed":
        return _chunk_fixed(text, metadata, chunk_size, chunk_overlap)
    return _chunk_recursive(text, metadata, chunk_size, chunk_overlap)


def _chunk_fixed(
    text: str, metadata: dict, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    tokenizer = _get_tokenizer()
    tokens = tokenizer.encode(text)
    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

        chunk_meta = {**metadata, "chunk_index": len(chunks)}
        chunks.append(Chunk(text=chunk_text, metadata=chunk_meta))

        start += chunk_size - chunk_overlap

    return chunks


def _chunk_recursive(
    text: str, metadata: dict, chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    tokenizer = _get_tokenizer()

    # Split on paragraph boundaries first, then sentences
    separators = ["\n\n", "\n", ". ", " "]
    segments = _split_recursive(text, separators, chunk_size, tokenizer)

    chunks = []
    for i, segment in enumerate(segments):
        chunk_meta = {**metadata, "chunk_index": i}
        chunks.append(Chunk(text=segment.strip(), metadata=chunk_meta))

    return [c for c in chunks if c.text]


def _split_recursive(
    text: str,
    separators: list[str],
    chunk_size: int,
    tokenizer,
) -> list[str]:
    if not text.strip():
        return []

    token_count = len(tokenizer.encode(text))
    if token_count <= chunk_size:
        return [text]

    # Try each separator in order of preference
    for sep in separators:
        parts = text.split(sep)
        if len(parts) <= 1:
            continue

        # Merge parts into chunks that fit within the token limit
        merged = []
        current = ""
        for part in parts:
            candidate = current + sep + part if current else part
            if len(tokenizer.encode(candidate)) <= chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                current = part

        if current:
            merged.append(current)

        # Recursively split any chunks that are still too large
        result = []
        for segment in merged:
            if len(tokenizer.encode(segment)) > chunk_size:
                remaining_seps = separators[separators.index(sep) + 1:]
                if remaining_seps:
                    result.extend(
                        _split_recursive(segment, remaining_seps, chunk_size, tokenizer)
                    )
                else:
                    # Last resort: hard split by tokens
                    result.extend(_chunk_fixed_raw(segment, chunk_size, tokenizer))
            else:
                result.append(segment)

        return result

    # No separator worked — hard split by tokens
    return _chunk_fixed_raw(text, chunk_size, tokenizer)


def _chunk_fixed_raw(text: str, chunk_size: int, tokenizer) -> list[str]:
    tokens = tokenizer.encode(text)
    chunks = []
    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i : i + chunk_size]
        chunks.append(tokenizer.decode(chunk_tokens, skip_special_tokens=True))
    return chunks
