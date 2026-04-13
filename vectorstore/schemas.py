import hashlib
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    chunk_id: str = ""

    def __post_init__(self):
        if not self.chunk_id:
            source = self.metadata.get("source_file", "")
            index = self.metadata.get("chunk_index", 0)
            raw = f"{self.text}:{source}:{index}"
            self.chunk_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
