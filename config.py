from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
CHROMA_PERSIST_DIR = str(BASE_DIR / "data" / "chromadb")

# Gemma 4 (orchestrator + generation — single model does both)
GEMMA_MODEL_ID = "google/gemma-4-E2B-it"

# EmbeddingGemma (embeddings)
EMBEDDING_MODEL_ID = "google/embeddinggemma-300m"

# ChromaDB
CHROMA_COLLECTION_NAME = "documents"

# Chunking
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

# Retrieval
TOP_K = 5
RELEVANCE_THRESHOLD = 0.3
MAX_AGENT_TURNS = 10
