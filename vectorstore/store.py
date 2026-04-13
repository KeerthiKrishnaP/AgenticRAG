import chromadb

import config
from models.embeddings import EmbeddingModel
from vectorstore.schemas import Chunk, SearchResult


class VectorStore:
    def __init__(
        self,
        embedder: EmbeddingModel,
        persist_dir: str = config.CHROMA_PERSIST_DIR,
        collection_name: str = config.CHROMA_COLLECTION_NAME,
    ):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_documents(texts)

        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[c.metadata for c in chunks],
        )
        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = config.TOP_K,
        metadata_filter: dict | None = None,
    ) -> list[SearchResult]:
        query_embedding = self.embedder.embed_query(query)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self.collection.query(**kwargs)

        search_results = []
        for i in range(len(results["ids"][0])):
            chunk = Chunk(
                text=results["documents"][0][i],
                metadata=results["metadatas"][0][i],
                chunk_id=results["ids"][0][i],
            )
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity: 1 - (distance / 2)
            score = 1.0 - (results["distances"][0][i] / 2.0)
            search_results.append(SearchResult(chunk=chunk, score=score))

        return search_results

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        results = self.collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )
        if not results["ids"]:
            return None
        return Chunk(
            text=results["documents"][0],
            metadata=results["metadatas"][0],
            chunk_id=chunk_id,
        )

    def delete_by_source(self, source_file: str) -> None:
        self.collection.delete(where={"source_file": source_file})

    def get_stats(self) -> dict:
        count = self.collection.count()
        # Get unique sources from a sample
        sample = self.collection.get(
            limit=min(count, 100),
            include=["metadatas"],
        )
        sources = set()
        for meta in sample["metadatas"]:
            if "source_file" in meta:
                sources.add(meta["source_file"])

        return {
            "total_chunks": count,
            "sources": sorted(sources),
        }
