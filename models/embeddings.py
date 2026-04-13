from sentence_transformers import SentenceTransformer

import config


class EmbeddingModel:
    def __init__(self, model_id: str = config.EMBEDDING_MODEL_ID):
        self.model = SentenceTransformer(model_id)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, prompt_name="document")
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self.model.encode([text], prompt_name="query")
        return embedding[0].tolist()
