"""
RAG tools for the Gemma 4 orchestrator.

Each tool is a plain function. Tool definitions use the standard
JSON Schema / OpenAI-style format that Gemma 4's chat template understands.
"""

from dataclasses import dataclass

from models.gemma import GemmaModel
from models.embeddings import EmbeddingModel
from vectorstore.store import VectorStore
from ingestion.pipeline import ingest_file
from agent.prompts import RAG_ANSWER_PROMPT


@dataclass
class RAGContext:
    store: VectorStore | None = None
    gemma: GemmaModel | None = None
    embedder: EmbeddingModel | None = None


# Module-level context — populated at startup by main.py
ctx = RAGContext()


# -- Tool definitions (standard function-calling schema for Gemma 4) --

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": (
                "Search the vector store for document chunks relevant to a query. "
                "Returns ranked results with similarity scores and metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant documents.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (default 5).",
                    },
                    "source_filter": {
                        "type": "string",
                        "description": "Optional: filter results to a specific source file path.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_answer",
            "description": (
                "Generate a grounded answer to a question using the provided "
                "context from retrieved documents."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The user's question to answer.",
                    },
                    "context": {
                        "type": "string",
                        "description": "Retrieved document context to ground the answer in.",
                    },
                },
                "required": ["question", "context"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ingest_document",
            "description": (
                "Ingest a document file into the vector store. "
                "Supports PDF, TXT, and Markdown files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to ingest.",
                    },
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": (
                "List all ingested document sources and total chunk count in the vector store."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_chunk_detail",
            "description": (
                "Retrieve the full text and metadata of a specific chunk by its ID."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "The ID of the chunk to retrieve.",
                    },
                },
                "required": ["chunk_id"],
            },
        },
    },
]


def handle_tool_call(tool_name: str, tool_input: dict) -> str:
    """Dispatch a tool call to the appropriate handler. Returns a string result."""
    if tool_name == "search_documents":
        return _search_documents(**tool_input)
    elif tool_name == "generate_answer":
        return _generate_answer(**tool_input)
    elif tool_name == "ingest_document":
        return _ingest_document(**tool_input)
    elif tool_name == "list_sources":
        return _list_sources()
    elif tool_name == "get_chunk_detail":
        return _get_chunk_detail(**tool_input)
    else:
        return f"Unknown tool: {tool_name}"


def _search_documents(
    query: str, top_k: int = 5, source_filter: str | None = None
) -> str:
    metadata_filter = None
    if source_filter:
        metadata_filter = {"source_file": source_filter}

    results = ctx.store.search(query, top_k=top_k, metadata_filter=metadata_filter)

    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        source = r.chunk.metadata.get("source_file", "unknown")
        page = r.chunk.metadata.get("page_number", "")
        page_str = f" (page {page})" if page else ""
        lines.append(
            f"[{i}] Score: {r.score:.3f} | ID: {r.chunk.chunk_id} | "
            f"Source: {source}{page_str}\n{r.chunk.text[:500]}"
        )

    return "\n\n".join(lines)


def _generate_answer(question: str, context: str) -> str:
    prompt = RAG_ANSWER_PROMPT.format(context=context, question=question)
    return ctx.gemma.generate(prompt)


def _ingest_document(file_path: str) -> str:
    count = ingest_file(file_path, ctx.store)
    return f"Ingested {count} chunks from {file_path}"


def _list_sources() -> str:
    stats = ctx.store.get_stats()
    if stats["total_chunks"] == 0:
        return "No documents ingested yet."

    lines = [f"Total chunks: {stats['total_chunks']}", "Sources:"]
    for source in stats["sources"]:
        lines.append(f"  - {source}")
    return "\n".join(lines)


def _get_chunk_detail(chunk_id: str) -> str:
    chunk = ctx.store.get_chunk(chunk_id)
    if chunk is None:
        return f"Chunk {chunk_id} not found."

    lines = [
        f"Chunk ID: {chunk.chunk_id}",
        f"Metadata: {chunk.metadata}",
        f"Text:\n{chunk.text}",
    ]
    return "\n".join(lines)
