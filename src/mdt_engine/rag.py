"""Persistent ChromaDB retrieval and strict citation formatting for medical RAG."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import chromadb

from mdt_engine.config import get_settings
from mdt_engine.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

INGEST_COMMAND = "uv run python scripts/ingest_corpus.py"

EmbeddingCallable = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _ensure_windows_cpp_runtime() -> None:
    """Preload a modern MSVC C++ runtime on Windows if bundled in the active venv.

    ChromaDB's native Rust/HNSW bindings require MSVC >= 14.40 (`msvcp140.dll`)
    for `std::mutex` ABI compatibility; older Windows system redistributables
    otherwise raise an access violation during vector indexing.
    """
    if sys.platform != "win32":
        return

    spec = importlib.util.find_spec("sklearn")
    if spec is None or not spec.submodule_search_locations:
        return

    candidate = Path(next(iter(spec.submodule_search_locations))) / ".libs" / "msvcp140.dll"
    if candidate.is_file():
        try:
            ctypes.WinDLL(str(candidate))
        except OSError:
            logger.debug("Unable to preload bundled MSVC runtime from %s", candidate)


_ensure_windows_cpp_runtime()


class KnowledgeBaseNotFoundError(RuntimeError):
    """Raised when the persistent ChromaDB directory or collection is missing or empty."""

    def __init__(self, message: str | None = None) -> None:
        default_msg = (
            "Medical knowledge base is missing or empty. "
            f"Run `{INGEST_COMMAND}` to build the persistent ChromaDB index."
        )
        super().__init__(message or default_msg)


class LocalSentenceTransformerEmbedder:
    """Lazy-loaded local SentenceTransformer embedder with normalized vectors."""

    _model_cache: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        model_name: str,
        *,
        normalize_embeddings: bool = True,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self.batch_size = batch_size

    def _get_model(self) -> Any:
        if self.model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading local embedding model: %s", self.model_name)
            self._model_cache[self.model_name] = SentenceTransformer(self.model_name)
        return self._model_cache[self.model_name]

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.astype(float).tolist() for vector in vectors]


def _normalize_vectors(raw_vectors: Sequence[Sequence[float]]) -> list[list[float]]:
    """Convert embedding function output into plain Python float lists."""
    return [[float(val) for val in vector] for vector in raw_vectors]


def _distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (0=identical, 2=opposite) to [0.0, 1.0]."""
    similarity = 1.0 - float(distance)
    return round(max(0.0, min(1.0, similarity)), 6)


def _normalize_title(title: str) -> str:
    """Normalize a document title for case- and whitespace-insensitive deduplication."""
    return " ".join(title.lower().split())


def _extract_doc_key(metadata: Mapping[str, Any], source_id: str) -> str:
    """Resolve a stable per-document key so multi-chunk articles deduplicate cleanly."""
    raw_doc_id = str(metadata.get("doc_id") or "").strip()
    if raw_doc_id:
        return raw_doc_id.lower()
    if "#chunk-" in source_id:
        return source_id.split("#chunk-", 1)[0].strip().lower()
    return source_id.strip().lower()


class MedicalRetriever:
    """Persistent ChromaDB retriever with injectable embeddings and fail-fast validation."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedding_function: EmbeddingCallable | None = None,
        embedding_model: str | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir is not None else settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name
        self._embedding_model = embedding_model or settings.embedding_model
        self._embedding_function = embedding_function
        self._client: Any | None = None

    def _get_embedder(self) -> EmbeddingCallable:
        if self._embedding_function is None:
            self._embedding_function = LocalSentenceTransformerEmbedder(self._embedding_model)
        return self._embedding_function

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _open_collection(self) -> Any:
        if (
            not self.persist_dir.exists()
            or not self.persist_dir.is_dir()
            or not any(self.persist_dir.iterdir())
        ):
            raise KnowledgeBaseNotFoundError(
                f"Persistent ChromaDB directory not found or empty at '{self.persist_dir}'. "
                f"Run `{INGEST_COMMAND}` to build the medical knowledge base."
            )

        client = self._get_client()
        try:
            collection = client.get_collection(
                name=self.collection_name,
                embedding_function=None,
            )
        except Exception as exc:
            raise KnowledgeBaseNotFoundError(
                f"ChromaDB collection '{self.collection_name}' not found in '{self.persist_dir}'. "
                f"Run `{INGEST_COMMAND}` to populate the medical knowledge base."
            ) from exc

        if collection.count() == 0:
            raise KnowledgeBaseNotFoundError(
                f"ChromaDB collection '{self.collection_name}' in '{self.persist_dir}' is empty. "
                f"Run `{INGEST_COMMAND}` to index medical literature."
            )

        return collection

    def check_health(self) -> int:
        """Verify the persistent knowledge base is populated and return the indexed chunk count."""
        collection = self._open_collection()
        return int(collection.count())

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Retrieve up to top-k deduplicated medical chunks above `min_score`."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0.0 and 1.0.")

        collection = self._open_collection()
        total_docs = collection.count()

        embedder = self._get_embedder()
        query_embeddings = _normalize_vectors(embedder([cleaned_query]))
        if len(query_embeddings) != 1 or not query_embeddings[0]:
            raise ValueError("Embedding function must return a single non-empty vector for a query.")

        candidate_pool = min(top_k * 3, total_docs)
        chunks: list[RetrievedChunk] = []

        while True:
            results = collection.query(
                query_embeddings=query_embeddings,
                n_results=candidate_pool,
                include=["documents", "metadatas", "distances"],
            )

            ids = (results.get("ids") or [[]])[0]
            documents = (results.get("documents") or [[]])[0]
            metadatas = (results.get("metadatas") or [[]])[0]
            distances = (results.get("distances") or [[]])[0]

            candidates: list[tuple[RetrievedChunk, str, str]] = []
            filtered_by_score = False
            for chunk_id, doc_text, metadata, distance in zip(
                ids, documents, metadatas, distances, strict=True
            ):
                meta = metadata or {}
                source_id = str(
                    meta.get("source_id") or chunk_id or meta.get("doc_id") or "unknown"
                )
                title = str(meta.get("title") or "Untitled Medical Reference")
                source = str(meta.get("source") or "Medical Knowledge Base")
                content = str(doc_text or "").strip()
                if not content:
                    continue

                score = _distance_to_similarity(distance)
                if score < min_score:
                    filtered_by_score = True
                    continue

                chunk = RetrievedChunk(
                    source_id=source_id,
                    title=title,
                    source=source,
                    content=content,
                    score=score,
                )
                candidates.append(
                    (chunk, _extract_doc_key(meta, source_id), _normalize_title(title))
                )

            candidates.sort(key=lambda item: item[0].score, reverse=True)

            chunks = []
            seen_doc_keys: set[str] = set()
            seen_titles: set[str] = set()
            for chunk, doc_key, title_key in candidates:
                if (doc_key and doc_key in seen_doc_keys) or (
                    title_key and title_key in seen_titles
                ):
                    continue
                if doc_key:
                    seen_doc_keys.add(doc_key)
                if title_key:
                    seen_titles.add(title_key)
                chunks.append(chunk)
                if len(chunks) >= top_k:
                    break

            if len(chunks) >= top_k or filtered_by_score or candidate_pool >= total_docs:
                break
            candidate_pool = min(candidate_pool * 3, total_docs)

        logger.debug(
            "Retrieved %d deduplicated chunk(s) from candidate pool of %d in '%s' for query=%r",
            len(chunks),
            candidate_pool,
            self.collection_name,
            cleaned_query[:80],
        )
        return chunks


def retrieve(
    query: str,
    top_k: int = 5,
    *,
    min_score: float = 0.0,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
    embedding_function: EmbeddingCallable | None = None,
    embedding_model: str | None = None,
) -> list[RetrievedChunk]:
    """Retrieve top-k deduplicated clinical chunks from the persistent ChromaDB store."""
    retriever = MedicalRetriever(
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_function=embedding_function,
        embedding_model=embedding_model,
    )
    return retriever.retrieve(query=query, top_k=top_k, min_score=min_score)


def format_context_for_prompt(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered `[Source N]` blocks for strict LLM citations."""
    if not chunks:
        return ""

    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {index}] {chunk.title} "
            f"(Source: {chunk.source} | ID: {chunk.source_id} | Relevance: {chunk.score:.2f})"
        )
        blocks.append(f"{header}\n{chunk.content}")
    return "\n\n".join(blocks)
