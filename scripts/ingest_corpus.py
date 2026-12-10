"""Ingest an open-access clinical Q&A dataset into a persistent ChromaDB index.

Downloads parquet-backed clinical records from Hugging Face
(`keivalya/MedQuad-MedicalQnADataset`, no `trust_remote_code`), chunks passages
with citation metadata (`doc_id`, `title`, `source`), embeds locally with
`BAAI/bge-small-en-v1.5`, and persists them into ChromaDB.
"""

from __future__ import annotations

import argparse
import logging
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from mdt_engine.config import configure_logging, get_settings
from mdt_engine.rag import (
    EmbeddingCallable,
    LocalSentenceTransformerEmbedder,
    _normalize_vectors,
)

logger = logging.getLogger(__name__)

DEFAULT_DATASET_NAME = "keivalya/MedQuad-MedicalQnADataset"
PRIORITY_QTYPES = (
    "symptoms",
    "exams and tests",
    "information",
    "causes",
    "treatment",
    "complications",
    "outlook",
)


@dataclass(frozen=True)
class PreparedChunk:
    """Single chunk prepared for vector indexing in ChromaDB."""

    chunk_id: str
    content: str
    metadata: dict[str, str | int]


def _clean_text(text: str) -> str:
    """Normalize irregular spacing while preserving readable sentences."""
    collapsed_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    non_empty = [line for line in collapsed_lines if line]
    return "\n".join(non_empty).strip()


def chunk_text(
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks preferring sentence or word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_length = len(cleaned)

    while start < text_length:
        hard_end = min(start + chunk_size, text_length)
        if hard_end == text_length:
            piece = cleaned[start:hard_end].strip()
            if piece:
                chunks.append(piece)
            break

        window = cleaned[start:hard_end]
        min_split = max(1, chunk_size // 2)

        split_offset = -1
        for sep in ("\n", ". ", "? ", "! ", "; ", " "):
            candidate = window.rfind(sep)
            if candidate >= min_split:
                split_offset = candidate + len(sep)
                break

        end = start + split_offset if split_offset > 0 else hard_end
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        next_start = max(start + 1, end - chunk_overlap)
        start = next_start

    return chunks


def _extract_field(record: Mapping[str, Any], *candidate_keys: str) -> str:
    """Read the first non-empty string value among candidate keys."""
    for key in candidate_keys:
        value = record.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def select_balanced_records(
    records: Iterable[Mapping[str, Any]],
    *,
    limit: int,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Select up to `limit` shuffled clinical records balanced across question types."""
    if limit < 1:
        raise ValueError("limit must be at least 1.")

    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_pairs: set[tuple[str, str]] = set()

    for raw in records:
        question = _clean_text(_extract_field(raw, "Question", "question", "title"))
        answer = _clean_text(_extract_field(raw, "Answer", "answer", "content", "text"))
        if not question or not answer:
            continue

        dedup_key = (question.lower(), answer[:160].lower())
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)

        qtype = _extract_field(raw, "qtype", "category", "focus_area").lower() or "clinical"
        source = _extract_field(raw, "source") or f"MedQuAD ({qtype})"
        doc_id = _extract_field(raw, "doc_id")

        buckets[qtype].append(
            {
                "doc_id": doc_id,
                "title": question,
                "answer": answer,
                "qtype": qtype,
                "source": source,
            }
        )

    ordered_keys = [key for key in PRIORITY_QTYPES if key in buckets]
    ordered_keys.extend(sorted(key for key in buckets if key not in PRIORITY_QTYPES))

    rng = random.Random(seed)
    for key in ordered_keys:
        rng.shuffle(buckets[key])

    selected: list[dict[str, str]] = []
    bucket_indices = {key: 0 for key in ordered_keys}

    while len(selected) < limit and ordered_keys:
        progressed = False
        for key in list(ordered_keys):
            idx = bucket_indices[key]
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                bucket_indices[key] = idx + 1
                progressed = True
                if len(selected) >= limit:
                    break
            else:
                ordered_keys.remove(key)
        if not progressed:
            break

    return selected


def build_chunks_from_records(
    records: Sequence[Mapping[str, str]],
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[PreparedChunk]:
    """Convert normalized clinical records into overlapping chunks with citation metadata."""
    prepared: list[PreparedChunk] = []

    for record_idx, record in enumerate(records, start=1):
        doc_id = record.get("doc_id") or f"medquad-{record_idx:05d}"
        title = record["title"]
        source = record["source"]
        answer = record["answer"]

        text_chunks = chunk_text(answer, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk_idx, body in enumerate(text_chunks):
            chunk_id = f"{doc_id}#chunk-{chunk_idx}"
            content = f"Topic: {title}\n{body}"
            prepared.append(
                PreparedChunk(
                    chunk_id=chunk_id,
                    content=content,
                    metadata={
                        "doc_id": doc_id,
                        "source_id": chunk_id,
                        "title": title,
                        "source": source,
                        "chunk_index": chunk_idx,
                    },
                )
            )

    return prepared


def ingest_records(
    records: Sequence[Mapping[str, Any]],
    *,
    persist_dir: Path | str,
    collection_name: str,
    embedding_function: EmbeddingCallable,
    limit: int | None = None,
    seed: int = 42,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    batch_size: int = 128,
    skip_existing: bool = False,
) -> int:
    """Index clinical records into a persistent ChromaDB collection idempotently.

    Returns the final number of indexed chunks in the collection.
    """
    target_dir = Path(persist_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target_dir))

    existing_names = {col.name for col in client.list_collections()}
    if collection_name in existing_names:
        existing_col = client.get_collection(name=collection_name, embedding_function=None)
        existing_count = existing_col.count()
        if skip_existing and existing_count > 0:
            logger.info(
                "Collection '%s' already contains %d chunks at '%s'; skipping ingestion.",
                collection_name,
                existing_count,
                target_dir,
            )
            return existing_count
        logger.info(
            "Resetting existing ChromaDB collection '%s' (%d old chunks) for clean re-ingestion.",
            collection_name,
            existing_count,
        )
        client.delete_collection(name=collection_name)

    effective_limit = limit if limit is not None else max(1, len(records))
    selected_records = select_balanced_records(records, limit=effective_limit, seed=seed)
    chunks = build_chunks_from_records(
        selected_records,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("No valid clinical chunks were produced from the input records.")

    collection = client.create_collection(
        name=collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )

    logger.info(
        "Indexing %d chunks from %d clinical records into '%s' (collection='%s')...",
        len(chunks),
        len(selected_records),
        target_dir,
        collection_name,
    )

    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        texts = [item.content for item in batch]
        embeddings = _normalize_vectors(embedding_function(texts))
        collection.upsert(
            ids=[item.chunk_id for item in batch],
            documents=texts,
            metadatas=[item.metadata for item in batch],
            embeddings=embeddings,
        )
        logger.info(
            "Indexed batch %d-%d / %d",
            offset + 1,
            min(offset + len(batch), len(chunks)),
            len(chunks),
        )

    final_count = collection.count()
    logger.info(
        "Completed ingestion: %d chunks persisted in '%s' (collection='%s').",
        final_count,
        target_dir,
        collection_name,
    )
    return final_count


def load_hf_corpus(dataset_name: str = DEFAULT_DATASET_NAME) -> Any:
    """Download the parquet-backed Hugging Face medical Q&A dataset."""
    from datasets import load_dataset

    logger.info("Loading Hugging Face dataset '%s' (parquet-backed, split='train')...", dataset_name)
    return load_dataset(dataset_name, split="train")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for corpus ingestion."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Build a persistent ChromaDB medical knowledge base using local embeddings.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_NAME,
        help=f"Hugging Face parquet dataset ID (default: {DEFAULT_DATASET_NAME}).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Maximum number of clinical records to ingest (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified shuffling across the full corpus (default: 42).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=settings.chroma_persist_dir,
        help=f"Persistent ChromaDB directory (default: {settings.chroma_persist_dir}).",
    )
    parser.add_argument(
        "--collection-name",
        default=settings.chroma_collection_name,
        help=f"ChromaDB collection name (default: {settings.chroma_collection_name}).",
    )
    parser.add_argument(
        "--embedding-model",
        default=settings.embedding_model,
        help=f"Local sentence-transformers model (default: {settings.embedding_model}).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=800,
        help="Maximum characters per chunk (default: 800).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=120,
        help="Overlapping characters between adjacent chunks (default: 120).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip ingestion if the target collection already contains chunks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building the persistent ChromaDB medical corpus."""
    configure_logging()
    args = parse_args(argv)

    dataset = load_hf_corpus(args.dataset)
    embedder = LocalSentenceTransformerEmbedder(args.embedding_model)

    ingest_records(
        dataset,
        persist_dir=args.persist_dir,
        collection_name=args.collection_name,
        embedding_function=embedder,
        limit=args.limit,
        seed=args.seed,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        skip_existing=args.skip_existing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
