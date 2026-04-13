import hashlib
from pathlib import Path
from typing import List, Optional
import logging

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class VectorStore:
    """ChromaDB-backed vector store with local sentence-transformer embeddings."""

    def __init__(
        self,
        db_dir: Path,
        collection_name: str = "policy_docs",
        embedding_model: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
    ):
        self.embedder = SentenceTransformer(embedding_model)
        self.batch_size = batch_size

        self.client = chromadb.PersistentClient(
            path=str(db_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Vector store ready — collection '{collection_name}' has {self.collection.count()} docs")

    def add_chunks(self, chunks: List[dict]):
        """Embed and store a list of chunk dicts: [{'text': ..., 'metadata': ...}]"""
        if not chunks:
            return

        texts = [c["text"] for c in chunks]
        # ChromaDB rejects None values — replace with empty string
        metadatas = [
            {k: v if v is not None else "" for k, v in c["metadata"].items()}
            for c in chunks
        ]

        # Generate stable, unique IDs from a hash of source + title + chunk_index.
        # Hashing avoids collisions when multiple documents share the same source URL
        # (e.g. all CBO GitHub datasets point to the same repo URL).
        ids = [
            hashlib.md5(
                f"{m.get('source','')}|{m.get('title','')}|{m.get('chunk_index', i)}"
                .encode()
            ).hexdigest()
            for i, m in enumerate(metadatas)
        ]

        logger.info(f"Embedding {len(texts)} chunks...")
        for start in tqdm(range(0, len(texts), self.batch_size), desc="Embedding"):
            batch_texts = texts[start : start + self.batch_size]
            batch_meta = metadatas[start : start + self.batch_size]
            batch_ids = ids[start : start + self.batch_size]

            embeddings = self.embedder.encode(batch_texts, show_progress_bar=False).tolist()

            self.collection.upsert(
                ids=batch_ids,
                documents=batch_texts,
                embeddings=embeddings,
                metadatas=batch_meta,
            )

        logger.info(f"Store now contains {self.collection.count()} total chunks")

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[dict] = None,
    ) -> List[dict]:
        """
        Semantic search. Returns a list of result dicts:
            { "text": str, "metadata": dict, "distance": float }
        """
        embedding = self.embedder.encode(query_text).tolist()
        kwargs = {"query_embeddings": [embedding], "n_results": n_results}
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            hits.append({"text": doc, "metadata": meta, "distance": dist})
        return hits
