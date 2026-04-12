"""
Main ingestion script. Run this to pull data and load it into the vector store.

Usage:
    python ingest.py --source cbo --limit 20
"""
import argparse
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from src.config import RAW_DATA_DIR, VECTOR_DB_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, CHROMA_COLLECTION
from src.ingestion.cbo import CBOConnector
from src.processing.chunker import DocumentChunker
from src.vector_store.store import VectorStore


CONNECTORS = {
    "cbo": CBOConnector,
}


def main():
    parser = argparse.ArgumentParser(description="Ingest policy documents into the vector store")
    parser.add_argument("--source", choices=list(CONNECTORS.keys()), default="cbo")
    parser.add_argument("--limit", type=int, default=20, help="Max documents to fetch")
    args = parser.parse_args()

    # 1. Fetch
    connector_cls = CONNECTORS[args.source]
    connector = connector_cls(raw_data_dir=RAW_DATA_DIR)
    documents = connector.fetch(limit=args.limit)
    print(f"\nFetched {len(documents)} documents from {args.source.upper()}")

    # 2. Chunk
    chunker = DocumentChunker(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = chunker.chunk(documents)
    print(f"Split into {len(chunks)} chunks")

    # 3. Embed + store
    store = VectorStore(
        db_dir=VECTOR_DB_DIR,
        collection_name=CHROMA_COLLECTION,
        embedding_model=EMBEDDING_MODEL,
    )
    store.add_chunks(chunks)
    print(f"\nDone. Vector store now has {store.collection.count()} total chunks.")


if __name__ == "__main__":
    main()
