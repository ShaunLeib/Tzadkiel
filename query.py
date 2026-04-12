"""
Query the RAG pipeline. Run after ingest.py has populated the vector store.

Usage:
    python query.py "What are the economic effects of repealing the EPA?"
    python query.py "What did CBO estimate for the Inflation Reduction Act?" --llm
"""
import argparse
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from src.config import VECTOR_DB_DIR, EMBEDDING_MODEL, CHROMA_COLLECTION, OPENAI_API_KEY
from src.vector_store.store import VectorStore
from src.rag.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="Policy question to forecast")
    parser.add_argument("--n", type=int, default=5, help="Number of sources to retrieve")
    parser.add_argument("--domain", help="Filter by domain: economic, environmental, health")
    parser.add_argument("--llm", action="store_true", help="Send prompt to OpenAI GPT-4o")
    args = parser.parse_args()

    store = VectorStore(
        db_dir=VECTOR_DB_DIR,
        collection_name=CHROMA_COLLECTION,
        embedding_model=EMBEDDING_MODEL,
    )

    llm = None
    if args.llm:
        if not OPENAI_API_KEY:
            print("Error: OPENAI_API_KEY not set in .env")
            return
        from openai import OpenAI
        llm = OpenAI(api_key=OPENAI_API_KEY)

    pipeline = RAGPipeline(vector_store=store, llm=llm)
    result = pipeline.run(args.query, n_results=args.n, domain_filter=args.domain)

    print("\n" + "="*60)
    print("RETRIEVED SOURCES")
    print("="*60)
    for i, src in enumerate(result["sources"], 1):
        print(f"\n[{i}] {src['metadata'].get('title')} ({src['metadata'].get('date')})")
        print(f"    Distance: {src['distance']:.4f}")
        print(f"    {src['text'][:200]}...")

    if result["response"]:
        print("\n" + "="*60)
        print("FORECAST")
        print("="*60)
        print(result["response"])
    else:
        print("\n" + "="*60)
        print("PROMPT (pass --llm to get a forecast)")
        print("="*60)
        print(result["prompt"][:1000] + "...")


if __name__ == "__main__":
    main()
