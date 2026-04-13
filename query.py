"""
Query the RAG pipeline. Run after ingest.py has populated the vector store.

Usage:
    # Factual lookup — retrieve historical data precisely
    python query.py "What was the federal deficit in 2022?" --mode lookup

    # Forecast — policy impact analysis across all domains
    python query.py "What happens if the EPA is dismantled?" --llm

    # Forecast scoped to specific domains only
    python query.py "What are the effects of cutting Medicaid?" --domain economic health --llm

    # Filter by document type
    python query.py "CBO deficit forecast accuracy" --doc-type projection_accuracy

Available doc types:
    budget_actuals          actual yearly spending/revenue/deficit/debt
    budget_actuals_pct_gdp  actuals as percentage of GDP
    budget_projection       CBO 10-year baseline projections
    baseline_change         what caused CBO baseline shifts (Legislative/Economic/Technical)
    projection_accuracy     how accurate CBO forecasts were vs. reality
    economic_data           GDP and other economic series
"""
import argparse
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from src.config import VECTOR_DB_DIR, EMBEDDING_MODEL, CHROMA_COLLECTION, OPENAI_API_KEY
from src.vector_store.store import VectorStore
from src.rag.pipeline import RAGPipeline
from src.llm.openai_llm import OpenAILLM
from src.llm.anthropic_llm import AnthropicLLM


def main():
    parser = argparse.ArgumentParser(
        description="Query the policy RAG pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("query", help="Question or policy scenario")
    parser.add_argument(
        "--n", type=int, default=5,
        help="Number of sources to retrieve (default: 5)",
    )
    parser.add_argument(
        "--domain", nargs="+",
        choices=["economic", "environmental", "health", "social"],
        metavar="DOMAIN",
        help="Filter retrieval to one or more domains: economic environmental health social",
    )
    parser.add_argument(
        "--doc-type",
        dest="doc_type",
        metavar="DOC_TYPE",
        help=(
            "Filter retrieval to a specific document type. "
            "Options: budget_actuals, budget_actuals_pct_gdp, budget_projection, "
            "baseline_change, projection_accuracy, economic_data"
        ),
    )
    parser.add_argument(
        "--mode",
        choices=["forecast", "lookup"],
        default="forecast",
        help=(
            "forecast (default): policy impact analysis with economic/environmental/health framing. "
            "lookup: factual retrieval of historical data — just report what the sources show."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default="anthropic",
        help="LLM provider to use (default: anthropic)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name override. "
            "Defaults: anthropic=claude-haiku-4-5-20251001, openai=gpt-4o"
        ),
    )
    parser.add_argument(
        "--llm", action="store_true",
        help="Send prompt to the LLM and print the response",
    )
    args = parser.parse_args()

    store = VectorStore(
        db_dir=VECTOR_DB_DIR,
        collection_name=CHROMA_COLLECTION,
        embedding_model=EMBEDDING_MODEL,
    )

    llm = None
    if args.llm:
        if args.provider == "anthropic":
            import os
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                print("Error: ANTHROPIC_API_KEY not set in .env")
                return
            model = args.model or "claude-haiku-4-5-20251001"
            llm = AnthropicLLM(api_key=api_key, model=model)
            print(f"Using Anthropic {model}")
        else:
            if not OPENAI_API_KEY:
                print("Error: OPENAI_API_KEY not set in .env")
                return
            model = args.model or "gpt-4o"
            llm = OpenAILLM(api_key=OPENAI_API_KEY, model=model)
            print(f"Using OpenAI {model}")

    pipeline = RAGPipeline(vector_store=store, llm=llm)
    result = pipeline.run(
        args.query,
        n_results=args.n,
        domain_filter=args.domain,
        doc_type_filter=args.doc_type,
        mode=args.mode,
    )

    print("\n" + "=" * 60)
    print(f"RETRIEVED SOURCES ({len(result['sources'])} results)")
    print("=" * 60)
    for i, src in enumerate(result["sources"], 1):
        meta = src["metadata"]
        print(f"\n[{i}] {meta.get('title')} ({meta.get('date', 'n/d')})")
        print(f"    doc_type: {meta.get('doc_type', '?')}  |  distance: {src['distance']:.4f}")
        print(f"    {src['text'][:200]}...")

    if result["response"]:
        print("\n" + "=" * 60)
        mode_label = "FORECAST" if args.mode == "forecast" else "ANSWER"
        print(mode_label)
        print("=" * 60)
        print(result["response"])
    else:
        print("\n" + "=" * 60)
        print("FULL PROMPT (pass --llm to get a response)")
        print("=" * 60)
        print(result["prompt"])


if __name__ == "__main__":
    main()
