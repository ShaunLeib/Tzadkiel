from typing import List, Optional
import logging

from src.vector_store.store import VectorStore

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.
    Retrieves relevant chunks from the vector store and builds
    a prompt for an LLM to generate a policy impact forecast.
    """

    SYSTEM_PROMPT = """You are a policy impact analyst. Using the provided source documents,
forecast the likely effects of the given policy or legislation. Be specific about:
- Economic impacts (costs, jobs, GDP effects)
- Environmental impacts (emissions, land use, species, water quality)
- Health impacts (public health outcomes, mortality, morbidity)
- Timeline (short-term 1-2 years, medium-term 5 years, long-term 10+ years)

Always cite your sources by referencing the document titles and dates provided.
If the evidence is uncertain or limited, say so explicitly."""

    def __init__(self, vector_store: VectorStore, llm=None):
        self.store = vector_store
        self.llm = llm  # Optional: inject an LLM client (OpenAI, Anthropic, etc.)

    def retrieve(
        self,
        query: str,
        n_results: int = 8,
        domain_filter: Optional[str] = None,
    ) -> List[dict]:
        """Retrieve relevant chunks for a query."""
        where = {"domain": domain_filter} if domain_filter else None
        return self.store.query(query, n_results=n_results, where=where)

    def build_context(self, hits: List[dict]) -> str:
        """Format retrieved chunks into a numbered context block."""
        parts = []
        for i, hit in enumerate(hits, 1):
            meta = hit["metadata"]
            parts.append(
                f"[{i}] Source: {meta.get('title', 'Unknown')} ({meta.get('date', 'n/d')})\n"
                f"    URL: {meta.get('source', '')}\n"
                f"    {hit['text']}"
            )
        return "\n\n".join(parts)

    def build_prompt(self, query: str, context: str) -> str:
        return (
            f"{self.SYSTEM_PROMPT}\n\n"
            f"--- SOURCE DOCUMENTS ---\n{context}\n\n"
            f"--- POLICY QUESTION ---\n{query}\n\n"
            f"--- FORECAST ---"
        )

    def run(self, query: str, n_results: int = 8, domain_filter: Optional[str] = None) -> dict:
        """
        Full RAG pass: retrieve → build prompt → (optionally) call LLM.
        Returns a dict with the prompt and retrieved sources, plus LLM
        response if an LLM is configured.
        """
        hits = self.retrieve(query, n_results=n_results, domain_filter=domain_filter)
        context = self.build_context(hits)
        prompt = self.build_prompt(query, context)

        result = {"prompt": prompt, "sources": hits, "response": None}

        if self.llm:
            result["response"] = self._call_llm(prompt)
        else:
            logger.info("No LLM configured — returning prompt only. Set OPENAI_API_KEY and pass an LLM client.")

        return result

    def _call_llm(self, prompt: str) -> str:
        """Call the configured LLM. Override or inject for different providers."""
        # Default: OpenAI chat completion
        response = self.llm.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        return response.choices[0].message.content
