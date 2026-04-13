from typing import List, Optional
import logging

from src.vector_store.store import VectorStore
from src.llm.base import BaseLLM

logger = logging.getLogger(__name__)

# Per-domain bullet points injected into the forecast system prompt.
# Only domains explicitly requested by the user are included.
DOMAIN_BULLETS = {
    "economic":     "- Economic impacts (costs, jobs, GDP effects, fiscal impacts)",
    "environmental":"- Environmental impacts (emissions, land use, species, water quality)",
    "health":       "- Health impacts (public health outcomes, mortality, morbidity)",
    "social":       "- Social impacts (inequality, demographics, community effects)",
}

FORECAST_SYSTEM_PROMPT = """\
You are a policy impact analyst. Using the provided source documents, \
forecast the likely effects of the given policy or legislation. \
Be specific about:
{domain_bullets}
- Timeline (short-term 1-2 years, medium-term 5 years, long-term 10+ years)

Always cite your sources by referencing the document titles and dates provided.
If the evidence is uncertain or limited, say so explicitly."""

LOOKUP_SYSTEM_PROMPT = """\
You are a federal budget and policy data analyst. \
Answer the question using only the provided source documents. \
Be precise — cite specific numbers, years, and document titles. \
Do not forecast or speculate; report exactly what the data shows. \
If the answer is not in the sources, say so explicitly."""


class RAGPipeline:
    """
    Retrieval-Augmented Generation pipeline.

    Modes:
      forecast — for policy questions asking about future or hypothetical impacts.
                 System prompt asks for economic/environmental/health analysis.
      lookup   — for factual questions about historical data (e.g. "what was the
                 deficit in 2022?"). System prompt asks for precise data retrieval.
    """

    def __init__(self, vector_store: VectorStore, llm: Optional[BaseLLM] = None):
        self.store = vector_store
        self.llm = llm

    def retrieve(
        self,
        query: str,
        n_results: int = 8,
        domain_filter: Optional[List[str]] = None,
        doc_type_filter: Optional[str] = None,
    ) -> List[dict]:
        """
        Retrieve relevant chunks. Supports multiple domain values and an
        optional doc_type filter.

        ChromaDB where-clause logic:
          - Single domain:   {"domain": "economic"}
          - Multi domain:    {"$or": [{"domain": "economic"}, {"domain": "environmental"}]}
          - doc_type:        combined with $and if a domain filter is also present
        """
        where = None
        clauses = []

        if domain_filter:
            if len(domain_filter) == 1:
                clauses.append({"domain": domain_filter[0]})
            else:
                clauses.append({"$or": [{"domain": d} for d in domain_filter]})

        if doc_type_filter:
            clauses.append({"doc_type": doc_type_filter})

        if len(clauses) == 1:
            where = clauses[0]
        elif len(clauses) > 1:
            where = {"$and": clauses}

        return self.store.query(query, n_results=n_results, where=where)

    def build_context(self, hits: List[dict]) -> str:
        """Format all retrieved chunks into a numbered context block."""
        parts = []
        for i, hit in enumerate(hits, 1):
            meta = hit["metadata"]
            parts.append(
                f"[{i}] Source: {meta.get('title', 'Unknown')} "
                f"(date: {meta.get('date', 'n/d')})\n"
                f"    URL: {meta.get('source', '')}\n"
                f"    {hit['text']}"
            )
        return "\n\n".join(parts)

    def build_prompt(
        self,
        query: str,
        context: str,
        mode: str = "forecast",
        domain_filter: Optional[List[str]] = None,
    ) -> str:
        if mode == "lookup":
            system = LOOKUP_SYSTEM_PROMPT
            question_label = "QUESTION"
            answer_label = "ANSWER"
        else:
            # Build domain bullet list — default to all domains if none specified
            domains = domain_filter or list(DOMAIN_BULLETS.keys())
            bullets = "\n".join(
                DOMAIN_BULLETS[d] for d in domains if d in DOMAIN_BULLETS
            )
            system = FORECAST_SYSTEM_PROMPT.format(domain_bullets=bullets)
            question_label = "POLICY QUESTION"
            answer_label = "FORECAST"

        return (
            f"{system}\n\n"
            f"--- SOURCE DOCUMENTS ---\n{context}\n\n"
            f"--- {question_label} ---\n{query}\n\n"
            f"--- {answer_label} ---"
        )

    def run(
        self,
        query: str,
        n_results: int = 8,
        domain_filter: Optional[List[str]] = None,
        doc_type_filter: Optional[str] = None,
        mode: str = "forecast",
    ) -> dict:
        """
        Full RAG pass: retrieve → build prompt → (optionally) call LLM.

        Args:
            query:           The question or policy scenario.
            n_results:       Number of chunks to retrieve.
            domain_filter:   List of domains to restrict retrieval
                             (e.g. ["economic", "environmental"]).
            doc_type_filter: Restrict to a specific doc_type
                             (e.g. "budget_actuals", "projection_accuracy").
            mode:            "forecast" for policy impact analysis,
                             "lookup" for factual historical data retrieval.
        """
        hits = self.retrieve(
            query,
            n_results=n_results,
            domain_filter=domain_filter,
            doc_type_filter=doc_type_filter,
        )
        context = self.build_context(hits)
        prompt = self.build_prompt(query, context, mode=mode, domain_filter=domain_filter)

        result = {"prompt": prompt, "sources": hits, "response": None}

        if self.llm:
            result["response"] = self._call_llm(prompt)
        else:
            logger.info("No LLM configured — returning prompt only.")

        return result

    def _call_llm(self, prompt: str) -> str:
        return self.llm.complete(prompt)
