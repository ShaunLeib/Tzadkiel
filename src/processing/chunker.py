from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from src.ingestion.base import Document


class DocumentChunker:
    """Splits documents into overlapping chunks for embedding."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, documents: List[Document]) -> List[dict]:
        """
        Returns a flat list of chunk dicts ready for embedding:
            { "text": str, "metadata": dict }
        """
        chunks = []
        for doc in documents:
            if not doc.content:
                continue
            parts = self.splitter.split_text(doc.content)
            for i, part in enumerate(parts):
                chunks.append({
                    "text": part,
                    "metadata": {
                        "source": doc.source,
                        "title": doc.title,
                        "date": doc.date,
                        "domain": doc.domain,
                        "doc_type": doc.doc_type,
                        "policy_area": doc.policy_area,
                        "chunk_index": i,
                        **doc.metadata,
                    },
                })
        return chunks
