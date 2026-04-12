"""Basic tests for the CBO connector and processing pipeline."""
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile

from src.ingestion.cbo import CBOConnector
from src.ingestion.base import Document
from src.processing.chunker import DocumentChunker


MOCK_ESTIMATE = {
    "id": "12345",
    "title": "H.R. 1234, Test Policy Act of 2024",
    "releaseDate": "2024-01-15",
    "url": "https://www.cbo.gov/publication/12345",
    "description": "CBO estimates that enacting H.R. 1234 would reduce the deficit by $10 billion over 10 years.",
    "congress": "118",
    "legislationNumber": "H.R. 1234",
    "costEstimateType": "Cost Estimate",
    "publications": [],
}


@pytest.fixture
def tmp_connector(tmp_path):
    return CBOConnector(raw_data_dir=tmp_path)


def test_fetch_uses_description_fallback(tmp_connector):
    with patch.object(tmp_connector, "_list_cost_estimates", return_value=[MOCK_ESTIMATE]):
        docs = tmp_connector.fetch(limit=1)

    assert len(docs) == 1
    doc = docs[0]
    assert "deficit" in doc.content
    assert doc.domain == "economic"
    assert doc.doc_type == "cost_estimate"
    assert doc.title == MOCK_ESTIMATE["title"]


def test_fetch_caches_results(tmp_connector):
    with patch.object(tmp_connector, "_list_cost_estimates", return_value=[MOCK_ESTIMATE]):
        docs1 = tmp_connector.fetch(limit=1)

    # Second fetch should use cache (no network call)
    with patch.object(tmp_connector, "_list_cost_estimates", return_value=[MOCK_ESTIMATE]):
        with patch.object(tmp_connector, "_get", side_effect=Exception("should not call API")):
            docs2 = tmp_connector.fetch(limit=1)

    assert docs1[0].content == docs2[0].content


def test_chunker_splits_long_document():
    long_text = "This is a sentence about policy impacts. " * 100
    doc = Document(
        content=long_text,
        source="https://example.com",
        title="Test Doc",
        date="2024-01-01",
        domain="economic",
        doc_type="test",
    )
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
    chunks = chunker.chunk([doc])

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= 250  # some tolerance for splitter
        assert chunk["metadata"]["source"] == "https://example.com"
        assert chunk["metadata"]["domain"] == "economic"


def test_chunker_skips_empty_documents():
    doc = Document(content="", source="x", title="Empty", domain="economic", doc_type="test")
    chunker = DocumentChunker()
    chunks = chunker.chunk([doc])
    assert chunks == []
