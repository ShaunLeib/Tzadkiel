import json
import time
from pathlib import Path
from typing import List, Optional

import requests
from tenacity import retry, stop_after_attempt, wait_exponential
from pypdf import PdfReader
import io

from .base import BaseConnector, Document

CBO_API_BASE = "https://api.cbo.gov/v2"


class CBOConnector(BaseConnector):
    """
    Fetches CBO cost estimates via the CBO public API.
    API docs: https://api.cbo.gov
    """

    source_name = "cbo"

    def __init__(self, raw_data_dir: Path):
        super().__init__(raw_data_dir)
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def _get(self, url: str, params: dict = None) -> dict:
        resp = self.session.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def _list_cost_estimates(self, limit: int = 50) -> list:
        """Return a list of cost estimate metadata from the CBO API."""
        self._log(f"Fetching list of cost estimates (limit={limit})")
        data = self._get(f"{CBO_API_BASE}/costestimates", params={"limit": limit})
        return data.get("costEstimates", [])

    def _fetch_pdf_text(self, pdf_url: str) -> Optional[str]:
        """Download a PDF and extract its text content."""
        try:
            resp = self.session.get(pdf_url, timeout=60)
            resp.raise_for_status()
            reader = PdfReader(io.BytesIO(resp.content))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages).strip()
        except Exception as e:
            self._log(f"Failed to extract PDF text from {pdf_url}: {e}")
            return None

    def _cache_path(self, doc_id: str) -> Path:
        return self.raw_data_dir / f"{doc_id}.json"

    def _save_cache(self, doc_id: str, data: dict):
        with open(self._cache_path(doc_id), "w") as f:
            json.dump(data, f, indent=2)

    def _load_cache(self, doc_id: str) -> Optional[dict]:
        path = self._cache_path(doc_id)
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def fetch(self, limit: Optional[int] = 20) -> List[Document]:
        """
        Fetch CBO cost estimates. Downloads PDF text where available,
        falls back to the summary description.
        """
        estimates = self._list_cost_estimates(limit=limit or 20)
        documents: List[Document] = []

        for est in estimates:
            doc_id = str(est.get("id", est.get("legislationId", "")))
            cached = self._load_cache(doc_id)

            if cached:
                self._log(f"Cache hit: {doc_id}")
                content = cached.get("content", "")
            else:
                self._log(f"Fetching: {est.get('title', doc_id)}")

                # Try to get full PDF text first
                content = None
                for pub in est.get("publications", []):
                    for file in pub.get("files", []):
                        if file.get("type") == "PDF":
                            content = self._fetch_pdf_text(file["url"])
                            break
                    if content:
                        break

                # Fall back to description
                if not content:
                    content = est.get("description") or est.get("summary") or ""

                self._save_cache(doc_id, {**est, "content": content})
                time.sleep(0.5)  # be polite to the API

            if not content:
                continue

            pub_date = est.get("releaseDate") or est.get("publicationDate")

            documents.append(Document(
                content=content,
                source=est.get("url", f"{CBO_API_BASE}/costestimates/{doc_id}"),
                title=est.get("title", f"CBO Cost Estimate {doc_id}"),
                date=pub_date,
                domain="economic",
                doc_type="cost_estimate",
                metadata={
                    "cbo_id": doc_id,
                    "congress": est.get("congress"),
                    "legislation_number": est.get("legislationNumber"),
                    "cost_type": est.get("costEstimateType"),
                },
            ))

        self._log(f"Fetched {len(documents)} documents")
        return documents
