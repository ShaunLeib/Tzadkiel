from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A document retrieved from a data source."""
    content: str
    source: str                        # URL or file path
    title: str
    date: Optional[str] = None
    domain: Optional[str] = None       # economic, environmental, health, etc.
    policy_area: Optional[str] = None
    doc_type: Optional[str] = None     # cost_estimate, report, regulation, etc.
    metadata: dict = field(default_factory=dict)


class BaseConnector(ABC):
    """Base class for all data source connectors."""

    source_name: str = "base"

    def __init__(self, raw_data_dir: Path):
        self.raw_data_dir = raw_data_dir / self.source_name
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def fetch(self, limit: Optional[int] = None) -> List[Document]:
        """Fetch documents from the source. Returns a list of Document objects."""

    def _log(self, msg: str):
        logger.info(f"[{self.source_name.upper()}] {msg}")
