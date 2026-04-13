from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = BASE_DIR / os.getenv("RAW_DATA_DIR", "data/raw")
PROCESSED_DATA_DIR = BASE_DIR / os.getenv("PROCESSED_DATA_DIR", "data/processed")
VECTOR_DB_DIR = BASE_DIR / os.getenv("VECTOR_DB_DIR", "data/vector_db")

for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, VECTOR_DB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Embedding model (local, no API key needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# ChromaDB collection name
CHROMA_COLLECTION = "policy_docs"
