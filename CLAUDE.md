# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

This project uses a conda environment named `pred` (Python 3.11).

```bash
# Activate (user's terminal)
conda activate pred

# Run any command inside the environment (Claude Code)
conda run -n pred python query.py "..."

# Install new packages
conda run -n pred pip install <package>
```

Note: `conda run -n pred` conflicts with `--n` flag. Pass script args directly after the script name — conda parses `--n` as `--name`. Use `--n 10` only inside an already-activated shell.

## Setup

```bash
cp .env.example .env
# Add API keys to .env (see API Keys section below)
conda run -n pred pip install -r requirements.txt
```

## API Keys (`.env`)

```
ANTHROPIC_API_KEY=sk-ant-...    # required for --llm (default provider)
OPENAI_API_KEY=sk-...           # required only if using --provider openai
```

Get Anthropic key: console.anthropic.com → API Keys
Get OpenAI key: platform.openai.com → API Keys

## Common Commands

```bash
# Ingest CBO data into vector store
python ingest.py --source cbo              # all data
python ingest.py --source cbo --limit 5   # limit baseline dates (faster for testing)

# Query — no LLM (shows retrieved sources + full prompt)
python query.py "What are the effects of cutting defense spending?"

# Query with LLM (Haiku by default — cheap, ~$0.001/query)
python query.py "What are the effects of cutting defense spending?" --llm

# Lookup mode — factual retrieval, no forecasting framing
python query.py "What was the federal deficit in 2022?" --mode lookup --doc-type budget_actuals

# Multiple domains (only those domains appear in the LLM prompt)
python query.py "Effects of Medicaid cuts" --domain economic health --llm

# Switch model
python query.py "..." --llm --provider anthropic --model claude-sonnet-4-6
python query.py "..." --llm --provider openai --model gpt-4o

# Run tests
pytest tests/ -v
pytest tests/test_cbo.py::test_fetch_uses_description_fallback -v
```

## Architecture

RAG pipeline in two phases:

**Ingestion** (`ingest.py`): Connector → Chunker → VectorStore  
**Query** (`query.py`): VectorStore → RAGPipeline → LLM (optional)

### Key Files

**`src/ingestion/base.py`** — `BaseConnector` abstract class and `Document` dataclass. All connectors subclass this and return `List[Document]`. `Document` fields: `content`, `source`, `title`, `date`, `domain`, `doc_type`, `policy_area`, `metadata` dict. Cache lives at `data/raw/<source_name>/`.

**`src/ingestion/cbo.py`** — Fetches from the `US-CBO/eval-projections` GitHub repo (CSV). The original `api.cbo.gov/v2` API is dead (NXDOMAIN). Data covers: budget baselines (projections), actuals, baseline changes, GDP, and projection accuracy errors — all from 1982 to present. Per-dataset JSON cache at `data/raw/cbo/<name>.json`. Each dataset is converted to rich narrative Documents with embedded definitions (see `COMPONENT_DEFS`, `CATEGORY_DEFS`, `SUBCATEGORY_DEFS`, `CHANGE_CATEGORY_DEFS`). CBO Excel files (10-year projections, long-term projections, etc.) can be added by populating `CBO_EXCEL_DATASETS` at the top of the file with URLs from `https://www.cbo.gov/data/budget-economic-data`.

**`src/processing/chunker.py`** — `DocumentChunker` wraps LangChain `RecursiveCharacterTextSplitter` (1000 chars, 150 overlap). Returns `[{"text": str, "metadata": dict}]`.

**`src/vector_store/store.py`** — ChromaDB with local `all-MiniLM-L6-v2` embeddings (384-dim, no API key). IDs are MD5 hashes of `source|title|chunk_index` — safe for multiple docs sharing the same source URL. `None` metadata values are coerced to `""` before upsert (ChromaDB rejects `None`). Cosine distance: lower = more similar.

**`src/rag/pipeline.py`** — Two modes controlled by `mode` parameter:
- `forecast` — policy impact analysis; system prompt asks for economic/environmental/health effects. Domain bullets are filtered to only the domains requested.
- `lookup` — factual historical data retrieval; system prompt asks for precise data citation, no forecasting.

Multi-domain filtering uses ChromaDB `$or`: `{"$or": [{"domain": "economic"}, {"domain": "health"}]}`. Combined with `doc_type` filter via `$and`.

**`src/llm/`** — LLM abstraction layer:
- `base.py` — `BaseLLM` abstract class with `complete(prompt) -> str`
- `anthropic_llm.py` — Claude via Anthropic SDK. Default model: `claude-haiku-4-5-20251001`
- `openai_llm.py` — GPT via OpenAI SDK. Default model: `gpt-4o`

**`src/agent/`** — Empty. Intended for chain-of-thought, scenario branching, confidence scoring.

### CBO Document Types in Vector Store

| `doc_type` | Description |
|---|---|
| `budget_actuals` | Actual yearly spending/revenue/deficit/debt with full subcategory breakdown |
| `budget_actuals_pct_gdp` | Same actuals expressed as % of GDP |
| `budget_projection` | CBO 10-year baseline projections at each published date |
| `baseline_change` | What caused baseline shifts: Legislative / Economic / Technical |
| `projection_accuracy` | CBO forecast vs. actual, with error in $ and % of GDP |
| `economic_data` | Historical US GDP series |

### Known Limitations

**Semantic search doesn't filter by year.** Querying "deficit in 2022" returns semantically similar deficit docs from all years. Workaround: use `--doc-type budget_actuals` to filter to actuals, then increase `--n` (try 15). A `--year` flag mapping to `fiscal_year` metadata is a planned fix.

**`--n` flag conflicts with `conda run -n`.** When invoking via `conda run -n pred`, use `-n pred` before the script and pass the n-results arg as part of the python command only from an activated environment.

### Adding a New Data Source Connector

1. Subclass `BaseConnector` in `src/ingestion/<source>.py`
2. Set `source_name = "<source>"` (determines cache subdirectory)
3. Implement `fetch(limit) -> List[Document]` — set `domain` and `doc_type` on each Document
4. Register in `ingest.py` `CONNECTORS` dict
5. Add tests following the mock pattern in `tests/test_cbo.py`

## Planned Roadmap

Full 7-milestone roadmap: `/home/shaunleib/.claude/plans/crispy-giggling-scroll.md`

Current status — completed so far:
- ✅ CBO connector (rewritten from dead API to GitHub CSV source)
- ✅ ChromaDB vector store with local embeddings
- ✅ RAG pipeline with `forecast` / `lookup` modes
- ✅ Multi-domain and doc-type filtering
- ✅ LLM abstraction layer (`src/llm/`) — Anthropic + OpenAI
- ✅ `conda` environment `pred` (Python 3.11)

Next priority (proof-of-concept forecasting):
- Add more data — run `ingest.py` without `--limit` for full CBO corpus (~300+ docs)
- Add EPA connector (regulations.gov API key needed)
- Chain-of-thought agent (`src/agent/cot_agent.py`)
- Confidence scoring

Remaining milestones in order: M1 (more connectors) → M2 (corpus build) → M3 (CoT agent) → M4 (fine-tuning) → M5 (confidence) → M6 (scenario branching) → M7 (knowledge graph)
