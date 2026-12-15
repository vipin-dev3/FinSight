# FinSight

FinSight is a multi-agent equity research copilot built on a 100% free stack that combines SEC EDGAR retrieval, quantitative analysis, and human-in-the-loop reflection to produce cited equity research reports on a standard laptop.

## LLM gateway
All model calls go through `finsight.llm.LLMClient`:
- Retries transient errors (rate limits, timeouts, 5xx) with exponential backoff and jitter.
- Fails over Groq -> Gemini -> local Ollama, so the system works on free tiers and offline.
- Returns a normalised `LLMResult` (text, provider, tokens, latency, attempts) used later for tracing and cost evals.

## Ingestion pipeline
`scripts/ingest.py` downloads recent 10-K filings from SEC EDGAR (polite rate limiting,
retries, disk cache), parses the HTML into clean text, splits it into 10-K Items, chunks
each section on paragraph boundaries (220 words max), embeds chunks with BAAI/bge-small-en-v1.5
and stores them in a local Chroma index. Every chunk carries ticker, fiscal year, section,
accession number and source URL for citations.
