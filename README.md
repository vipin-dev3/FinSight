# FinSight

FinSight is a multi-agent equity research copilot built on a 100% free stack that combines SEC EDGAR retrieval, quantitative analysis, and human-in-the-loop reflection to produce cited equity research reports on a standard laptop.

## LLM gateway
All model calls go through `finsight.llm.LLMClient`:
- Retries transient errors (rate limits, timeouts, 5xx) with exponential backoff and jitter.
- Fails over Groq -> Gemini -> local Ollama, so the system works on free tiers and offline.
- Returns a normalised `LLMResult` (text, provider, tokens, latency, attempts) used later for tracing and cost evals.
