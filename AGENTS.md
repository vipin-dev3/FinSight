# FinSight: rules for coding agents

## Hard rules
- Python 3.11+, fully typed (mypy --strict must pass), Google-style docstrings on public APIs.
- 100% free stack only. Do not add paid services or any dependency without asking first.
- Never commit secrets. Secrets come from environment variables via `finsight.config.Settings`.
- Every change ships with tests. All external I/O (LLMs, HTTP, filesystem) must be injectable so tests run offline.
- Keep modules small and single-purpose. No global mutable state.
- Do not modify files outside the task's scope. Do not rewrite existing tests to make them pass.

## Definition of done
`ruff check . && ruff format --check . && mypy && pytest` all pass.

## Architecture
See docs/architecture.md. Code lives in src/finsight/<subpackage>.
