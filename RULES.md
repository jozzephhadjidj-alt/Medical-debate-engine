# Engineering Rules

- Always propose an implementation plan before creating or editing code.
- NEVER parse LLM outputs with regex. All LLM responses MUST use Pydantic v2 structured outputs.
- NEVER use `time.sleep()` for rate limiting. Use `tenacity` exponential backoff with jitter on HTTP 429/503.
- NEVER use `print()` in application code. Use Python's `logging` module.
- Keep UI (`app.py`) strictly decoupled from orchestration (`src/mdt_engine/`).
- All LLM calls must be async (`asyncio`) and concurrent where independent.
- Every milestone must include `pytest` unit tests using mocked LLM responses that run offline.
- Never write patch comments like "Fix 1", "Fix 2", or leave dead/commented-out code.
