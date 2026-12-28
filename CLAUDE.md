# Project rules (for the coding agent)

- Python 3.10+, FastAPI, pydantic v2. Keep code small and typed.
- Put routes in `app/main.py` until it gets big; then split into `app/routers/`.
- Every behaviour change needs a test in `tests/`. Run: `pytest -q`.
- Run the server: `uvicorn app.main:app --reload`.
- Read existing code before changing it. Ask before adding dependencies.
- Never hard-code secrets: use environment variables (`.env`, see `.env.example`).
- Before saying something is done: run the tests and summarise the diff.
