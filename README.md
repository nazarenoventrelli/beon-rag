# ai-live-coding-starter

A small RAG service that answers questions about [dataset.md](dataset.md). See [specification.md](specification.md).

- **LLM:** Ollama `lfm3:1.7b` (local), with Groq as failover
- **Vector store:** ChromaDB, in memory
- **Embeddings:** IBM Granite (from Hugging Face, served by Ollama)
- **API:** FastAPI
- **Evals:** DeepEval with an HTML report

## Setup

    py -3 -m venv .venv && .venv\Scripts\activate
    pip install -r requirements.txt
    ollama pull lfm3:1.7b
    ollama pull hf.co/mykor/granite-embedding-97m-multilingual-r2-GGUF:Q8_0
    copy .env.example .env      # then set GROQ_API_KEY

## Run

    pytest -q
    uvicorn app.main:app --reload

- `POST /ask` with `{"question": "What services does BEON.tech offer?"}` returns the answer, the retrieved chunks and the provider used
- `GET /health`
- `POST /echo`

## Evals

    python -m evals.run_evals              # full run, needs Ollama and GROQ_API_KEY
    python -m evals.run_evals --limit 4    # quick smoke run

The report is written to `evals/results/report.html`. The judge runs on Groq.
