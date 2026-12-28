"""Settings shared by the app and the evals. Override any of them in .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = Path(os.getenv("DATASET_PATH", ROOT / "dataset.md"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "lfm3:1.7b")
# IBM Granite embedding model from Hugging Face (GGUF), served by Ollama.
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "hf.co/mykor/granite-embedding-97m-multilingual-r2-GGUF:Q8_0"
)
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")

TOP_K = int(os.getenv("TOP_K", "2"))
REFUSAL = "I don't know based on the provided document."
