"""Offline and live evaluation of the RAG app."""
import os

# Must be set before anything imports deepeval.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
