"""Run the RAG evals: python -m evals.run_evals [--limit N] [--render-only]"""
import argparse
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from app import config
from evals import metrics, report

HERE = Path(__file__).resolve().parent
GOLDEN_PATH = HERE / "golden.json"
RESULTS_DIR = HERE / "results"
# Metrics that judge the answer text, so they mean something else on a refusal.
ANSWER_METRICS = ("faithfulness", "answer_relevancy", "correctness")


def load_golden(limit: int | None = None) -> list[dict]:
    cases = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    if limit is None:
        return cases
    # A smoke run should exercise both kinds of case.
    answerable = [c for c in cases if c["type"] == "answerable"]
    negative = [c for c in cases if c["type"] == "negative"]
    half = limit // 2
    return answerable[: limit - half] + negative[:half]


def _result(status: str, score: float | None = None, reason: str = "", error: str = "") -> dict:
    return {"status": status, "score": score, "reason": reason, "error": error}


def build_scorer() -> Callable[[str, dict, str, list[str]], tuple[float, str]]:
    """Return a function running one DeepEval metric with the Groq judge."""
    from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric,
                                  ContextualRecallMetric, FaithfulnessMetric, GEval)
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    from evals.judge import GroqJudge

    judge = GroqJudge()
    common = {"model": judge, "async_mode": False}
    factories = {
        # Also penalise claims the context does not support, not just contradictions.
        "faithfulness": lambda: FaithfulnessMetric(penalize_ambiguous_claims=True, **common),
        "contextual_precision": lambda: ContextualPrecisionMetric(**common),
        "contextual_recall": lambda: ContextualRecallMetric(**common),
        "answer_relevancy": lambda: AnswerRelevancyMetric(**common),
        "correctness": lambda: GEval(
            name="Correctness",
            evaluation_steps=[
                "Check that the facts in the actual output agree with the expected output.",
                "Penalise facts from the expected output that the question asks for but are missing.",
                "Penalise invented facts. Ignore wording, length and language differences.",
            ],
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT,
                               SingleTurnParams.EXPECTED_OUTPUT],
            **common,
        ),
    }

    def score(name: str, case: dict, answer: str, contexts: list[str]) -> tuple[float, str]:
        metric = factories[name]()
        metric.measure(
            LLMTestCase(input=case["question"], actual_output=answer,
                        expected_output=case["expected_output"], retrieval_context=contexts),
            _show_indicator=False,
        )
        if metric.score is None:
            raise RuntimeError("the metric returned no score")
        return float(metric.score), metric.reason or ""

    return score


def judge_case(case: dict, record: dict, score: Callable) -> dict:
    results = {}
    contexts = [c["text"] for c in record["retrieved"]]
    for name in metrics.JUDGE_METRICS:
        if record["rag_error"]:
            results[name] = _result("error", error="no answer: " + record["rag_error"])
        elif record["refused"] and name in ANSWER_METRICS:
            if name == "faithfulness":
                results[name] = _result("not_applicable", reason="Refused: no claims to check.")
            else:
                results[name] = _result("refused_zero", 0.0, "Refused an answerable question.")
        else:
            try:
                value, reason = score(name, case, record["answer"], contexts)
                results[name] = _result("scored", value, reason)
            except Exception as exc:  # any judge failure is recorded and shown
                results[name] = _result("error", error=f"{type(exc).__name__}: {exc}"[:500])
    return results


def run_case(case: dict, index, score: Callable) -> dict:
    record = {**case, "answer": "", "refused": False, "provider": "", "model": "",
              "latency_s": None, "rag_error": "", "retrieved": [], "ranking": [],
              "retrieval": None, "judge": {}}
    try:
        record["ranking"] = [asdict(c) for c in index.retrieve(case["question"], k=max(metrics.KS))]
        if case["type"] == "answerable":
            record["retrieval"] = metrics.retrieval_scores(
                [c["text"] for c in record["ranking"]], case["relevant"])
        start = time.perf_counter()
        answer = index.answer(case["question"], k=config.TOP_K)
        record["latency_s"] = round(time.perf_counter() - start, 2)
        record.update(answer=answer.answer, refused=answer.refused, provider=answer.provider,
                      model=answer.model, retrieved=[asdict(c) for c in answer.contexts])
    except Exception as exc:  # recorded on the case, counted in "errors"
        record["rag_error"] = f"{type(exc).__name__}: {exc}"[:500]
    if case["type"] == "answerable":
        record["judge"] = judge_case(case, record, score)
    return record


def check_snippets(cases: list[dict], chunks: dict[str, str]) -> None:
    for case in cases:
        for snippet in case.get("relevant", []):
            if not any(snippet.lower() in text.lower() for text in chunks.values()):
                raise ValueError(f"{case['id']}: snippet not found in any chunk: {snippet!r}")


def save(data: dict, out_dir: Path = RESULTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.html").write_text(report.render(data), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the RAG app.")
    parser.add_argument("--limit", type=int, help="smoke run on N cases (half negative)")
    parser.add_argument("--render-only", action="store_true",
                        help="rebuild report.html from results.json")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")

    if args.render_only:
        try:
            data = json.loads((RESULTS_DIR / "results.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Cannot read results.json: {exc}", file=sys.stderr)
            return 2
        (RESULTS_DIR / "report.html").write_text(report.render(data), encoding="utf-8")
        print(f"Report: {RESULTS_DIR / 'report.html'}")
        return 0 if data["summary"]["passed"] else 1

    try:
        from app.rag import get_index

        index = get_index()
        cases = load_golden(args.limit)
        check_snippets(cases, index.chunks)
        score = build_scorer()
    except Exception as exc:
        print(f"Setup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    meta = {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "judge_model": config.JUDGE_MODEL, "top_k": config.TOP_K,
        "embed_model": config.EMBED_MODEL, "chunks": len(index.chunks),
        "limit": args.limit, "total_cases": len(cases), "complete": False,
    }
    records: list[dict] = []
    for number, case in enumerate(cases, start=1):
        record = run_case(case, index, score)
        records.append(record)
        errors = bool(record["rag_error"]) + sum(
            r["status"] == "error" for r in record["judge"].values())
        print(f"[{number}/{len(cases)}] {case['id']} provider={record['provider'] or '-'} "
              f"refused={record['refused']} errors={int(errors)}", flush=True)
        meta["complete"] = number == len(cases)
        summary = metrics.summarize(records)
        save({"meta": meta, "summary": summary, "cases": records})

    for check in summary["checks"]:
        value = "n/a" if check["value"] is None else f"{check['value']:.2f}"
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: "
              f"{value} (needs {check['op']} {check['limit']})")
    print(f"Report: {RESULTS_DIR / 'report.html'}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
