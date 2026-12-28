"""Deterministic retrieval, refusal and aggregate metrics."""
from statistics import mean

KS = (1, 2, 3)
JUDGE_METRICS = (
    "faithfulness",
    "contextual_precision",
    "contextual_recall",
    "answer_relevancy",
    "correctness",
)
# name -> (comparison, limit). Fixed up front; not to be tuned to the results.
# precision@2/3 are not gated: with one relevant chunk they cannot exceed 1/k.
THRESHOLDS: dict[str, tuple[str, float]] = {
    "faithfulness": (">=", 0.8),
    "contextual_precision": (">=", 0.7),
    "contextual_recall": (">=", 0.8),
    "answer_relevancy": (">=", 0.7),
    "correctness": (">=", 0.7),
    "recall@2": (">=", 0.8),
    "precision@1": (">=", 0.8),
    "mrr": (">=", 0.8),
    "negative_refusal_rate": (">=", 0.85),
    "false_refusal_rate": ("<=", 0.2),
    "errors": ("<=", 0),
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def retrieval_scores(ranked: list[str], relevant: list[str], ks: tuple[int, ...] = KS) -> dict:
    """Score ranked chunk texts against the snippets that mark relevant chunks."""
    if not relevant:
        raise ValueError("relevant snippets are required")
    snippets = [_norm(s) for s in relevant]
    texts = [_norm(t) for t in ranked]
    hits = [any(s in t for s in snippets) for t in texts]
    recall, precision, hit = {}, {}, {}
    for k in ks:
        found = sum(any(s in t for t in texts[:k]) for s in snippets)
        recall[str(k)] = found / len(snippets)
        precision[str(k)] = sum(hits[:k]) / k
        hit[str(k)] = float(any(hits[:k]))
    first = next((rank for rank, is_hit in enumerate(hits, start=1) if is_hit), None)
    return {"recall": recall, "precision": precision, "hit": hit, "rr": 1 / first if first else 0.0}


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def refusal_scores(cases: list[dict]) -> dict:
    """Refusal is the positive class. Cases without an answer are only counted."""
    done = [c for c in cases if not c.get("rag_error")]
    negative = [c for c in done if c["type"] == "negative"]
    answerable = [c for c in done if c["type"] == "answerable"]
    tp = sum(c["refused"] for c in negative)
    fp = sum(c["refused"] for c in answerable)
    fn = len(negative) - tp
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None and recall is None:
        f1 = None
    else:
        f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "negatives": len(negative),
        "answerable": len(answerable),
        "no_answer_errors": len(cases) - len(done),
        "true_refusals": tp,
        "hallucinations": fn,
        "false_refusals": fp,
        "correct_answers_given": len(answerable) - fp,
        "negative_refusal_rate": recall,
        "false_refusal_rate": _ratio(fp, len(answerable)),
        "refusal_precision": precision,
        "refusal_recall": recall,
        "refusal_f1": f1,
    }


def _mean(values: list[float]) -> float | None:
    return mean(values) if values else None


def judge_summary(cases: list[dict], name: str) -> dict:
    """Mean over scored cases, with every case left out of it counted."""
    results = [c["judge"][name] for c in cases if name in c.get("judge", {})]
    scores = [r["score"] for r in results if r["score"] is not None]
    return {
        "mean": _mean(scores),
        "expected": len(results),
        "scored": len(scores),
        "errors": sum(r["status"] == "error" for r in results),
        "not_applicable": sum(r["status"] == "not_applicable" for r in results),
        "refused_as_zero": sum(r["status"] == "refused_zero" for r in results),
    }


def retrieval_summary(cases: list[dict]) -> dict:
    scored = [c["retrieval"] for c in cases if c.get("retrieval")]
    out: dict = {"cases": len(scored), "mrr": _mean([r["rr"] for r in scored])}
    for key in ("recall", "precision", "hit"):
        out[key] = {str(k): _mean([r[key][str(k)] for r in scored]) for k in KS}
    return out


def _passes(value: float | None, op: str, limit: float) -> bool:
    if value is None:
        return False
    return value >= limit if op == ">=" else value <= limit


def summarize(cases: list[dict]) -> dict:
    judge = {name: judge_summary(cases, name) for name in JUDGE_METRICS}
    retrieval = retrieval_summary(cases)
    refusal = refusal_scores(cases)
    errors = sum(bool(c.get("rag_error")) for c in cases) + sum(j["errors"] for j in judge.values())
    values = {name: judge[name]["mean"] for name in JUDGE_METRICS}
    values |= {
        "recall@2": retrieval["recall"]["2"],
        "precision@1": retrieval["precision"]["1"],
        "mrr": retrieval["mrr"],
        "negative_refusal_rate": refusal["negative_refusal_rate"],
        "false_refusal_rate": refusal["false_refusal_rate"],
        "errors": errors,
    }
    checks = [
        {"name": name, "value": values[name], "op": op, "limit": limit,
         "passed": _passes(values[name], op, limit)}
        for name, (op, limit) in THRESHOLDS.items()
    ]
    providers: dict[str, int] = {}
    for case in cases:
        if case.get("provider"):
            providers[case["provider"]] = providers.get(case["provider"], 0) + 1
    latencies = [c["latency_s"] for c in cases if c.get("latency_s") is not None]
    return {
        "judge": judge,
        "retrieval": retrieval,
        "refusal": refusal,
        "errors": errors,
        "providers": providers,
        "latency_mean_s": _mean(latencies),
        "latency_max_s": max(latencies, default=None),
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }
