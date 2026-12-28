"""Render results as a self-contained HTML page. All dynamic text is escaped."""
from html import escape

from evals.metrics import JUDGE_METRICS, KS

CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1200px;padding:0 16px;color:#1c2430}
h1{margin-bottom:4px}h2{margin-top:32px}.muted{color:#667085}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{border:1px solid #d0d5dd;border-radius:8px;padding:12px 16px;min-width:150px}
.card b{display:block;font-size:24px}
table{border-collapse:collapse;width:100%}
th,td{border:1px solid #d0d5dd;padding:6px 8px;text-align:left;vertical-align:top}
th{background:#f2f4f7}
.pass{color:#067647;font-weight:600}.fail{color:#b42318;font-weight:600}
.banner{padding:10px 14px;border-radius:8px;border:1px solid currentColor;margin:12px 0}
.note{background:#fffaeb;border:1px solid #fedf89;border-radius:8px;padding:10px 14px;margin:8px 0}
.pre{white-space:pre-wrap}
"""


def _e(value: object) -> str:
    return escape(str(value), quote=True)


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _verdict(passed: bool) -> str:
    return f'<span class="{"pass" if passed else "fail"}">{"PASS" if passed else "FAIL"}</span>'


def _table(headers: list[str], rows: list[list[str]]) -> str:
    """Cells are already-safe HTML; headers are escaped here."""
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _cards(summary: dict) -> str:
    judge, retrieval, refusal = summary["judge"], summary["retrieval"], summary["refusal"]
    cards = [
        ("Faithfulness", _num(judge["faithfulness"]["mean"])),
        ("Recall@2", _num(retrieval["recall"]["2"])),
        ("Precision@1", _num(retrieval["precision"]["1"])),
        ("Contextual precision", _num(judge["contextual_precision"]["mean"])),
        ("Contextual recall", _num(judge["contextual_recall"]["mean"])),
        ("Answer relevancy", _num(judge["answer_relevancy"]["mean"])),
        ("Correctness", _num(judge["correctness"]["mean"])),
        ("Negative refusal rate", _num(refusal["negative_refusal_rate"])),
        ("Hallucinations", str(refusal["hallucinations"])),
        ("Errors", str(summary["errors"])),
    ]
    return '<div class="cards">' + "".join(
        f'<div class="card">{_e(label)}<b>{_e(value)}</b></div>' for label, value in cards
    ) + "</div>"


def _judge_cell(result: dict) -> str:
    status = result["status"]
    if status == "error":
        return f'<span class="fail">ERROR</span><br>{_e(result["error"])}'
    label = {"not_applicable": "n/a", "refused_zero": "0.00 (refused)"}.get(
        status, _num(result["score"]))
    return f"<b>{_e(label)}</b><br>{_e(result['reason'])}"


def _case_rows(case: dict) -> list[str]:
    chunks = "<br>".join(
        f"<b>{_e(c['id'])}</b> ({_num(c['score'])}) {_e(c['text'])}" for c in case["retrieved"]
    ) or "none"
    if case["rag_error"]:
        answer = f'<span class="fail">ERROR</span> {_e(case["rag_error"])}'
    else:
        latency = _num(case["latency_s"])
        answer = (f'<span class="pre">{_e(case["answer"])}</span><br><span class="muted">'
                  f"{_e(case['provider'])} / {_e(case['model'])}, {latency}s</span>")
    scores = []
    if case["type"] == "negative":
        if not case["rag_error"]:
            scores.append(_verdict(case["refused"])
                          + (" refused" if case["refused"] else " answered instead of refusing"))
    else:
        if case["retrieval"]:
            r = case["retrieval"]
            scores.append(f"recall@2 {_num(r['recall']['2'])}, precision@2 "
                          f"{_num(r['precision']['2'])}, RR {_num(r['rr'])}")
        scores += [f"<u>{_e(name)}</u>: {_judge_cell(res)}" for name, res in case["judge"].items()]
    question = (f"<b>{_e(case['id'])}</b> <span class='muted'>{_e(case['category'])}</span><br>"
                f"{_e(case['question'])}")
    if case.get("expected_output"):
        question += f"<br><span class='muted'>Expected: {_e(case['expected_output'])}</span>"
    return [question, answer, chunks, "<br>".join(scores)]


def render(data: dict) -> str:
    meta, summary, cases = data["meta"], data["summary"], data["cases"]
    judge, retrieval, refusal = summary["judge"], summary["retrieval"], summary["refusal"]

    notes = [f"The corpus is only {meta['chunks']} chunks, so recall@3 is trivially 1 and "
             "retrieval numbers say little about behaviour on a larger corpus. "
             "precision@k cannot exceed (relevant chunks)/k."]
    if meta.get("limit") is not None:
        notes.append(f"Smoke run (--limit {meta['limit']}): not a full evaluation.")
    if not meta.get("complete"):
        notes.append(f"Incomplete run: {len(cases)} of {meta['total_cases']} cases.")
    if summary["errors"]:
        notes.append(f"{summary['errors']} error(s). Failed scores are not in the means; "
                     "see the scored/expected counts. Any error fails the run.")

    checks = [[_e(c["name"]), _num(c["value"]), _e(f"{c['op']} {c['limit']}"),
               _verdict(c["passed"])] for c in summary["checks"]]
    per_metric = [[_e(name), _num(judge[name]["mean"]),
                   _e(f"{judge[name]['scored']}/{judge[name]['expected']}"),
                   _e(judge[name]["errors"]), _e(judge[name]["not_applicable"]),
                   _e(judge[name]["refused_as_zero"])] for name in JUDGE_METRICS]
    at_k = [[_e(k), _num(retrieval["recall"][str(k)]), _num(retrieval["precision"][str(k)]),
             _num(retrieval["hit"][str(k)])] for k in KS]
    refusal_rows = [[_e(label), _num(refusal[key])] for label, key in (
        ("Refusal rate on negatives (true-negative rate)", "negative_refusal_rate"),
        ("False-refusal rate on answerable", "false_refusal_rate"),
        ("Refusal precision", "refusal_precision"),
        ("Refusal recall", "refusal_recall"),
        ("Refusal F1", "refusal_f1"),
    )]
    refusal_rows += [[_e(label), _e(refusal[key])] for label, key in (
        ("Negatives answered by the system", "negatives"),
        ("Correctly refused", "true_refusals"),
        ("Hallucinations (answered a negative)", "hallucinations"),
        ("Answerable cases answered by the system", "answerable"),
        ("False refusals", "false_refusals"),
        ("Cases with no answer (excluded from the rows above)", "no_answer_errors"),
    )]
    negative_rows = [[
        _e(c["id"]), _e(c["category"]), _e(c["question"]),
        _e(c["rag_error"] or c["answer"]),
        _verdict(c["refused"] and not c["rag_error"]),
    ] for c in cases if c["type"] == "negative"]
    providers = ", ".join(f"{k}: {v}" for k, v in summary["providers"].items()) or "none"

    return "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>RAG eval report</title><style>{CSS}</style></head><body>",
        "<h1>RAG eval report</h1>",
        f'<div class="muted">{_e(meta["started"])} | judge {_e(meta["judge_model"])} | '
        f'top_k {_e(meta["top_k"])} | embeddings {_e(meta["embed_model"])} | '
        f"answers by {_e(providers)} | latency mean {_num(summary['latency_mean_s'])}s, "
        f"max {_num(summary['latency_max_s'])}s</div>",
        f'<div class="banner {"pass" if summary["passed"] else "fail"}">Overall: '
        f'{"PASS" if summary["passed"] else "FAIL"}</div>',
        "".join(f'<div class="note">{_e(n)}</div>' for n in notes),
        _cards(summary),
        "<h2>Thresholds</h2>", _table(["Check", "Value", "Required", "Result"], checks),
        "<h2>Judged metrics (answerable cases)</h2>",
        _table(["Metric", "Mean", "Scored/expected", "Errors", "N/A (refused)",
                "Refused, scored 0"], per_metric),
        f"<h2>Retrieval</h2><p>{_e(retrieval['cases'])} answerable cases, "
        f"MRR {_num(retrieval['mrr'])}.</p>",
        _table(["k", "Recall@k", "Precision@k", "Hit rate@k"], at_k),
        "<h2>Negative answers</h2>", _table(["Measure", "Value"], refusal_rows),
        "<p></p>", _table(["Id", "Category", "Question", "Answer", "Refused"], negative_rows),
        "<h2>Cases</h2>",
        _table(["Question", "Answer", "Retrieved chunks", "Scores and judge reasons"],
               [_case_rows(c) for c in cases]),
        "</body></html>",
    ])
