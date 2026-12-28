import json

import httpx
import pytest
from pydantic import BaseModel

from app import config
from evals import judge, metrics, report, run_evals


def _case(kind: str, refused: bool = False, rag_error: str = "") -> dict:
    return {"type": kind, "refused": refused, "rag_error": rag_error}


def test_retrieval_scores():
    scores = metrics.retrieval_scores(["x", "the Alpha  one", "beta"], ["alpha one", "beta"])
    assert scores["recall"] == {"1": 0.0, "2": 0.5, "3": 1.0}
    assert scores["precision"] == {"1": 0.0, "2": 0.5, "3": pytest.approx(2 / 3)}
    assert scores["hit"] == {"1": 0.0, "2": 1.0, "3": 1.0}
    assert scores["rr"] == 0.5
    assert metrics.retrieval_scores(["x"], ["alpha"])["rr"] == 0.0


def test_refusal_scores():
    cases = [_case("negative", True), _case("negative", True), _case("negative"),
             _case("answerable", True), _case("answerable"), _case("negative", rag_error="boom")]
    scores = metrics.refusal_scores(cases)
    assert scores["hallucinations"] == 1
    assert scores["no_answer_errors"] == 1
    assert scores["negative_refusal_rate"] == pytest.approx(2 / 3)
    assert scores["false_refusal_rate"] == 0.5
    assert scores["refusal_precision"] == pytest.approx(2 / 3)
    assert scores["refusal_f1"] == pytest.approx(2 / 3)


def test_refusal_scores_without_cases_is_undefined():
    scores = metrics.refusal_scores([])
    assert scores["negative_refusal_rate"] is None and scores["refusal_f1"] is None


def test_golden_snippets_come_from_the_dataset():
    cases = run_evals.load_golden()
    dataset = config.DATASET_PATH.read_text(encoding="utf-8")
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        if case["type"] == "answerable":
            assert case["relevant"] and all(s in dataset for s in case["relevant"])
    assert [c["type"] for c in run_evals.load_golden(2)] == ["answerable", "negative"]


def _record(score) -> dict:
    case = {"id": "a1", "type": "answerable", "category": "<c>", "question": "<script>q</script>",
            "expected_output": "e", "relevant": ["r"]}
    record = {**case, "answer": "<img src=x>", "refused": False, "provider": "ollama",
              "model": "m", "latency_s": 1.0, "rag_error": "", "retrieval": None,
              "retrieved": [{"id": "c1", "text": "<b>chunk</b>", "score": 0.5}]}
    record["judge"] = run_evals.judge_case(case, record, score)
    return record


def test_judge_failure_is_an_error_not_a_pass():
    def score(name, *_):
        if name == "faithfulness":
            raise judge.JudgeError("<quota>")
        return 1.0, "<reason>"

    record = _record(score)
    summary = metrics.summarize([record])
    assert summary["judge"]["faithfulness"] == {
        "mean": None, "expected": 1, "scored": 0, "errors": 1,
        "not_applicable": 0, "refused_as_zero": 0}
    assert summary["errors"] == 1 and not summary["passed"]

    meta = {"started": "now", "judge_model": "<j>", "top_k": 2, "embed_model": "e",
            "chunks": 3, "limit": 1, "total_cases": 1, "complete": True}
    page = report.render(json.loads(json.dumps(
        {"meta": meta, "summary": summary, "cases": [record]})))
    for raw in ("<script>", "<img", "<b>chunk", "<reason>", "<quota>", "<j>", "<c>"):
        assert raw not in page
    assert "&lt;script&gt;" in page and "ERROR" in page
    assert "recall@3 is trivially 1" in page


def test_refused_answerable_case_is_scored_without_the_judge():
    case = {"question": "q"}
    record = {"rag_error": "", "refused": True, "answer": "no", "retrieved": []}
    results = run_evals.judge_case(case, record, lambda *_: (1.0, ""))
    assert results["faithfulness"]["status"] == "not_applicable"
    assert results["correctness"] == {"status": "refused_zero", "score": 0.0,
                                      "reason": "Refused an answerable question.", "error": ""}
    assert results["contextual_recall"]["status"] == "scored"


class Answer(BaseModel):
    value: int


def test_judge_honours_retry_after_and_validates(monkeypatch):
    replies = [
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"value": "x"}'}}]}),
        httpx.Response(200, json={"choices": [{"message": {"content": '{"value": 7}'}}]}),
    ]
    waits: list[float] = []
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(judge.httpx, "post", lambda *a, **k: replies.pop(0))
    result = judge.GroqJudge(sleep=waits.append).generate("p", schema=Answer)
    assert result == Answer(value=7) and waits == [3.5]


def test_judge_gives_up_on_a_long_quota_wait(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(judge.httpx, "post",
                        lambda *a, **k: httpx.Response(429, headers={"retry-after": "3600"}))
    with pytest.raises(judge.JudgeError, match="429"):
        judge.GroqJudge(sleep=pytest.fail).generate("p")
